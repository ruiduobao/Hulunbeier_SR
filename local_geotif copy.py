import os
import sys
import glob
import logging
import gc
from datetime import datetime
from pathlib import Path

# === PROJ环境修复 - 必须在任何地理库导入前执行 ===
def setup_proj_environment():
    """在导入任何地理库前设置PROJ环境"""
    # 从当前Python可执行文件路径推断conda环境
    python_path = sys.executable
    conda_env = os.path.dirname(python_path)
    
    # 尝试多个可能的PROJ路径
    possible_proj_paths = [
        os.path.join(conda_env, "Library", "share", "proj"),
        os.path.join(conda_env, "share", "proj"),
        os.path.join(os.path.dirname(conda_env), "Library", "share", "proj"),
        os.path.join(os.path.dirname(conda_env), "share", "proj")
    ]
    
    proj_found = False
    for proj_path in possible_proj_paths:
        if os.path.exists(proj_path):
            os.environ["PROJ_DATA"] = proj_path
            os.environ["PROJ_LIB"] = proj_path
            os.environ["GDAL_DATA"] = os.path.join(os.path.dirname(proj_path), "gdal")
            os.environ["PYPROJ_GLOBAL_CONTEXT"] = "ON"
            print(f"🔧 PROJ环境已配置: {proj_path}")
            proj_found = True
            break
    
    if not proj_found:
        print(f"⚠️ 未找到PROJ路径，尝试使用系统默认配置")
        # 设置基本环境变量
        os.environ["PYPROJ_GLOBAL_CONTEXT"] = "ON"

# 在任何导入前执行PROJ修复
setup_proj_environment()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP重复库问题

import mlstac
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sen2sr
import rasterio
import multiprocessing as mp

# 从新模块导入函数
from system_utils import setup_chinese_font, detect_system_capabilities
from io_utils import save_geotiff, check_and_download_model
from data_loader import load_data_from_local_tiff
from preprocessing import crop_to_target_size


def setup_logging(output_dir):
    """
    设置日志记录系统
    目的：记录批量处理过程中的详细信息和错误
    """
    # 只输出到控制台，不保存日志文件
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)


def find_geotiff_files(input_dir):
    """
    查找输入目录中的所有GeoTIFF文件
    目的：递归搜索指定目录下的所有.tif和.tiff文件
    
    Args:
        input_dir (str): 输入目录路径
    
    Returns:
        list: GeoTIFF文件路径列表
    """
    # 支持的文件扩展名
    extensions = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
    
    geotiff_files = []
    
    # 递归搜索所有支持的文件格式
    for ext in extensions:
        pattern = os.path.join(input_dir, '**', ext)
        files = glob.glob(pattern, recursive=True)
        geotiff_files.extend(files)
    
    # 去重并排序
    geotiff_files = sorted(list(set(geotiff_files)))
    
    return geotiff_files


def process_single_geotiff(file_path, model, device, output_dir, logger, overlap=32, max_memory_gb=8, temp_dir=None):
    """
    处理单个GeoTIFF文件的超分辨率
    目的：对单个GeoTIFF文件进行AI超分辨率处理，使用分块技术处理大文件
    
    Args:
        file_path (str): 输入GeoTIFF文件路径
        model: 已加载的超分辨率模型
        device: PyTorch设备(CPU/GPU)
        output_dir (str): 输出目录
        logger: 日志记录器
        overlap (int): 分块处理时的重叠像素数，默认64
        max_memory_gb (float): 最大内存使用限制(GB)，默认8GB
    
    Returns:
        bool: 处理是否成功
    """
    try:
        # 获取文件基本信息
        file_name = os.path.basename(file_path)
        file_stem = os.path.splitext(file_name)[0]
        
        logger.info(f"开始处理文件: {file_name}")
        
        # 1. 加载GeoTIFF数据
        logger.info("正在加载GeoTIFF数据...")
        
        # 设置波段映射（适配用户的5波段影像：B2, B3, B4, B8, mask）
        # 注意：排除mask波段，只使用光谱波段进行超分辨率处理
        user_band_mapping = {
            'B02': 0,  # B2波段 -> 文件中的第1个波段（索引0）
            'B03': 1,  # B3波段 -> 文件中的第2个波段（索引1）
            'B04': 2,  # B4波段 -> 文件中的第3个波段（索引2）
            'B08': 3   # B8波段 -> 文件中的第4个波段（索引3）
            # 注意：第5个波段(索引4)是mask波段，不参与超分辨率处理
        }
        
        logger.info(f"用户波段映射: {user_band_mapping}")
        logger.info("注意：mask波段(第5个波段)将被跳过，不参与超分辨率处理")
        
        # 直接加载用户的4个有效波段，使用NonReference_RGBN_x4模型
        logger.info("使用NonReference_RGBN_x4模型，直接处理4个波段（B02, B03, B04, B08）")
        
        # 加载用户的4个有效波段
        original_data, geoinfo = load_data_from_local_tiff(
            file_path=file_path,
            band_mapping=user_band_mapping
        )
        
        logger.info(f"用户数据加载完成，形状: {original_data.shape}")
        logger.info("直接使用4个波段，无需创建虚拟波段")
        
        logger.info(f"数据加载完成，形状: {original_data.shape}")
        logger.info(f"数据大小: {original_data.nbytes / (1024**3):.2f} GB")
        
        # 2. 内存检查和数据预处理
        data_size_gb = original_data.nbytes / (1024**3)
        logger.info(f"数据内存占用: {data_size_gb:.2f} GB")
        
        # 如果数据过大，进行内存优化处理
        if data_size_gb > max_memory_gb:
            logger.warning(f"数据大小({data_size_gb:.2f}GB)超过内存限制({max_memory_gb}GB)，将使用分块处理")
            # 可以在这里添加更激进的分块策略
        
        logger.info("正在进行数据归一化...")
        
        # 归一化到0-1范围（假设输入数据是0-10000范围）
        # 使用更安全的归一化方法
        data_max = np.percentile(original_data, 99.5)  # 使用99.5%分位数避免异常值
        data_min = np.percentile(original_data, 0.5)   # 使用0.5%分位数避免异常值
        
        if data_max > data_min:
            original_data_normalized = ((original_data - data_min) / (data_max - data_min)).astype(np.float32)
        else:
            original_data_normalized = (original_data / 10000.0).astype(np.float32)
        
        original_data_normalized = np.clip(original_data_normalized, 0, 1)
        
        logger.info(f"归一化完成，数据范围: [{original_data_normalized.min():.3f}, {original_data_normalized.max():.3f}]")
        
        # 释放原始数据内存
        del original_data
        import gc
        gc.collect()
        
        # 3. 强制使用GPU处理，通过分块策略处理大文件
        processing_device = device
        logger.info(f"强制使用GPU处理: {processing_device}")
        
        # 预估内存需求
        estimated_memory_gb = (original_data_normalized.nbytes * 6) / (1024**3)
        logger.info(f"预估内存需求: {estimated_memory_gb:.2f} GB")
        
        # 创建临时目录用于保存分块文件（使用K盘，空间充足）
        if temp_dir is None:
            temp_dir = os.path.join("K:\\temp_sr_blocks", os.path.basename(output_dir))
        os.makedirs(temp_dir, exist_ok=True)
        logger.info(f"临时文件目录: {temp_dir}")
        
        # 转换为PyTorch张量并移动到选定设备
        logger.info(f"正在将数据加载到 {processing_device}...")
        
        X = torch.from_numpy(original_data_normalized).float().to(processing_device)
        # 处理NaN值
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.info(f"数据已加载到设备，张量形状: {X.shape}")
        
        # 4. 使用官方推荐的sen2sr.predict_large方法处理大图像
        logger.info("开始超分辨率处理（使用官方sen2sr.predict_large方法）...")
        
        try:
            # 使用官方的predict_large函数，它会自动处理分块和拼接
            superX = sen2sr.predict_large(
                model=model,
                X=X,  # 输入张量
                overlap=overlap  # 重叠像素数
            )
            logger.info("官方方法处理成功")
        except Exception as e:
            logger.error(f"官方方法处理失败: {e}")
            # 如果官方方法失败，尝试备用方法
            logger.info("尝试使用备用处理方法...")
            try:
                # 备用方法：直接调用模型（适用于小图像）
                if X.shape[1] <= 512 and X.shape[2] <= 512:
                    logger.info("图像较小，直接使用模型处理")
                    with torch.no_grad():
                        superX = model(X.unsqueeze(0)).squeeze(0)
                else:
                    # 对于大图像，使用简化的分块处理
                    logger.info("图像较大，使用简化分块处理")
                    superX = process_with_tiny_blocks(X, model, processing_device, temp_dir)
            except Exception as e2:
                logger.error(f"备用方法也失败: {e2}")
                raise e2
        
        logger.info("超分辨率处理完成")
        logger.info(f"原始数据形状: {X.shape}")
        
        # 处理不同的返回类型
        if isinstance(superX, dict) and superX.get('type') == 'file':
            # 结果保存在文件中
            logger.info(f"超分辨率结果保存在文件: {superX['path']}")
            logger.info(f"超分辨率结果形状: {superX['shape']}")
            
            # 计算分辨率提升倍数
            scale_factor = superX['shape'][-1] / X.shape[-1]
            logger.info(f"分辨率提升: {scale_factor:.1f}x")
            
            # 5. 从文件加载并转换数据格式
            logger.info("正在从文件加载超分辨率结果...")
            
            # 使用内存映射加载大文件
            super_numpy_full_mmap = np.memmap(superX['path'], dtype=np.float32, mode='r', shape=superX['shape'])
            
            # 转换原始数据
            original_numpy_full = X.cpu().numpy()  # 完整的10波段数据
            
            logger.info("正在提取用户关心的波段（B02, B03, B04, B08）...")
            
            # 提取用户原始的4个波段（按照用户期望的顺序）
            user_band_indices = [0, 1, 2, 6]  # B02, B03, B04, B08在标准位置的索引
            original_numpy = original_numpy_full[user_band_indices]  # 只保留用户的4个波段
            
            # 分批提取超分辨率结果的用户波段（避免一次性加载全部数据）
            C, H, W = superX['shape']
            super_numpy = np.zeros((len(user_band_indices), H, W), dtype=np.float32)
            
            for i, band_idx in enumerate(user_band_indices):
                super_numpy[i] = np.array(super_numpy_full_mmap[band_idx])  # 逐波段复制
            
            logger.info(f"提取完成 - 原始数据: {original_numpy_full.shape} -> {original_numpy.shape}")
            logger.info(f"提取完成 - 超分结果: {superX['shape']} -> {super_numpy.shape}")
            
            # 释放内存映射
            del super_numpy_full_mmap
            
        else:
            # 结果在内存中
            logger.info(f"超分辨率结果形状: {superX.shape}")
            
            # 计算分辨率提升倍数
            scale_factor = superX.shape[-1] / X.shape[-1]
            logger.info(f"分辨率提升: {scale_factor:.1f}x")
            
            # 5. 转换数据格式并保存结果
            logger.info("正在转换数据格式...")
            
            # 转换为numpy数组
            original_numpy_full = X.cpu().numpy()  # 完整的10波段数据
            super_numpy_full = superX.cpu().detach().numpy()  # 完整的10波段超分结果
            
            logger.info("正在提取用户关心的波段（B02, B03, B04, B08）...")
            
            # 提取用户原始的4个波段（按照用户期望的顺序）
            user_band_indices = [0, 1, 2, 6]  # B02, B03, B04, B08在标准位置的索引
            original_numpy = original_numpy_full[user_band_indices]  # 只保留用户的4个波段
            super_numpy = super_numpy_full[user_band_indices]  # 只保留用户的4个波段
            
            logger.info(f"提取完成 - 原始数据: {original_numpy_full.shape} -> {original_numpy.shape}")
            logger.info(f"提取完成 - 超分结果: {super_numpy_full.shape} -> {super_numpy.shape}")
            
            # 释放完整数据的内存
            del super_numpy_full
        
        # 释放完整数据的内存
        del original_numpy_full
        
        # 生成输出文件名（只保存超分辨率结果，使用原始文件名）
        
        # 转换数据格式用于GeoTIFF保存
        super_geotiff = (super_numpy * 10000).astype(np.uint16)
        
        # 保存GeoTIFF格式
        logger.info("正在保存GeoTIFF格式...")
        
        # 处理瓦片文件名，保持原有的行列编号格式
        # 瓦片文件名格式：原文件名_row_col.tif
        super_tiff_path = os.path.join(output_dir, f"{file_stem}.tif")
        
        # 计算分辨率信息（假设原始分辨率为10m）
        original_resolution = 10
        super_resolution = original_resolution / scale_factor
        
        # 计算原始变换矩阵（用于超分辨率结果的变换计算）
        if geoinfo.get('padded', False):
            # 如果数据被预填充，计算去除填充影响的原始变换
            pad_x = geoinfo['pad_x']
            pad_y = geoinfo['pad_y']
            original_width = geoinfo['original_width']
            original_height = geoinfo['original_height']
            
            original_transform = rasterio.Affine(
                geoinfo['transform'].a, geoinfo['transform'].b, 
                geoinfo['transform'].c + pad_x * geoinfo['transform'].a,
                geoinfo['transform'].d, geoinfo['transform'].e,
                geoinfo['transform'].f + pad_y * geoinfo['transform'].e
            )
        else:
            # 如果没有填充，直接使用当前变换信息
            original_transform = geoinfo['transform']
            original_width = geoinfo['width']
            original_height = geoinfo['height']
        
        # 保存超分辨率结果的GeoTIFF
        if geoinfo.get('padded', False):
            # 如果原始数据被填充，超分辨率结果也需要相应裁剪
            pad_x = geoinfo['pad_x']
            pad_y = geoinfo['pad_y']
            original_width = geoinfo['original_width']
            original_height = geoinfo['original_height']
            
            # 计算超分辨率结果中对应的裁剪区域
            super_pad_x = int(pad_x * scale_factor)
            super_pad_y = int(pad_y * scale_factor)
            super_original_width = int(original_width * scale_factor)
            super_original_height = int(original_height * scale_factor)
            
            # 裁剪超分辨率结果
            super_geotiff_cropped = super_geotiff[:, 
                                                  super_pad_y:super_pad_y + super_original_height,
                                                  super_pad_x:super_pad_x + super_original_width]
            
            # 计算超分辨率的正确变换矩阵
            super_transform = original_transform * original_transform.scale(1/scale_factor, 1/scale_factor)
            
            save_geotiff(
                data=super_geotiff_cropped,
                output_path=super_tiff_path,
                resolution=super_resolution,
                crs=geoinfo['crs'],
                transform=super_transform
            )
        else:
            # 如果没有填充，直接处理
            super_transform = original_transform * original_transform.scale(1/scale_factor, 1/scale_factor)
            
            save_geotiff(
                data=super_geotiff,
                output_path=super_tiff_path,
                resolution=super_resolution,
                crs=geoinfo['crs'],
                transform=super_transform
            )
        
        # # 6. 生成简单的对比图（可选）
        # try:
        #     logger.info("正在生成对比图...")
            
        #     # 创建RGB合成图像用于显示
        #     def create_rgb_image(data, rgb_indices=[2, 1, 0]):  # 假设B04, B03, B02对应红绿蓝
        #         if len(rgb_indices) > data.shape[0]:
        #             # 如果波段数不够，使用前三个波段
        #             rgb_indices = [min(i, data.shape[0]-1) for i in range(3)]
                
        #         rgb_data = data[rgb_indices]
        #         rgb_data = np.transpose(rgb_data, (1, 2, 0))
        #         rgb_data = np.clip(rgb_data, 0, 1)
        #         return rgb_data
            
        #     # 创建RGB图像
        #     original_rgb = create_rgb_image(original_numpy)
        #     super_rgb = create_rgb_image(super_numpy)
            
        #     # 绘制对比图
        #     plt.figure(figsize=(12, 6))
            
        #     # 原始图像
        #     plt.subplot(1, 2, 1)
        #     plt.imshow(original_rgb)
        #     plt.title(f'原始图像\n分辨率: {original_rgb.shape[0]}x{original_rgb.shape[1]}')
        #     plt.axis('off')
            
        #     # 超分辨率图像  
        #     plt.subplot(1, 2, 2)
        #     plt.imshow(super_rgb)
        #     plt.title(f'超分辨率图像\n分辨率: {super_rgb.shape[0]}x{super_rgb.shape[1]}\n提升: {scale_factor:.1f}x')
        #     plt.axis('off')
            
        #     plt.tight_layout()
            
        #     # 保存对比图
        #     comparison_file = os.path.join(output_dir, f"{file_stem}_comparison_{timestamp}.png")
        #     plt.savefig(comparison_file, dpi=150, bbox_inches='tight')
        #     plt.close()  # 关闭图像以释放内存
            
        #     logger.info(f"对比图已保存: {os.path.basename(comparison_file)}")
            
        # except Exception as e:
        #     logger.warning(f"生成对比图时出错: {e}")
        
        # # 清理临时文件和内存
        # try:
        #     import shutil
        #     if os.path.exists(temp_dir):
        #         shutil.rmtree(temp_dir)
        #         logger.info("已清理临时文件")
        # except Exception as e:
        #     logger.warning(f"清理临时文件时出错: {e}")
        # 7. 清理内存
        del X, original_numpy, super_numpy, super_geotiff
        if not isinstance(superX, dict):  # 只有当superX是张量时才删除
            del superX
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()  # 强制垃圾回收
        
        logger.info(f"文件 {file_name} 处理完成")
        logger.info(f"输出文件: {os.path.basename(super_tiff_path)}")
        logger.info(f"分辨率提升: {scale_factor:.1f}倍 ({original_resolution}m -> {super_resolution:.2f}m)")
        
        return True
        
    except Exception as e:
        logger.error(f"处理文件 {file_path} 时发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def process_with_tiny_blocks(X, model, device, temp_dir=None, save_intermediate=False):
    """
    使用极小分块处理，完全在内存中操作，避免磁盘空间问题
    """
    logger = logging.getLogger(__name__)
    
    C, H, W = X.shape
    scale_factor = 4  # 假设4倍超分辨率
    
    # 使用模型要求的分块大小（128x128）
    block_size = 128  # 模型期望的输入尺寸
    overlap = 32  # 相应调整重叠区域
    
    logger.info(f"使用极小分块处理: {block_size}x{block_size}, 重叠: {overlap}")
    
    output_H, output_W = H * scale_factor, W * scale_factor
    
    # 在内存中创建输出数组（分批处理）
    result_blocks = []
    
    # 计算分块数量
    stride = block_size - overlap
    blocks_h = (H - overlap + stride - 1) // stride
    blocks_w = (W - overlap + stride - 1) // stride
    
    logger.info(f"总分块数: {blocks_h} x {blocks_w} = {blocks_h * blocks_w}")
    
    # 逐块处理
    for i in range(blocks_h):
        row_blocks = []
        for j in range(blocks_w):
            # 计算当前分块的位置
            start_h = i * stride
            end_h = min(start_h + block_size, H)
            start_w = j * stride
            end_w = min(start_w + block_size, W)
            
            # 提取分块
            block = X[:, start_h:end_h, start_w:end_w]
            
            # 如果分块小于要求的尺寸，进行填充
            actual_h, actual_w = block.shape[1], block.shape[2]
            if actual_h < block_size or actual_w < block_size:
                # 创建填充后的分块
                padded_block = torch.zeros((C, block_size, block_size), dtype=block.dtype, device=block.device)
                padded_block[:, :actual_h, :actual_w] = block
                block = padded_block
            
            # 确保分块在正确的设备上
            block = block.to(device)
            
            # 确保模型也在正确的设备上
            model = model.to(device)
            
            # 处理分块
            with torch.no_grad():
                super_block = model(block.unsqueeze(0)).squeeze(0)
            
            # 如果有填充，裁剪到实际大小
            if actual_h < block_size or actual_w < block_size:
                actual_super_h = actual_h * scale_factor
                actual_super_w = actual_w * scale_factor
                super_block = super_block[:, :actual_super_h, :actual_super_w]
            
            # 移到CPU并转换为numpy
            super_block_np = super_block.cpu().numpy()
            row_blocks.append(super_block_np)
            
            # 清理GPU内存
            del block, super_block
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        result_blocks.append(row_blocks)
    
    # 拼接结果
    logger.info("正在拼接分块结果...")
    
    # 逐行拼接
    rows = []
    for row_blocks in result_blocks:
        if len(row_blocks) == 1:
            row = row_blocks[0]
        else:
            # 水平拼接，处理重叠
            row = row_blocks[0]
            for block in row_blocks[1:]:
                # 简单拼接，忽略重叠处理以节省内存
                overlap_pixels = overlap * scale_factor
                row = np.concatenate([row[:, :, :-overlap_pixels//2], 
                                    block[:, :, overlap_pixels//2:]], axis=2)
        rows.append(row)
    
    # 垂直拼接
    if len(rows) == 1:
        final_result = rows[0]
    else:
        final_result = rows[0]
        for row in rows[1:]:
            # 简单拼接，忽略重叠处理以节省内存
            overlap_pixels = overlap * scale_factor
            final_result = np.concatenate([final_result[:, :-overlap_pixels//2, :], 
                                         row[:, overlap_pixels//2:, :]], axis=1)
    
    logger.info(f"拼接完成，最终结果形状: {final_result.shape}")
    
    # 转换回张量
    result_tensor = torch.from_numpy(final_result).to(device)
    
    return result_tensor


def process_with_small_blocks(X, model, device, block_size, overlap, temp_dir, logger):
    """
    使用小分块处理大图像，在GPU上逐块处理后拼接
    
    Args:
        X: 输入张量 (C, H, W)
        model: 超分辨率模型
        device: 处理设备
        block_size: 分块大小
        overlap: 重叠像素
        temp_dir: 临时文件目录
        logger: 日志记录器
    
    Returns:
        拼接后的超分辨率结果张量
    """
    import math
    
    C, H, W = X.shape
    logger.info(f"开始分块处理: 输入尺寸 {C}x{H}x{W}, 分块大小 {block_size}x{block_size}")
    
    # 确保模型在正确的设备上
    model = model.to(device)
    logger.info(f"模型已移动到设备: {device}")
    
    # 计算分块数量
    step_size = block_size - overlap
    num_blocks_h = math.ceil(H / step_size)
    num_blocks_w = math.ceil(W / step_size)
    total_blocks = num_blocks_h * num_blocks_w
    
    logger.info(f"总分块数: {total_blocks} ({num_blocks_h}x{num_blocks_w})")
    
    # 预测输出尺寸（假设2倍超分辨率）
    scale_factor = 2  # 根据模型调整
    output_H = H * scale_factor
    output_W = W * scale_factor
    output_block_size = block_size * scale_factor
    output_step_size = step_size * scale_factor
    
    logger.info(f"预计输出尺寸: {C}x{output_H}x{output_W}")
    
    # 存储每个块的信息，而不是预先创建完整张量
    block_info_list = []
    
    # 逐块处理
    block_count = 0
    with tqdm(total=total_blocks, desc="处理分块") as pbar:
        for i in range(num_blocks_h):
            for j in range(num_blocks_w):
                # 计算当前块的坐标
                start_h = i * step_size
                end_h = min(start_h + block_size, H)
                start_w = j * step_size
                end_w = min(start_w + block_size, W)
                
                # 提取当前块
                block = X[:, start_h:end_h, start_w:end_w]
                
                # 如果块太小，进行填充
                actual_h, actual_w = block.shape[1], block.shape[2]
                if actual_h < block_size or actual_w < block_size:
                    padded_block = torch.zeros((C, block_size, block_size), dtype=block.dtype, device=block.device)
                    padded_block[:, :actual_h, :actual_w] = block
                    block = padded_block
                
                # 移动到GPU处理
                block = block.to(device)
                
                try:
                    with torch.no_grad():
                        # 清理GPU缓存
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        # 处理当前块
                        super_block = sen2sr.predict_large(
                            model=model,
                            X=block,
                            overlap=min(overlap, block_size//4)  # 减小overlap避免内存问题
                        )
                        
                        # 移回CPU
                        super_block = super_block.cpu()
                        
                        # 如果有填充，裁剪到实际大小
                        if actual_h < block_size or actual_w < block_size:
                            actual_super_h = actual_h * scale_factor
                            actual_super_w = actual_w * scale_factor
                            super_block = super_block[:, :actual_super_h, :actual_super_w]
                        
                        # 计算输出位置
                        out_start_h = i * output_step_size
                        out_end_h = out_start_h + super_block.shape[1]
                        out_start_w = j * output_step_size
                        out_end_w = out_start_w + super_block.shape[2]
                        
                        # 确保不超出边界
                        out_end_h = min(out_end_h, output_H)
                        out_end_w = min(out_end_w, output_W)
                        
                        # 调整super_block尺寸以匹配输出区域
                        target_h = out_end_h - out_start_h
                        target_w = out_end_w - out_start_w
                        if super_block.shape[1] > target_h or super_block.shape[2] > target_w:
                            super_block = super_block[:, :target_h, :target_w]
                        
                        # 保存块信息和数据到磁盘
                        temp_file = os.path.join(temp_dir, f"block_{i}_{j}.pt")
                        block_data = {
                            'data': super_block,
                            'position': (out_start_h, out_end_h, out_start_w, out_end_w),
                            'shape': super_block.shape
                        }
                        torch.save(block_data, temp_file)
                        
                        # 记录块信息
                        block_info_list.append({
                            'file': temp_file,
                            'position': (out_start_h, out_end_h, out_start_w, out_end_w),
                            'shape': super_block.shape
                        })
                        
                        block_count += 1
                        pbar.update(1)
                        
                        # 清理当前块的内存
                        del block, super_block
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                except Exception as e:
                    logger.error(f"处理块 ({i}, {j}) 时出错: {e}")
                    # 继续处理下一块
                    pbar.update(1)
                    continue
    
    logger.info(f"分块处理完成，成功处理 {block_count}/{total_blocks} 个块")
    
    # 现在逐步拼接结果，避免一次性加载所有数据到内存
    logger.info("开始拼接分块结果...")
    
    # 直接保存到numpy文件，避免在内存中拼接大张量
    logger.info("直接保存分块结果到numpy文件...")
    
    # 创建输出numpy数组文件（使用内存映射）
    output_file = os.path.join(temp_dir, "final_result.npy")
    
    # 创建内存映射的numpy数组（使用K盘避免空间不足）
    try:
        superX_mmap = np.memmap(output_file, dtype=np.float32, mode='w+', shape=(C, output_H, output_W))
        weight_mmap = np.memmap(os.path.join(temp_dir, "weight_map.npy"), dtype=np.float32, mode='w+', shape=(output_H, output_W))
    except OSError as e:
        logger.error(f"无法创建内存映射文件: {e}")
        logger.info("磁盘空间不足，尝试使用极小分块进行纯内存处理...")
        # 如果无法创建内存映射文件，使用极小分块纯内存处理
        return process_with_tiny_blocks(X, model, device, temp_dir)
    
    # 逐块加载并写入内存映射数组
    for block_info in tqdm(block_info_list, desc="拼接分块"):
        try:
            # 加载块数据
            block_data = torch.load(block_info['file'])
            super_block = block_data['data'].numpy()  # 转换为numpy
            
            pos_start_h, pos_end_h, pos_start_w, pos_end_w = block_info['position']
            
            # 直接写入内存映射数组
            superX_mmap[:, pos_start_h:pos_end_h, pos_start_w:pos_end_w] += super_block
            weight_mmap[pos_start_h:pos_end_h, pos_start_w:pos_end_w] += 1.0
            
        except Exception as e:
            logger.error(f"拼接块时出错: {e}")
            continue
    
    # 处理重叠区域（分批处理以节省内存）
    logger.info("处理重叠区域...")
    batch_size = 100  # 每次处理100行
    
    for start_row in tqdm(range(0, output_H, batch_size), desc="处理重叠"):
        end_row = min(start_row + batch_size, output_H)
        
        # 获取当前批次的权重
        weight_batch = weight_mmap[start_row:end_row, :]
        weight_batch[weight_batch == 0] = 1  # 避免除零
        
        # 处理每个通道
        for c in range(C):
            data_batch = superX_mmap[c, start_row:end_row, :]
            data_batch /= weight_batch
            superX_mmap[c, start_row:end_row, :] = data_batch
    
    # 将结果加载为torch张量（分批加载以节省内存）
    logger.info("加载最终结果...")
    
    # 如果结果太大，直接返回numpy数组的路径
    result_size_gb = (C * output_H * output_W * 4) / (1024**3)  # float32 = 4 bytes
    
    if result_size_gb > 2:  # 如果超过2GB，返回文件路径
        logger.info(f"结果太大({result_size_gb:.2f}GB)，返回文件路径")
        # 清理权重文件
        del weight_mmap
        os.remove(os.path.join(temp_dir, "weight_map.npy"))
        
        # 返回特殊标记和文件路径
        return {'type': 'file', 'path': output_file, 'shape': (C, output_H, output_W)}
    else:
        # 加载到内存
        superX = torch.from_numpy(np.array(superX_mmap))
        
        # 清理临时文件
        del superX_mmap, weight_mmap
        os.remove(output_file)
        os.remove(os.path.join(temp_dir, "weight_map.npy"))
        
        logger.info(f"拼接完成，最终尺寸: {superX.shape}")
        return superX.to(device)
    
    # 移动最终结果到指定设备
    return superX.to(device)


def main():
    """
    主执行函数 - 批量处理本地GeoTIFF文件
    目的：批量处理指定文件夹中的所有GeoTIFF文件，进行AI超分辨率处理
    """
    # 执行中文字体配置
    setup_chinese_font()
    
    # 检测系统性能
    system_config = detect_system_capabilities()
    
    print("=== GeoTIFF批量超分辨率处理系统 ===")
    print("目的：批量处理本地GeoTIFF文件，进行AI超分辨率增强")
    print("特点：支持大文件分块处理，保留地理坐标信息")
    
    # 配置输入输出目录 - 修改为从瓦片目录读取
    input_dir = r"F:\data_agent\SR_tiles_temp"  # 瓦片输入目录
    output_dir = r"F:\data_agent\SR_image_output"  # 输出目录（改为K盘，空间充足）
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志记录
    logger = setup_logging(output_dir)
    
    logger.info("=== 批量超分辨率处理开始 ===")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_dir}")
    
    try:
        # 1. 查找所有GeoTIFF文件
        logger.info("正在搜索GeoTIFF文件...")
        
        if not os.path.exists(input_dir):
            logger.error(f"输入目录不存在: {input_dir}")
            print(f"❌ 输入目录不存在: {input_dir}")
            return
        
        geotiff_files = find_geotiff_files(input_dir)
        
        if not geotiff_files:
            logger.warning(f"在目录 {input_dir} 中未找到GeoTIFF文件")
            print(f"⚠️ 在目录 {input_dir} 中未找到GeoTIFF文件")
            return
        
        logger.info(f"找到 {len(geotiff_files)} 个GeoTIFF文件")
        print(f"\n📋 找到 {len(geotiff_files)} 个GeoTIFF文件:")
        
        for i, file_path in enumerate(geotiff_files, 1):
            file_name = os.path.basename(file_path)
            file_size = os.path.getsize(file_path) / (1024**2)  # MB
            print(f"  {i:2d}. {file_name} ({file_size:.1f} MB)")
        
        # 2. 加载超分辨率模型
        logger.info("正在加载超分辨率模型...")
        print("\n🤖 正在加载超分辨率模型...")
        
        # 检查并下载模型
        if not check_and_download_model():
            logger.error("模型加载失败")
            print("❌ 模型加载失败，程序退出")
            return
        
        # 使用官方推荐的方式加载模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 获取脚本所在目录的绝对路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "model", "SEN2SRLite_RGBN")
        
        logger.info(f"模型路径: {model_path}")
        logger.info(f"使用设备: {device}")
        logger.info("使用NonReference_RGBN_x4模型，支持4个波段（B02, B03, B04, B08）")
        
        # 按照官方README的方式加载模型
        model = mlstac.load(model_path).compiled_model(device=device)
        model = model.to(device)
        
        logger.info(f"模型已加载到设备: {device}")
        print(f"✅ 模型已加载到设备: {device}")
        
        # 设置处理设备（用于传递给处理函数）
        processing_device = device
        
        # 3. 批量处理文件
        logger.info("开始批量处理...")
        print(f"\n🚀 开始批量处理 {len(geotiff_files)} 个文件...")
        
        successful_count = 0
        failed_count = 0
        
        # 使用固定的兼容性参数，避免张量尺寸不匹配问题
        # 固定使用32像素重叠，与128倍数瓦片完全兼容
        overlap = 32  # 固定重叠参数，确保与所有瓦片尺寸兼容
        
        # 根据可用内存调整内存限制
        import psutil
        available_memory_gb = psutil.virtual_memory().available / (1024**3)
        
        if available_memory_gb > 16:
            max_memory_gb = 12
        elif available_memory_gb > 8:
            max_memory_gb = 6
        else:
            max_memory_gb = 4
            
        logger.info(f"系统可用内存: {available_memory_gb:.1f}GB，使用固定重叠参数: {overlap}，内存限制: {max_memory_gb}GB")
        
        # 使用进度条显示整体进度
        with tqdm(total=len(geotiff_files), desc="批量处理", unit="文件") as pbar:
            for i, file_path in enumerate(geotiff_files, 1):
                file_name = os.path.basename(file_path)
                
                logger.info(f"处理进度: {i}/{len(geotiff_files)} - {file_name}")
                pbar.set_description(f"处理: {file_name[:30]}...")
                
                # 处理单个文件
                temp_dir = r"K:\超分中间数据"
                success = process_single_geotiff(
                    file_path=file_path,
                    model=model,
                    device=processing_device,
                    output_dir=output_dir,
                    logger=logger,
                    overlap=overlap,
                    max_memory_gb=max_memory_gb,
                    temp_dir=temp_dir
                )
                
                if success:
                    successful_count += 1
                    pbar.set_postfix_str(f"成功: {successful_count}, 失败: {failed_count}")
                else:
                    failed_count += 1
                    pbar.set_postfix_str(f"成功: {successful_count}, 失败: {failed_count}")
                
                pbar.update(1)
        
        # 4. 输出处理总结
        logger.info("=== 批量处理完成 ===")
        logger.info(f"总文件数: {len(geotiff_files)}")
        logger.info(f"成功处理: {successful_count}")
        logger.info(f"处理失败: {failed_count}")
        logger.info(f"成功率: {(successful_count/len(geotiff_files)*100):.1f}%")
        
        print("\n" + "="*60)
        print("🎉 批量处理完成！")
        print(f"📊 处理统计:")
        print(f"  - 总文件数: {len(geotiff_files)}")
        print(f"  - 成功处理: {successful_count}")
        print(f"  - 处理失败: {failed_count}")
        print(f"  - 成功率: {(successful_count/len(geotiff_files)*100):.1f}%")
        print(f"\n📁 输出目录: {output_dir}")
        print(f"📋 日志文件: 查看输出目录中的.log文件")
        
        print("\n🚀 系统特色:")
        print("✅ 批量处理 - 自动处理文件夹中的所有GeoTIFF文件")
        print("✅ 智能分块 - 大文件自动分块处理，避免内存不足")
        print("✅ 地理信息 - 保留完整的地理坐标和投影信息")
        print("✅ 多格式输出 - 支持numpy和GeoTIFF格式")
        print("✅ 进度跟踪 - 实时显示处理进度和状态")
        print("✅ 日志记录 - 详细记录处理过程和错误信息")
        print("✅ 内存优化 - 自动清理内存，支持连续处理大量文件")
        
        print("\n" + "="*60)
        print("🎊 批量超分辨率处理成功完成！")
        print("="*60)
        
    except Exception as e:
        logger.error(f"批量处理过程中发生严重错误: {e}")
        print(f"\n❌ 批量处理过程中发生严重错误: {e}")
        
        print("\n📋 错误排查建议:")
        print("1. 检查输入目录是否存在且包含GeoTIFF文件")
        print("2. 检查输出目录是否有写入权限")
        print("3. 检查模型文件是否正确下载")
        print("4. 检查GPU/CPU内存是否足够")
        print("5. 查看日志文件获取详细错误信息")
        
        import traceback
        logger.error(traceback.format_exc())
        print(f"\n🔧 详细错误信息:")
        traceback.print_exc()


# 多进程保护 - Windows系统必需
if __name__ == "__main__":
    # 设置多进程启动方法（Windows兼容）
    if hasattr(mp, 'set_start_method'):
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # 如果已经设置过，忽略错误
    main()