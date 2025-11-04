import os
import glob
import mlstac
import torch
import numpy as np
import rasterio
from tqdm import tqdm
import sen2sr
from datetime import datetime
import matplotlib.pyplot as plt

def load_tiff_files(tiff_folder):
    """
    从指定文件夹加载所有TIFF文件
    目的：批量处理本地TIFF文件进行超分辨率处理
    
    参数:
    tiff_folder: TIFF文件所在文件夹路径
    
    返回:
    list: TIFF文件路径列表
    """
    print(f"📁 正在扫描TIFF文件夹: {tiff_folder}")
    
    # 支持多种TIFF文件扩展名
    tiff_patterns = ['*.tif']
    tiff_files = []
    
    for pattern in tiff_patterns:
        files = glob.glob(os.path.join(tiff_folder, pattern))
        tiff_files.extend(files)
    
    print(f"✅ 找到 {len(tiff_files)} 个TIFF文件")
    return sorted(tiff_files)

def load_tiff_data(file_path):
    """
    从TIFF文件加载数据
    目的：读取本地TIFF文件的遥感数据
    
    参数:
    file_path: TIFF文件路径
    
    返回:
    tuple: (data_array, geo_info)
    """
    print(f"📡 正在加载: {os.path.basename(file_path)}")
    
    try:
        with rasterio.open(file_path) as src:
            # 获取文件信息
            print(f"  - 尺寸: {src.width} x {src.height}")
            print(f"  - 波段数: {src.count}")
            print(f"  - 数据类型: {src.dtypes[0]}")
            
            # 读取前4个波段 (假设为RGBN或类似顺序)
            bands_to_read = min(4, src.count)
            data = src.read(list(range(1, bands_to_read + 1)))  # 读取波段1-4
            
            # 如果是5波段文件，通常第5波段是其他信息，我们只取前4波段
            if src.count >= 4:
                # 重新排列波段顺序：假设输入是 [B, G, R, NIR]，模型需要 [R, G, B, NIR]
                if src.count >= 4:
                    # 重排序：[B(0), G(1), R(2), NIR(3)] -> [R(2), G(1), B(0), NIR(3)]
                    data = data[[2, 1, 0, 3], :, :]
                    print("  - 波段重排序: B,G,R,NIR -> R,G,B,NIR")
            
            # 获取地理信息
            geo_info = {
                'transform': src.transform,
                'crs': src.crs,
                'width': src.width,
                'height': src.height
            }
            
            print(f"  - 数据形状: {data.shape}")
            print(f"  - 原始数据统计: min={data.min()}, max={data.max()}, mean={data.mean():.2f}")
            
            # 检查数据是否全为0
            if data.max() == 0:
                print("⚠️ 警告: 原始TIFF数据全为0，可能是无效文件")
            
            return data, geo_info
            
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None, None

def normalize_data(data):
    """
    数据归一化
    目的：将遥感数据归一化到模型期望的范围
    
    参数:
    data: 输入数据数组
    
    返回:
    numpy.ndarray: 归一化后的数据
    """
    print(f"  - 原始数据统计: min={data.min()}, max={data.max()}, mean={data.mean():.2f}")
    
    # 检查数据是否全为0
    if data.max() == 0:
        print("  ⚠️ 警告: 数据全为0，可能是无效数据")
        return data.astype(np.float32)
    
    # 根据数据类型和实际值范围进行归一化
    if data.dtype == np.uint16:
        # 16位数据，根据实际最大值判断归一化方式
        max_val = data.max()
        if max_val > 10000:
            # 可能是0-65535范围
            normalized = data.astype(np.float32) / 65535.0
            print(f"  - 使用65535归一化 (检测到最大值: {max_val})")
        elif max_val > 1000:
            # 可能是0-10000范围（Sentinel-2常见）
            normalized = data.astype(np.float32) / 10000.0
            print(f"  - 使用10000归一化 (检测到最大值: {max_val})")
        else:
            # 数据值较小，可能已经是反射率
            normalized = data.astype(np.float32) / max_val
            print(f"  - 使用最大值归一化 (检测到最大值: {max_val})")
    elif data.dtype == np.uint8:
        # 8位数据
        normalized = data.astype(np.float32) / 255.0
        print("  - 使用255归一化 (uint8数据)")
    else:
        # 浮点数据
        normalized = data.astype(np.float32)
        if normalized.max() > 1.0:
            normalized = normalized / normalized.max()
            print(f"  - 使用最大值归一化 (浮点数据)")
        else:
            print(f"  - 数据已归一化 (浮点数据)")
    
    print(f"  - 归一化后统计: min={normalized.min():.4f}, max={normalized.max():.4f}, mean={normalized.mean():.4f}")
    return normalized

def load_model(model_path):
    """
    加载超分辨率模型
    目的：加载本地的SEN2SRLite_RGBN模型
    
    参数:
    model_path: 模型文件夹路径
    
    返回:
    model: 加载的模型
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 设备: {device}")
    print(f"📦 正在加载模型: {model_path}")
    
    try:
        model = mlstac.load(model_path).compiled_model(device=device)
        print("✅ 模型加载成功")
        return model, device
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None

def apply_super_resolution(model, data, device):
    """
    应用超分辨率处理
    目的：使用sen2sr.predict_large处理大尺寸图像
    
    参数:
    model: 超分辨率模型
    data: 输入数据 [C, H, W]
    device: 计算设备
    
    返回:
    numpy.ndarray: 超分辨率结果
    """
    print("🚀 正在进行超分辨率处理...")
    
    try:
        # 转换为PyTorch张量
        X = torch.from_numpy(data).float().to(device)
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"  - 输入张量形状: {X.shape}")
        
        # 使用predict_large处理大图像 (官方参数顺序: model=model, X=X, overlap=overlap)
        # 使用修复版本来解决张量尺寸不匹配问题
        from fixed_predict_large import predict_large_fixed
        with torch.no_grad():
            superX = predict_large_fixed(X=X, model=model, overlap=32)
        
        # 转换回numpy
        result = superX.cpu().numpy()
        print(f"  - 输出形状: {result.shape}")
        print("✅ 超分辨率处理完成")
        
        return result
        
    except Exception as e:
        print(f"❌ 超分辨率处理失败: {e}")
        return None

def save_result(result, geo_info, output_path):
    """
    保存超分辨率结果
    目的：将处理结果保存为GeoTIFF文件，优化大文件处理
    
    参数:
    result: 超分辨率结果数组
    geo_info: 地理信息
    output_path: 输出文件路径
    """
    print(f"💾 正在保存结果: {output_path}")
    print(f"  - 结果数据形状: {result.shape}")
    print(f"  - 结果数据类型: {result.dtype}")
    
    # 计算文件大小估算
    estimated_size_gb = (result.shape[0] * result.shape[1] * result.shape[2] * 2) / (1024**3)  # uint16 = 2 bytes
    print(f"  - 估算文件大小: {estimated_size_gb:.2f} GB")
    
    try:
        # 检查输出目录是否存在
        output_dir = os.path.dirname(output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"  - 创建输出目录: {output_dir}")
        
        # 如果输出文件已存在，先删除它（避免损坏文件导致的读取错误）
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
                print(f"  - 删除已存在的文件: {os.path.basename(output_path)}")
            except Exception as e:
                print(f"  - 警告：无法删除已存在文件: {e}")
        
        # 更新地理变换（4倍超分辨率）
        transform = geo_info['transform']
        new_transform = rasterio.Affine(
            transform.a / 4,  # 像素大小缩小4倍
            transform.b,
            transform.c,
            transform.d,
            transform.e / 4,  # 像素大小缩小4倍
            transform.f
        )
        
        print("  - 正在转换数据类型...")
        # 转换数据类型并缩放
        if result.dtype == np.float32:
            # 转换为uint16格式保存
            result_uint16 = (np.clip(result, 0, 1) * 10000).astype(np.uint16)
        else:
            result_uint16 = result.astype(np.uint16)
        
        print("  - 正在写入GeoTIFF文件...")
        # 保存GeoTIFF，使用更好的压缩和分块选项
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=result_uint16.shape[1],
            width=result_uint16.shape[2],
            count=result_uint16.shape[0],
            dtype=result_uint16.dtype,
            crs=geo_info['crs'],
            transform=new_transform,
            compress='lzw',
            tiled=True,  # 使用分块存储
            blockxsize=512,  # 分块大小
            blockysize=512,
            BIGTIFF='YES'  # 支持大文件
        ) as dst:
            # 分波段写入以减少内存使用
            for band_idx in range(result_uint16.shape[0]):
                print(f"    - 写入波段 {band_idx + 1}/{result_uint16.shape[0]}")
                dst.write(result_uint16[band_idx], band_idx + 1)
        
        # 验证文件是否成功创建
        if os.path.exists(output_path):
            file_size_gb = os.path.getsize(output_path) / (1024**3)
            print(f"  - 实际文件大小: {file_size_gb:.2f} GB")
            print("✅ 结果保存成功")
        else:
            print("❌ 文件未成功创建")
        
    except MemoryError as e:
        print(f"❌ 内存不足: {e}")
        print("  建议：减少处理的图像尺寸或增加系统内存")
    except OSError as e:
        print(f"❌ 磁盘空间或权限错误: {e}")
        print("  建议：检查磁盘空间和文件夹写入权限")
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        print(f"  错误类型: {type(e).__name__}")
        import traceback
        print(f"  详细错误信息: {traceback.format_exc()}")

def process_tiff_files(tiff_folder, model_path, output_folder):
    """
    批量处理TIFF文件
    目的：对文件夹中的所有TIFF文件进行超分辨率处理
    
    参数:
    tiff_folder: 输入TIFF文件夹
    model_path: 模型路径
    output_folder: 输出文件夹
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 加载模型
    model, device = load_model(model_path)
    if model is None:
        return
    
    # 获取TIFF文件列表
    tiff_files = load_tiff_files(tiff_folder)
    if not tiff_files:
        print("❌ 未找到TIFF文件")
        return
    
    # 处理每个文件
    for i, tiff_file in enumerate(tiff_files, 1):
        print(f"\n{'='*60}")
        print(f"处理文件 {i}/{len(tiff_files)}: {os.path.basename(tiff_file)}")
        print(f"{'='*60}")
        
        # 加载数据
        data, geo_info = load_tiff_data(tiff_file)
        if data is None:
            continue
        
        # 数据归一化
        normalized_data = normalize_data(data)
        
        # 超分辨率处理
        sr_result = apply_super_resolution(model, normalized_data, device)
        if sr_result is None:
            continue
        
        # 保存结果
        base_name = os.path.splitext(os.path.basename(tiff_file))[0]
        output_path = os.path.join(output_folder, f"{base_name}_SR.tif")
        save_result(sr_result, geo_info, output_path)
        
        print(f"✅ 文件 {i}/{len(tiff_files)} 处理完成")
    
    print(f"\n🎉 所有文件处理完成！结果保存在: {output_folder}")

if __name__ == "__main__":
    # 配置路径
    TIFF_FOLDER = "F:\data_agent\巴彦库仁镇_STF_clip_resample"  # 输入TIFF文件夹
    MODEL_PATH = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"  # 本地模型路径
    OUTPUT_FOLDER = "F:\data_agent\巴彦库仁镇_STF_clip_resample_SR"  # 输出文件夹
    
    print("🚀 开始批量超分辨率处理")
    print(f"📁 输入文件夹: {TIFF_FOLDER}")
    print(f"🤖 模型路径: {MODEL_PATH}")
    print(f"📁 输出文件夹: {OUTPUT_FOLDER}")
    
    # 开始处理
    process_tiff_files(TIFF_FOLDER, MODEL_PATH, OUTPUT_FOLDER)