import os
import sys
import argparse

# === PROJ环境修复 - 必须在任何地理库导入前执行 ===
def setup_proj_environment():
    """在导入任何地理库前设置PROJ环境"""
    # 从当前Python可执行文件路径推断conda环境
    python_path = sys.executable
    conda_env = os.path.dirname(python_path)
    
    proj_data_path = os.path.join(conda_env, "Library", "share", "proj")
    
    if os.path.exists(proj_data_path):
        os.environ["PROJ_DATA"] = proj_data_path
        os.environ["PROJ_LIB"] = proj_data_path
        os.environ["GDAL_DATA"] = os.path.join(conda_env, "Library", "share", "gdal")
        os.environ["PYPROJ_GLOBAL_CONTEXT"] = "ON"
        print(f"🔧 PROJ环境已配置: {proj_data_path}")
    else:
        print(f"⚠️ PROJ路径不存在: {proj_data_path}")

# 在任何导入前执行PROJ修复
setup_proj_environment()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP重复库问题


import mlstac
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pystac_client import Client
from tqdm import tqdm
import time
import sen2sr
import multiprocessing as mp

# 从新模块导入函数
from system_utils import setup_chinese_font, detect_system_capabilities
from io_utils import get_user_input, save_geotiff, check_and_download_model
from data_loader import download_sentinel2_from_pc, download_by_sentinel_id, load_data_from_local_tiff
from preprocessing import preprocess_data_optimized, crop_to_target_size


def parse_command_line_args():
    """
    解析命令行参数，支持非交互式运行
    目的：使程序能够通过命令行参数运行，而不需要交互式输入
    """
    parser = argparse.ArgumentParser(description='Sentinel-2 超分辨率处理系统')
    
    # 处理模式参数
    parser.add_argument('--mode', type=str, choices=['coordinates', 'sentinel_id', 'local_file'],
                       help='处理模式: coordinates(坐标), sentinel_id(影像ID), local_file(本地文件)')
    
    # 坐标模式参数
    parser.add_argument('--lat', type=float, help='纬度 (-90到90)')
    parser.add_argument('--lon', type=float, help='经度 (-180到180)')
    parser.add_argument('--start_date', type=str, default='2023-06-01', help='开始日期 (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, default='2023-06-30', help='结束日期 (YYYY-MM-DD)')
    
    # 影像ID模式参数
    parser.add_argument('--sentinel_id', type=str, help='Sentinel-2影像ID')
    
    # 本地文件模式参数
    parser.add_argument('--file_path', type=str, help='本地GeoTIFF文件路径')
    
    # 通用参数
    parser.add_argument('--edge_size', type=int, default=512, 
                       help='影像尺寸 (128, 512, 1024, 2048, 或-1表示原始尺寸)')
    parser.add_argument('--output_dir', type=str, default='results', 
                       help='输出目录路径')
    
    args = parser.parse_args()
    
    # 如果没有提供命令行参数，则使用交互式模式
    if args.mode is None:
        print("🔄 未检测到命令行参数，启动交互式模式...")
        return get_user_input()
    
    # 验证参数
    if args.mode == 'coordinates':
        if args.lat is None or args.lon is None:
            raise ValueError("坐标模式需要提供 --lat 和 --lon 参数")
        if not (-90 <= args.lat <= 90):
            raise ValueError("纬度必须在-90到90之间")
        if not (-180 <= args.lon <= 180):
            raise ValueError("经度必须在-180到180之间")
    elif args.mode == 'sentinel_id':
        if args.sentinel_id is None:
            raise ValueError("影像ID模式需要提供 --sentinel_id 参数")
    elif args.mode == 'local_file':
        if args.file_path is None:
            raise ValueError("本地文件模式需要提供 --file_path 参数")
        if not os.path.exists(args.file_path):
            raise ValueError(f"文件不存在: {args.file_path}")
    
    # 设置影像尺寸相关参数
    size_options = {
        128: {"name": "小尺寸", "overlap": 16},
        512: {"name": "中等尺寸", "overlap": 32},
        1024: {"name": "大尺寸", "overlap": 32},
        2048: {"name": "超大尺寸", "overlap": 32},
        -1: {"name": "原始尺寸", "overlap": 32}
    }
    
    if args.edge_size in size_options:
        size_info = size_options[args.edge_size]
    else:
        # 自定义尺寸
        auto_overlap = max(16, args.edge_size // 32)
        overlap = min(auto_overlap, 32)
        size_info = {"name": f"自定义({args.edge_size}x{args.edge_size})", "overlap": overlap}
    
    use_large_processing = args.edge_size > 128 or args.edge_size == -1
    
    # 构建配置字典
    config = {
        'mode': args.mode,
        'edge_size': args.edge_size,
        'size_name': size_info["name"],
        'overlap': size_info["overlap"],
        'use_large_processing': use_large_processing,
        'output_dir': args.output_dir
    }
    
    # 根据模式添加特定参数
    if args.mode == 'coordinates':
        config.update({
            'lat': args.lat,
            'lon': args.lon,
            'start_date': args.start_date,
            'end_date': args.end_date
        })
    elif args.mode == 'sentinel_id':
        config['sentinel_id'] = args.sentinel_id
    elif args.mode == 'local_file':
        config['path'] = args.file_path
        # 对于本地文件，需要设置默认的波段映射
        # 这里假设是标准的Sentinel-2波段顺序
        config['band_mapping'] = {
            1: 'B02', 2: 'B03', 3: 'B04', 4: 'B05', 5: 'B06',
            6: 'B07', 7: 'B08', 8: 'B8A', 9: 'B11', 10: 'B12'
        }
    
    print(f"✅ 命令行参数解析完成: {args.mode}模式")
    return config


def main():
    """
    主执行函数
    """
    # 执行中文字体配置
    setup_chinese_font()

    # 检测系统性能
    system_config = detect_system_capabilities()

    # 获取用户输入（支持命令行参数和交互式模式）
    user_config = parse_command_line_args()

    print("=== Microsoft Planetary Computer + 超分辨率处理系统 ===")
    print("目的：从Planetary Computer下载或加载数据并进行AI超分辨率处理")
    
    try:
        original_data = None
        item_info = None
        geoinfo = None
        dataset = None  # 初始化dataset变量

        # 1. 根据用户选择下载或加载数据
        if user_config['mode'] == 'coordinates':
            print(f"\n📍 使用经纬度模式")
            print(f"目标位置: ({user_config['lat']:.6f}, {user_config['lon']:.6f})")
            print(f"时间范围: {user_config['start_date']} 到 {user_config['end_date']}")
            print(f"搜索范围: 约10km x 10km")
            
            # 显示可用的影像列表
            print(f"\n🔍 正在搜索可用影像...")
            catalog = Client.open(
                "https://planetarycomputer.microsoft.com/api/stac/v1"
            )
            
            # 计算10km范围的边界框
            km_per_degree = 111.32
            half_size_deg = 5 / km_per_degree  # 5km半径 = 10km范围
            bbox = [
                user_config['lon'] - half_size_deg,
                user_config['lat'] - half_size_deg,
                user_config['lon'] + half_size_deg,
                user_config['lat'] + half_size_deg
            ]
            
            search = catalog.search(
                collections=["sentinel-2-l2a"],
                bbox=bbox,
                datetime=f"{user_config['start_date']}/{user_config['end_date']}",
                limit=10
            )
            
            items = list(search.items())
            if len(items) == 0:
                print("❌ 未找到符合条件的影像，请调整搜索参数")
                exit(1)
            
            print(f"\n📋 找到 {len(items)} 个可用影像:")
            for i, item in enumerate(items):
                cloud_cover = item.properties.get('eo:cloud_cover', 'N/A')
                date_str = item.datetime.strftime('%Y-%m-%d %H:%M')
                print(f"  {i+1}. {item.id}")
                print(f"     日期: {date_str}, 云覆盖: {cloud_cover}%")
            
            # 使用第一个影像进行处理
            dataset, item_info = download_sentinel2_from_pc(
                lat=user_config['lat'],
                lon=user_config['lon'],
                start_date=user_config['start_date'],
                end_date=user_config['end_date'],
                max_items=3,
                edge_size=user_config['edge_size']
            )
            
        elif user_config['mode'] == 'sentinel_id':
            print(f"\n🆔 使用影像ID模式")
            print(f"目标影像ID: {user_config['sentinel_id']}")
            
            dataset, item_info = download_by_sentinel_id(
                user_config['sentinel_id'],
                edge_size=user_config['edge_size']
            )
            
        elif user_config['mode'] == 'local_file':
            print(f"\n📁 使用本地文件模式")
            original_data, geoinfo = load_data_from_local_tiff(
                file_path=user_config['path'],
                band_mapping=user_config['band_mapping']
            )
            # 如果用户选择了裁剪
            if user_config['edge_size'] > 0:
                print(f"✂️ 正在将影像裁剪为 {user_config['edge_size']}x{user_config['edge_size']}...")
                original_data, geoinfo = crop_to_target_size(
                    original_data, 
                    geoinfo, 
                    user_config['edge_size'], 
                    user_config['edge_size']
                )

        # 2. 数据预处理（区分在线和本地模式）
        if user_config['mode'] in ['coordinates', 'sentinel_id']:
            # 在线模式：使用xarray数据集
            if dataset is None:
                print("❌ 影像下载失败，程序退出")
                exit(1)
        
            print(f"\n💨 使用优化预处理算法...")
            print(f"📊 原始数据大小: {dataset.nbytes / (1024**3):.2f} GB" if hasattr(dataset, 'nbytes') else "")
            
            original_data = preprocess_data_optimized(
                dataset=dataset,
                target_size=user_config['edge_size'],
                system_config=system_config
            )
        else:
            # 本地文件模式：数据已经在上面加载完成
            print(f"\n💨 本地文件数据已加载完成...")
            print(f"📊 数据大小: {original_data.nbytes / (1024**3):.2f} GB")
        
        # 归一化处理
        print("🔢 数据归一化处理...")
        with tqdm(total=100, desc="归一化", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            # 归一化到0-1范围（Sentinel-2 L2A数据通常是0-10000范围）
            original_data_normalized = (original_data / 10000.0).astype(np.float32)
            pbar.update(50)
            original_data_normalized = np.clip(original_data_normalized, 0, 1)
            pbar.update(50)
        
        print(f"✅ 数据预处理完成，归一化到0-1范围")
        print(f"📏 处理数据形状: {original_data_normalized.shape}")
        
        # 释放原始数据内存
        del original_data
        
        # 3. 加载超分辨率模型（使用模型检查功能）
        print("\n正在加载超分辨率模型...")
        
        # 检查并下载模型
        if not check_and_download_model():
            print("❌ 模型加载失败，程序退出")
            exit(1)
        
        # 加载模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 获取脚本所在目录的绝对路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "model", "SEN2SRLite")
        
        print(f"📂 模型路径: {model_path}")
        model = mlstac.load(model_path).compiled_model(device=device)
        model = model.to(device)

        print(f"模型已加载到设备: {device}")
        
        # 4. 应用超分辨率模型
        print("\n🚀 正在进行超分辨率处理...")
        
        # 转换为PyTorch张量
        print("📊 准备数据...")
        with tqdm(total=100, desc="数据准备", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            X = torch.from_numpy(original_data_normalized).float().to(device)
            pbar.update(50)
            
            # 处理NaN值
            X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            pbar.update(50)
        
        print(f"✅ 数据已加载到 {device}")
        print(f"📏 原始数据形状: {X.shape}")
        print(f"🖼️ 处理模式: {user_config['size_name']}")
        
        # 应用模型 - 根据影像大小选择处理方式
        if user_config['use_large_processing']:
            print("🚀 使用大影像分块处理模式...")
            print(f"📏 分块重叠区域: {user_config['overlap']} 像素")
            
            with tqdm(total=100, desc="大影像AI处理", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]") as pbar:
                pbar.set_postfix_str("分块处理中...")
                with torch.no_grad():
                    # 使用sen2sr.predict_large进行大影像处理
                    # 该函数会自动进行128x128分块，overlap参数控制重叠区域
                    superX = sen2sr.predict_large(
                        model=model,
                        X=X,  # 输入张量
                        overlap=user_config['overlap'],  # 重叠区域
                    )
                pbar.update(100)
            
            print(f"✅ 大影像超分辨率处理完成！")
            print(f"🔧 使用了分块处理技术，避免显存不足问题")
            
        else:
            print("⚡ 使用标准处理模式...")
            with tqdm(total=100, desc="标准AI处理", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]") as pbar:
                pbar.set_postfix_str("模型推理中...")
                with torch.no_grad():
                    superX = model(X[None]).squeeze(0)
                pbar.update(100)
            
            print(f"✅ 标准超分辨率处理完成！")
        
        print(f"📏 原始数据形状: {X.shape}")
        print(f"📏 超分辨率结果形状: {superX.shape}")
        
        # 计算处理提升
        scale_factor = superX.shape[-1] / X.shape[-1]
        print(f"🚀 分辨率提升: {scale_factor:.1f}x")
        print(f"📊 像素数量增加: {(scale_factor**2):.1f}倍")
        
        # 5. 保存结果
        print("\n💾 正在保存处理结果...")
        
        # 将结果转换为numpy数组
        print("📤 转换数据格式...")
        with tqdm(total=100, desc="格式转换", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            original_numpy = X.cpu().numpy()
            pbar.update(50)
            super_numpy = superX.cpu().detach().numpy()
            pbar.update(50)
        
        print("✅ 数据转换完成，跳过统计计算以节约时间")

        # 创建输出目录 (修复 issue #3)
        output_dir = user_config.get('output_dir', 'results')
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存numpy格式
        np.save(f"{output_dir}/pc_original_data_{timestamp}.npy", original_numpy)
        np.save(f"{output_dir}/pc_super_resolution_{timestamp}.npy", super_numpy)
        
        # 计算分辨率信息
        original_resolution = 10  # Sentinel-2原始分辨率
        super_resolution = original_resolution / scale_factor
        
        # 转换数据格式用于GeoTIFF保存
        original_geotiff = (original_numpy * 10000).astype(np.uint16)
        super_geotiff = (super_numpy * 10000).astype(np.uint16)
        
        # 保存GeoTIFF格式
        print("\n正在保存GeoTIFF格式...")
        
        original_tiff_path = f"{output_dir}/pc_original_sentinel2_{timestamp}.tif"
        super_tiff_path = f"{output_dir}/pc_super_resolution_{timestamp}.tif"
        
        # 获取地理参数
        if user_config['mode'] == 'local_file':
            # 为原始数据保存使用正确的地理信息
            if geoinfo.get('padded', False):
                # 如果数据被预填充，使用原始尺寸的变换信息
                original_transform = geoinfo['transform']
                original_width = geoinfo['original_width']
                original_height = geoinfo['original_height']
            else:
                # 如果没有填充，使用当前变换信息
                original_transform = geoinfo['transform']
                original_width = geoinfo['width']
                original_height = geoinfo['height']
            
            save_geotiff(
                data=original_geotiff,
                output_path=original_tiff_path,
                resolution=original_resolution,
                crs=geoinfo['crs'],
                transform=original_transform
            )

            # 更新超分结果的transform
            # 计算实际的缩放因子
            super_scale_x = original_width / super_geotiff.shape[2]
            super_scale_y = original_height / super_geotiff.shape[1]
            
            super_transform = original_transform * original_transform.scale(super_scale_x, super_scale_y)
            
            save_geotiff(
                data=super_geotiff,
                output_path=super_tiff_path,
                resolution=super_resolution,
                crs=geoinfo['crs'],
                transform=super_transform
            )
        else: # 在线模式
            if user_config['mode'] == 'coordinates':
                center_lat = user_config['lat']
                center_lon = user_config['lon']
            else:
                # 从影像边界框计算中心点
                bbox = item_info.bbox
                center_lat = (bbox[1] + bbox[3]) / 2
                center_lon = (bbox[0] + bbox[2]) / 2
            
            save_geotiff(
                data=original_geotiff,
                output_path=original_tiff_path,
                lat=center_lat,
                lon=center_lon,
                resolution=original_resolution,
                crs="EPSG:4326"
            )

            save_geotiff(
                data=super_geotiff,
                output_path=super_tiff_path,
                lat=center_lat,
                lon=center_lon,
                resolution=super_resolution,
                crs="EPSG:4326"
            )

        # 6. 可视化结果
        print("\n正在生成可视化结果...")
        
        # 创建RGB合成图像用于显示
        def create_rgb_image(data, rgb_indices=[2, 1, 0]):  # B04, B03, B02对应红绿蓝
            """创建RGB合成图像"""
            if len(rgb_indices) > data.shape[0]:
                # 如果波段数不够，使用前三个波段
                rgb_indices = [min(i, data.shape[0]-1) for i in range(3)]
            
            rgb_data = data[rgb_indices]
            rgb_data = np.transpose(rgb_data, (1, 2, 0))
            rgb_data = np.clip(rgb_data, 0, 1)
            return rgb_data
        
        # 创建RGB图像
        original_rgb = create_rgb_image(original_numpy)
        super_rgb = create_rgb_image(super_numpy)
        
        # 绘制对比图
        plt.figure(figsize=(15, 6))
        
        # 原始图像
        plt.subplot(1, 3, 1)
        plt.imshow(original_rgb)
        plt.title(f'原始Sentinel-2图像\n分辨率: {original_rgb.shape[0]}x{original_rgb.shape[1]}\n数据源: Microsoft Planetary Computer')
        plt.axis('off')
        
        # 超分辨率图像  
        plt.subplot(1, 3, 2)
        plt.imshow(super_rgb)
        plt.title(f'超分辨率图像\n分辨率: {super_rgb.shape[0]}x{super_rgb.shape[1]}\n增强: SEN2SR模型')
        plt.axis('off')
        
        # 显示信息
        plt.subplot(1, 3, 3)
        plt.text(0.5, 0.8, f'处理完成信息', ha='center', va='center', fontsize=14, weight='bold')
        
        # 重新组织的逻辑以修复错误
        center_lat, center_lon = 0, 0 # Default values
        
        if user_config['mode'] == 'local_file':
            center_lat = geoinfo['center_lat']
            center_lon = geoinfo['center_lon']
            plt.text(0.5, 0.65, f'数据来源: 本地文件', ha='center', va='center', fontsize=10)
            plt.text(0.5, 0.55, f'文件路径: \...{os.path.basename(user_config["path"])}', ha='center', va='center', fontsize=8)
        else: # 在线模式
            plt.text(0.5, 0.65, f'数据来源: Planetary Computer', ha='center', va='center', fontsize=10)
            if item_info:
                bbox = item_info.bbox
                center_lat = (bbox[1] + bbox[3]) / 2
                center_lon = (bbox[0] + bbox[2]) / 2
                plt.text(0.5, 0.55, f'数据时间: {item_info.datetime.strftime("%Y-%m-%d")}', ha='center', va='center', fontsize=10)
                
                if user_config['mode'] == 'sentinel_id':
                    plt.text(0.5, 0.45, f'影像ID: {user_config["sentinel_id"][:20]}...', ha='center', va='center', fontsize=8)
                else: # 坐标模式
                    plt.text(0.5, 0.45, f'影像ID: {item_info.id[:20]}...', ha='center', va='center', fontsize=8)
            else: # 在线模式但item_info获取失败的后备情况
                if user_config['mode'] == 'coordinates':
                    center_lat = user_config['lat']
                    center_lon = user_config['lon']
        
        plt.text(0.5, 0.35, f'放大倍数: {scale_factor:.1f}x', ha='center', va='center', fontsize=12)
        plt.text(0.5, 0.25, f'原始分辨率: {original_resolution}m', ha='center', va='center', fontsize=10)
        plt.text(0.5, 0.15, f'结果分辨率: {super_resolution:.2f}m', ha='center', va='center', fontsize=10)
        plt.text(0.5, 0.05, f'位置: ({center_lat:.4f}, {center_lon:.4f})', ha='center', va='center', fontsize=10)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.axis('off')
        
        plt.tight_layout()
        
        # 保存对比图
        comparison_file = f"{output_dir}/pc_comparison_{timestamp}.png"
        plt.savefig(comparison_file, dpi=300, bbox_inches='tight')
        print(f"对比图已保存: {comparison_file}")
        
        # 显示图像
        plt.show()

        # 7. 输出总结
        print("\n" + "="*60)
        print("🎉 处理完成！文件保存总结:")
        print(f"- 原始数据 (numpy): pc_original_data_{timestamp}.npy")
        print(f"- 超分辨率结果 (numpy): pc_super_resolution_{timestamp}.npy") 
        print(f"- 原始数据 (GeoTIFF): pc_original_sentinel2_{timestamp}.tif")
        print(f"- 超分辨率结果 (GeoTIFF): pc_super_resolution_{timestamp}.tif")
        print(f"- 对比图像: pc_comparison_{timestamp}.png")
        
        print(f"\n📊 处理统计:")
        if user_config['mode'] == 'coordinates':
            print(f"- 输入模式: 经纬度坐标")
            print(f"- 搜索位置: ({user_config['lat']:.6f}, {user_config['lon']:.6f})")
            print(f"- 时间范围: {user_config['start_date']} 到 {user_config['end_date']}")
        elif user_config['mode'] == 'sentinel_id':
            print(f"- 输入模式: Sentinel-2影像ID")
            print(f"- 影像ID: {user_config['sentinel_id']}")
        else: # local_file
            print(f"- 输入模式: 本地GeoTIFF文件")
            print(f"- 文件路径: {user_config['path']}")

        print(f"- 影像尺寸: {user_config['size_name']}", end="")
        if user_config['edge_size'] > 0:
            print(f" ({user_config['edge_size']}x{user_config['edge_size']})")
        else:
            print(f" ({original_data_normalized.shape[2]}x{original_data_normalized.shape[1]})")

        # 更新处理模式的显示
        final_processing_mode = '标准处理'
        is_large = False
        if user_config['edge_size'] == -1 and (original_data_normalized.shape[1] > 128 or original_data_normalized.shape[2] > 128):
            is_large = True
        elif user_config['edge_size'] > 128:
            is_large = True
            
        if is_large:
            final_processing_mode = '大影像分块处理'

        print(f"- 处理模式: {final_processing_mode}")
        if final_processing_mode == '大影像分块处理':
            print(f"- 分块重叠: {user_config['overlap']} 像素")
        print(f"- 分辨率提升: {scale_factor:.1f}倍")
        print(f"- 原始分辨率: {original_resolution}m -> 结果分辨率: {super_resolution:.2f}m")
        print(f"- 处理设备: {device}")

        if user_config['mode'] != 'local_file' and item_info:
            print(f"- 数据来源: Microsoft Planetary Computer")
            print(f"- 影像日期: {item_info.datetime.strftime('%Y-%m-%d %H:%M')}")
            cloud_cover = item_info.properties.get('eo:cloud_cover', 'N/A')
            print(f"- 云覆盖率: {cloud_cover}%")
        
        print("\n🚀 系统特色:")
        print("✅ 多源输入 - 支持在线搜索、影像ID和本地文件")
        print("✅ 快速处理 - 已优化去除耗时的栅格统计功能")
        print("✅ 智能分块 - 大影像自动分块处理，避免内存不足")
        print("✅ 地理信息 - 保留完整的地理坐标和投影信息")
        print("✅ 多格式输出 - 支持numpy和GeoTIFF格式")
        print("✅ 进度可视化 - 全程进度条显示，处理状态实时可见")
        
        print("\n" + "="*60)
        print("🎊 超分辨率处理成功完成！")
        print("="*60)

    except Exception as e:
        print(f"\n❌ 处理过程中发生错误: {e}")
        print("\n📋 错误排查建议:")
        print("1. 检查网络连接，确保能访问Microsoft Planetary Computer")
        print("2. 检查输入的经纬度或影像ID是否正确")
        print("3. 检查模型文件是否正确下载")
        print("4. 检查GPU/CPU内存是否足够")
        print("5. 尝试选择更小的影像尺寸")
        
        import traceback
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