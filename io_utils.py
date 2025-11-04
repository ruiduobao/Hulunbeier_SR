import os
import time
import rasterio
import numpy as np
import mlstac
from tqdm import tqdm
from rasterio.transform import from_bounds
from rasterio.crs import CRS

def save_geotiff(data, output_path, resolution, crs, transform=None, lat=None, lon=None, fast_mode=False):
    """
    保存数据为GeoTIFF格式，包含地理空间信息
    
    参数:
    data: numpy数组，形状为 [波段数, 高度, 宽度]
    output_path: 输出文件路径
    resolution: 像元分辨率（米）
    crs: 坐标参考系统
    transform (optional): 仿射变换矩阵。如果提供，则优先使用。
    lat (optional): 中心纬度 (如果transform未提供)
    lon (optional): 中心经度 (如果transform未提供)
    fast_mode (optional): 是否启用快速模式（无压缩，更快的写入速度）
    """
    
    # 获取数据形状信息
    if len(data.shape) == 3:
        bands, height, width = data.shape
    else:
        # 如果是二维数据，添加波段维度
        height, width = data.shape
        bands = 1
        data = data[np.newaxis, :, :]
    
    # 如果提供了transform，直接使用
    if transform is None:
        if lat is None or lon is None:
            raise ValueError("必须提供transform或lat/lon")
        
        # 计算地理边界
        # 假设输入的lat/lon是图像中心点
        pixel_size_deg = resolution / 111320  # 近似转换：1度约等于111320米
        half_width = (width * pixel_size_deg) / 2
        half_height = (height * pixel_size_deg) / 2
        
        # 计算边界坐标
        west = lon - half_width
        east = lon + half_width
        north = lat + half_height
        south = lat - half_height
        
        # 创建仿射变换矩阵
        transform = from_bounds(west, south, east, north, width, height)
    
    # 设置坐标参考系统
    # 确保crs是rasterio可以理解的格式
    if not isinstance(crs, CRS):
        try:
            crs_obj = CRS.from_string(crs)
        except Exception:
            print(f"警告：无法解析CRS字符串'{crs}'。使用默认EPSG:4326。")
            crs_obj = CRS.from_string("EPSG:4326")
    else:
        crs_obj = crs
    
    # 根据fast_mode选择不同的保存策略
    if fast_mode:
        # 快速模式：无压缩，使用更大的块大小和缓冲区
        profile = {
            'driver': 'GTiff',
            'height': height,
            'width': width,
            'count': bands,
            'dtype': data.dtype,
            'crs': crs_obj,
            'transform': transform,
            'BIGTIFF': 'YES',
            'TILED': 'YES',           # 使用瓦片格式，提高I/O性能
            'BLOCKXSIZE': 512,        # 更大的块大小
            'BLOCKYSIZE': 512,
            'NUM_THREADS': 'ALL_CPUS' # 使用所有CPU核心
        }
    else:
        # 标准模式：LZW压缩，平衡文件大小和速度
        profile = {
            'driver': 'GTiff',
            'height': height,
            'width': width,
            'count': bands,
            'dtype': data.dtype,
            'crs': crs_obj,
            'transform': transform,
            'compress': 'lzw',
            'BIGTIFF': 'YES'
        }
    
    # 保存为GeoTIFF
    with rasterio.open(output_path, 'w', **profile) as dst:
        if bands == 1:
            dst.write(data[0], 1)  # 单波段
        else:
            for i in range(bands):
                dst.write(data[i], i + 1)  # 多波段，波段索引从1开始
    
    mode_info = "快速模式（无压缩）" if fast_mode else "标准模式（LZW压缩）"
    print(f"GeoTIFF文件已保存: {output_path}")
    print(f"  - 尺寸: {width} x {height}")
    print(f"  - 波段数: {bands}")
    print(f"  - 坐标系: {crs_obj.to_string()}")
    print(f"  - 保存模式: {mode_info}")

def save_geotiff_with_metadata(data, output_path, resolution, crs, transform=None, lat=None, lon=None, band_stats=None, original_band_count=None):
    """
    保存数据为GeoTIFF格式，包含地理空间信息和波段统计元数据
    
    参数:
    data: numpy数组，形状为 [波段数, 高度, 宽度]
    output_path: 输出文件路径
    resolution: 像元分辨率（米）
    crs: 坐标参考系统
    transform (optional): 仿射变换矩阵。如果提供，则优先使用。
    lat (optional): 中心纬度 (如果transform未提供)
    lon (optional): 中心经度 (如果transform未提供)
    band_stats (optional): 波段统计信息字典
    original_band_count (optional): 原始波段数
    """
    
    # 获取数据形状信息
    if len(data.shape) == 3:
        bands, height, width = data.shape
    else:
        # 如果是二维数据，添加波段维度
        height, width = data.shape
        bands = 1
        data = data[np.newaxis, :, :]
    
    # 如果提供了transform，直接使用
    if transform is None:
        if lat is None or lon is None:
            raise ValueError("必须提供transform或lat/lon")
        
        # 计算地理边界
        # 假设输入的lat/lon是图像中心点
        pixel_size_deg = resolution / 111320  # 近似转换：1度约等于111320米
        half_width = (width * pixel_size_deg) / 2
        half_height = (height * pixel_size_deg) / 2
        
        # 计算边界坐标
        west = lon - half_width
        east = lon + half_width
        north = lat + half_height
        south = lat - half_height
        
        # 创建仿射变换矩阵
        transform = from_bounds(west, south, east, north, width, height)
    
    # 设置坐标参考系统
    # 确保crs是rasterio可以理解的格式
    if not isinstance(crs, CRS):
        try:
            crs_obj = CRS.from_string(crs)
        except Exception:
            print(f"警告：无法解析CRS字符串'{crs}'。使用默认EPSG:4326。")
            crs_obj = CRS.from_string("EPSG:4326")
    else:
        crs_obj = crs
    
    # 保存为GeoTIFF（支持BigTIFF格式）
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=bands,
        dtype=data.dtype,
        crs=crs_obj,
        transform=transform,
        compress='lzw',  # LZW压缩，减小文件大小
        BIGTIFF='YES'    # 启用BigTIFF支持，处理大于4GB的文件
    ) as dst:
        # 写入波段数据
        if bands == 1:
            dst.write(data[0], 1)  # 单波段
        else:
            for i in range(bands):
                dst.write(data[i], i + 1)  # 多波段，波段索引从1开始
        
        # 添加元数据
        metadata = {
            'PROCESSING': 'SEN2SR Super Resolution',
            'RESOLUTION': f'{resolution}m',
            'CREATION_TIME': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        if original_band_count is not None:
            metadata['ORIGINAL_BAND_COUNT'] = str(original_band_count)
            if original_band_count == 4:
                metadata['BAND_DESCRIPTION'] = 'B02,B03,B04,B08 (Blue,Green,Red,NIR)'
            else:
                metadata['BAND_DESCRIPTION'] = 'Full Sentinel-2 bands'
        
        # 添加波段统计信息到元数据
        if band_stats:
            for band_name, stats in band_stats.items():
                for stat_name, stat_value in stats.items():
                    metadata[f'{band_name.upper()}_{stat_name.upper()}'] = f'{stat_value:.2f}'
        
        dst.update_tags(**metadata)
        
        # 为每个波段设置描述
        if original_band_count == 4:
            band_descriptions = ['Blue (B02)', 'Green (B03)', 'Red (B04)', 'NIR (B08)']
            for i, desc in enumerate(band_descriptions[:bands]):
                dst.set_band_description(i + 1, desc)
        else:
            # 标准10波段描述
            band_descriptions = [
                'Blue (B02)', 'Green (B03)', 'Red (B04)', 'Red Edge 1 (B05)',
                'Red Edge 2 (B06)', 'Red Edge 3 (B07)', 'NIR (B08)', 'NIR Narrow (B8A)',
                'SWIR 1 (B11)', 'SWIR 2 (B12)'
            ]
            for i, desc in enumerate(band_descriptions[:bands]):
                dst.set_band_description(i + 1, desc)
    
    print(f"GeoTIFF文件已保存: {output_path}")
    print(f"  - 尺寸: {width} x {height}")
    print(f"  - 波段数: {bands}")
    print(f"  - 坐标系: {crs_obj.to_string()}")
    if band_stats:
        print(f"  - 波段统计: 已添加到元数据")
    if original_band_count:
        print(f"  - 原始波段数: {original_band_count}")

def check_and_download_model(model_path="model/SEN2SRLite", model_url="https://huggingface.co/tacofoundation/sen2sr/resolve/main/SEN2SRLite/main/mlm.json"):
    """
    检查模型是否已存在，如果不存在则下载
    目的：避免重复下载模型，提高运行效率
    
    参数:
    model_path: 模型存储路径
    model_url: 模型下载URL
    
    返回:
    bool: True表示模型可用（已存在或下载成功），False表示下载失败
    """
    import os
    
    # 获取脚本所在目录的绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 构建模型的绝对路径
    if os.path.isabs(model_path):
        abs_model_path = model_path
    else:
        abs_model_path = os.path.join(script_dir, model_path)
    
    # 检查关键模型文件是否存在（检查多个文件确保模型完整）
    required_files = ["mlm.json", "sr_model.safetensor", "sr_hard_constraint.safetensor"]
    missing_files = []
    
    for file_name in required_files:
        file_path = os.path.join(abs_model_path, file_name)
        if not os.path.exists(file_path):
            missing_files.append(file_name)
    
    if not missing_files:
        print(f"✅ 模型已存在: {abs_model_path}")
        print("⚡ 跳过下载，直接使用现有模型")
        return True
    else:
        print(f"❌ 模型文件不完整，缺少文件: {missing_files}")
        print(f"📂 检查路径: {abs_model_path}")
        
        # 检查目录是否存在
        if os.path.exists(abs_model_path):
            print(f"📁 模型目录存在，但缺少必要文件")
            print(f"📋 目录中现有文件:")
            try:
                existing_files = os.listdir(abs_model_path)
                for file in existing_files:
                    print(f"   - {file}")
            except Exception as e:
                print(f"   无法列出文件: {e}")
        else:
            print(f"📁 模型目录不存在: {abs_model_path}")
        
        print(f"📥 开始下载缺失的模型文件...")
        print(f"🔗 下载地址: {model_url}")
        print(f"📂 保存路径: {abs_model_path}")
        
        try:
            # 确保目录存在
            os.makedirs(abs_model_path, exist_ok=True)
            
            # 模拟下载进度
            with tqdm(total=100, desc="下载模型", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:
                pbar.update(10)
                time.sleep(0.5)
                
                # 下载模型
                mlstac.download(
                    file=model_url,
                    output_dir=abs_model_path,
                )
                
                pbar.update(80)
                time.sleep(0.3)
                pbar.update(10)
                
            # 重新检查文件是否下载成功
            model_file = os.path.join(abs_model_path, "mlm.json")
            print(f"✅ 模型下载完成: {model_file}")
            
            # 检查文件大小
            if os.path.exists(model_file):
                file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
                print(f"📊 模型文件大小: {file_size:.2f} MB")
                
            return True
        except Exception as e:
            print(f"❌ 模型下载失败: {e}")
            print(f"💡 提示: 请检查网络连接或手动下载模型文件到 {abs_model_path}")
            return False

def get_user_input():
    """
    获取用户输入选择
    目的：让用户选择输入经纬度还是Sentinel-2影像ID，以及影像处理尺寸
    
    返回:
    dict: 包含用户选择和相关参数的字典
    """
    print("\n" + "="*60)
    print("🛰️  Sentinel-2 超分辨率处理系统")
    print("="*60)
    print("请选择数据获取方式:")
    print("1. 输入经纬度坐标（在线搜索）")
    print("2. 输入Sentinel-2影像ID（在线下载）")
    print("3. 从本地GeoTIFF文件加载")
    print("="*60)
    
    while True:
        choice = input("请输入选择 (1, 2, 或 3): ").strip()
        
        if choice in ["1", "2", "3"]:
            break
        else:
            print("❌ 请输入1、2或3")
    
    # 获取影像尺寸选择
    print("\n" + "="*60)
    print("🖼️  影像尺寸选择")
    print("="*60)
    print("请选择处理的影像尺寸:")
    print("1. 小尺寸 (128x128 像素) - 快速测试")
    print("2. 中等尺寸 (512x512 像素) - 平衡处理")
    print("3. 大尺寸 (1024x1024 像素) - 完整影像")
    print("4. 超大尺寸 (2048x2048 像素) - 最高质量")
    # print("5. 自定义尺寸")
    # print("6. 使用文件原始尺寸（不裁剪）")
    print("="*60)
    
    size_options = {
        "1": {"size": 128, "name": "小尺寸", "overlap": 16},
        "2": {"size": 512, "name": "中等尺寸", "overlap": 32}, 
        "3": {"size": 1024, "name": "大尺寸", "overlap": 32},
        "4": {"size": 2048, "name": "超大尺寸", "overlap": 32}
    }
    
    while True:
        size_choice = input("请输入尺寸选择 (1-6): ").strip()
        
        if size_choice in size_options:
            edge_size = size_options[size_choice]["size"]
            size_name = size_options[size_choice]["name"]
            overlap = size_options[size_choice]["overlap"]
            print(f"✅ 选择了{size_name}: {edge_size}x{edge_size} 像素")
            break
        elif size_choice == "5":
            while True:
                try:
                    edge_size = int(input("请输入自定义尺寸 (像素, 建议128-4096): "))
                    if 64 <= edge_size <= 8192:
                        # 自动计算overlap，但确保不会导致sen2sr.predict_large出错
                        # sen2sr.predict_large使用固定128x128分块，overlap必须<128
                        auto_overlap = max(16, edge_size // 32)  # 自动计算
                        overlap = min(auto_overlap, 32)  # 限制最大32，安全值
                        size_name = f"自定义({edge_size}x{edge_size})"
                        print(f"✅ 选择了自定义尺寸: {edge_size}x{edge_size} 像素")
                        print(f"📏 自动设置重叠区域: {overlap} 像素（安全模式）")
                        break
                    else:
                        print("❌ 尺寸必须在64到8192之间")
                except ValueError:
                    print("❌ 请输入有效的数字")
            break
        elif size_choice == "6":
            edge_size = -1 # 特殊标记，表示不裁剪
            size_name = "原始尺寸"
            overlap = 32 # 安全值
            print("✅ 选择了使用文件原始尺寸")
            break
        else:
            print("❌ 请输入1-6之间的数字")
    
    # 处理模式选择
    # 注意：对于本地文件的原始尺寸，我们仍然需要根据其大小决定是否分块
    use_large_processing = edge_size > 128 or edge_size == -1
    if use_large_processing:
        print(f"🚀 将使用大影像处理模式 (分块处理，重叠={overlap}像素)")
    else:
        print(f"⚡ 将使用标准处理模式")
    
    if choice == "1":
        print("\n📍 您选择了经纬度输入模式")
        
        # 获取经纬度
        while True:
            try:
                lat = float(input("请输入纬度 (例: 39.5): "))
                if -90 <= lat <= 90:
                    break
                else:
                    print("❌ 纬度必须在-90到90之间")
            except ValueError:
                print("❌ 请输入有效的数字")
        
        while True:
            try:
                lon = float(input("请输入经度 (例: 115.0): "))
                if -180 <= lon <= 180:
                    break
                else:
                    print("❌ 经度必须在-180到180之间")
            except ValueError:
                print("❌ 请输入有效的数字")
        
        # 获取时间范围
        start_date = input("请输入开始日期 (格式: YYYY-MM-DD, 默认: 2023-06-01): ").strip()
        if not start_date:
            start_date = "2023-06-01"
            
        end_date = input("请输入结束日期 (格式: YYYY-MM-DD, 默认: 2023-06-30): ").strip()
        if not end_date:
            end_date = "2023-06-30"
        
        # 新增：获取自定义输出目录
        print("\n" + "="*60)
        output_dir = input("📂 请输入结果保存的文件夹路径 (默认: results): ").strip().strip('"')
        if not output_dir:
            output_dir = "results"
        print(f"✅ 结果将保存到: {output_dir}")
        print("="*60)

        return {
            'mode': 'coordinates',
            'lat': lat,
            'lon': lon,
            'start_date': start_date,
            'end_date': end_date,
            'edge_size': edge_size,
            'size_name': size_name,
            'overlap': overlap,
            'use_large_processing': use_large_processing,
            'output_dir': output_dir
        }
        
    elif choice == "2":
        print("\n🆔 您选择了影像ID输入模式")
        print("示例ID: S2A_MSIL2A_20230606T030531_R075_T50SLJ_20240916T181427")
        print("注意：请确保输入完整的Sentinel-2 L2A影像ID")
        
        sentinel_id = input("请输入Sentinel-2影像ID: ").strip()
        if sentinel_id:
            # 新增：获取自定义输出目录
            print("\n" + "="*60)
            output_dir = input("📂 请输入结果保存的文件夹路径 (默认: results): ").strip().strip('"')
            if not output_dir:
                output_dir = "results"
            print(f"✅ 结果将保存到: {output_dir}")
            print("="*60)

            return {
                'mode': 'sentinel_id',
                'sentinel_id': sentinel_id,
                'edge_size': edge_size,
                'size_name': size_name,
                'overlap': overlap,
                'use_large_processing': use_large_processing,
                'output_dir': output_dir
            }
        else:
            print("❌ 影像ID不能为空")
            return get_user_input()  # 递归重新获取输入
            
    elif choice == "3":
        print("\n📁 您选择了本地文件输入模式")
        while True:
            file_path = input("请输入本地GeoTIFF文件路径: ").strip().strip('"') # 移除可能的引号
            if os.path.exists(file_path) and file_path.lower().endswith(('.tif', '.tiff')):
                break
            else:
                print("❌ 文件不存在或不是有效的TIFF文件，请重新输入。")

        # Open file to check band count
        with rasterio.open(file_path) as src:
            n_bands = src.count
            file_width = src.width
            file_height = src.height

        print(f"✅ 文件包含 {n_bands} 个波段。请将它们映射到所需的10个Sentinel-2波段。")
        s2_bands_required = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
        band_mapping = {}  # 从list改为dict
        available_s2_bands = list(s2_bands_required) # Create a copy to modify

        for i in range(n_bands):
            if not available_s2_bands: # 如果所有S2波段都已映射，则提前退出
                print("✅ 所有必需的Sentinel-2波段都已映射。")
                break
            
            print("-" * 20)
            print(f"请为文件中的 **波段 {i+1}** 选择对应的Sentinel-2波段:")
            # Display available choices
            print("  0. 跳过此波段 (非Sentinel-2波段)")
            for idx, b_name in enumerate(available_s2_bands):
                print(f"  {idx+1}. {b_name}")

            while True:
                try:
                    choice_idx = int(input(f"  -> 请输入选择 (0-{len(available_s2_bands)}): "))
                    if choice_idx == 0:
                        print(f"  -> 已跳过文件波段 {i+1}")
                        break # 跳过此文件波段
                    elif 1 <= choice_idx <= len(available_s2_bands):
                        selected_band = available_s2_bands.pop(choice_idx - 1) # 从可用列表移除
                        band_mapping[selected_band] = i  # 映射S2名称到文件波段索引 (0-based)
                        print(f"  -> 文件波段 {i+1} 已映射为: {selected_band}")
                        break
                    else:
                        print(f"❌ 无效选择。请输入0到{len(available_s2_bands)}之间的数字。")
                except ValueError:
                    print("❌ 请输入有效的数字。")
        
        # 验证所有必需的波段是否都已映射
        mapped_bands = set(band_mapping.keys())
        required_set = set(s2_bands_required)
        if mapped_bands != required_set:
            print("\n❌ 错误：波段映射不完整！")
            missing_bands = required_set - mapped_bands
            if missing_bands:
                print(f"  - 缺少以下必需波段的映射: {sorted(list(missing_bands))}")
            print("请重新运行并确保所有10个必需的Sentinel-2波段都被正确映射。")
            exit(1)
        
        # 如果选择了原始尺寸，现在更新edge_size
        if edge_size == -1:
            # 对于非方形图像，分块处理逻辑将处理
            # 我们将edge_size设置为-1作为一个标志，在主流程中处理
            print(f"文件原始尺寸为 {file_width}x{file_height}，将直接使用此尺寸。")
        
        # 确定是否使用大影像处理
        use_large_processing = (edge_size == -1) or (edge_size > 128)
        if use_large_processing and edge_size != -1:
             print(f"🚀 将使用大影像处理模式 (分块处理，重叠={overlap}像素)")
        elif not use_large_processing:
             print(f"⚡ 将使用标准处理模式")

        # 新增：获取自定义输出目录
        print("\n" + "="*60)
        output_dir = input("📂 请输入结果保存的文件夹路径 (默认: results): ").strip().strip('"')
        if not output_dir:
            output_dir = "results"
        print(f"✅ 结果将保存到: {output_dir}")
        print("="*60)

        return {
            'mode': 'local_file',
            'path': file_path,
            'band_mapping': band_mapping,
            'edge_size': edge_size,
            'size_name': size_name,
            'overlap': overlap,
            'use_large_processing': use_large_processing,
            'output_dir': output_dir
        }