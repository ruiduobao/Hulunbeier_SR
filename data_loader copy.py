import time
import rasterio
import numpy as np
from tqdm import tqdm
import planetary_computer as pc
from pystac_client import Client
from odc.stac import stac_load

def load_data_from_local_tiff(file_path, band_mapping, prepad_to_256=True):
    """
    从本地GeoTIFF文件加载数据
    目的：支持用户使用自己的遥感数据进行超分辨率处理
    
    参数:
    file_path: GeoTIFF文件路径
    band_mapping: 波段映射字典，将Sentinel-2波段名映射到文件中的波段索引
    prepad_to_256: 是否预填充到256的倍数（避免sen2sr.predict_large分块错误）
    
    返回:
    tuple: (data_array, geo_info) 
    """
    print(f"📁 正在加载本地GeoTIFF文件: {file_path}")
    
    try:
        with rasterio.open(file_path) as src:
            # 获取基本信息
            print(f"📏 文件信息:")
            print(f"  - 尺寸: {src.width} x {src.height}")
            print(f"  - 波段数: {src.count}")
            print(f"  - 数据类型: {src.dtypes[0]}")
            print(f"  - 坐标系: {src.crs}")
            
            # 获取地理信息
            transform = src.transform
            crs = src.crs
            bounds = src.bounds
            
            # 计算中心点
            center_lon = (bounds.left + bounds.right) / 2
            center_lat = (bounds.bottom + bounds.top) / 2
            
            print(f"  - 地理范围: {bounds}")
            print(f"  - 中心点: ({center_lat:.6f}, {center_lon:.6f})")
            
            # 确保波段映射覆盖所有必需的波段
            required_bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
            missing_bands = set(required_bands) - set(band_mapping.keys())
            if missing_bands:
                raise ValueError(f"缺少必需波段的映射: {sorted(list(missing_bands))}")
            
            # 读取并重新排列波段数据
            print("📡 正在读取波段数据...")
            data_list = []
            
            with tqdm(total=len(required_bands), desc="读取波段", unit="band") as pbar:
                for band_name in required_bands:
                    band_index = band_mapping[band_name]  # 0-based索引
                    
                    # 读取波段数据（rasterio使用1-based索引）
                    band_data = src.read(band_index + 1)  
                    data_list.append(band_data)
                    
                    pbar.set_postfix_str(f"{band_name}")
                    pbar.update(1)
            
            # 合并为3D数组 [波段, 高度, 宽度]
            original_data = np.stack(data_list, axis=0)
            original_height, original_width = original_data.shape[1], original_data.shape[2]
            
            print(f"✅ 数据读取完成，形状: {original_data.shape}")
            
            # 🔧 新增：确保尺寸能被256整除（修复sen2sr.predict_large分块问题）
            if prepad_to_256:
                print("🔧 检查数据尺寸是否能被256整除...")
                
                # 计算需要填充的尺寸
                target_height = ((original_height + 255) // 256) * 256  # 向上取整到256的倍数
                target_width = ((original_width + 255) // 256) * 256
                
                if target_height != original_height or target_width != original_width:
                    print(f"⚠️ 原始尺寸 {original_height}x{original_width} 不能被256整除")
                    print(f"🔧 填充到 {target_height}x{target_width} 以避免分块错误")
                    
                    # 创建填充后的数组
                    padded_data = np.zeros((original_data.shape[0], target_height, target_width), 
                                         dtype=original_data.dtype)
                    
                    # 中心填充原始数据
                    pad_y = (target_height - original_height) // 2
                    pad_x = (target_width - original_width) // 2
                    
                    padded_data[:, 
                               pad_y:pad_y + original_height, 
                               pad_x:pad_x + original_width] = original_data
                    
                    # 更新transform以反映填充
                    # 计算填充对左上角坐标的影响
                    pad_west, pad_north = transform * (-pad_x, -pad_y)
                    padded_transform = rasterio.Affine(
                        transform.a, transform.b, pad_west,
                        transform.d, transform.e, pad_north
                    )
                    
                    # 构建地理信息字典
                    geo_info = {
                        'transform': padded_transform,
                        'crs': crs,
                        'width': target_width,
                        'height': target_height,
                        'center_lat': center_lat,
                        'center_lon': center_lon,
                        'original_width': original_width,  # 保存原始尺寸
                        'original_height': original_height,
                        'padded': True,  # 标记已填充
                        'pad_x': pad_x,
                        'pad_y': pad_y
                    }
                    
                    print(f"✅ 数据已填充到256的倍数: {target_height}x{target_width}")
                    return padded_data, geo_info
                else:
                    print("✅ 数据尺寸已是256的倍数，无需填充")
                    
            # 如果不需要填充或尺寸已经是128的倍数
            geo_info = {
                'transform': transform,
                'crs': crs,
                'width': original_width,
                'height': original_height,
                'center_lat': center_lat,
                'center_lon': center_lon,
                'original_width': original_width,
                'original_height': original_height,
                'padded': False
            }
            
            return original_data, geo_info
            
    except Exception as e:
        print(f"❌ 读取GeoTIFF文件失败: {e}")
        raise e

def download_sentinel2_from_pc(lat, lon, start_date, end_date, max_items=5, edge_size=128):
    """
    从Microsoft Planetary Computer下载Sentinel-2数据
    目的：使用Planetary Computer API获取指定地点和时间的Sentinel-2 L2A数据
    
    参数:
    lat: 中心纬度
    lon: 中心经度
    start_date: 开始日期 (格式: "YYYY-MM-DD")
    end_date: 结束日期 (格式: "YYYY-MM-DD")
    max_items: 最大数据条目数
    edge_size: 图像边长（像素）
    
    返回:
    xarray.Dataset: 包含Sentinel-2数据的数据集
    """
    print("🌐 正在连接Microsoft Planetary Computer...")
    
    # 连接到Planetary Computer STAC API
    with tqdm(total=100, desc="连接API", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
        catalog = Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=pc.sign_inplace  # 自动签名以获取数据访问权限
        )
        pbar.update(50)
        time.sleep(0.5)  # 模拟连接时间
        pbar.update(50)
    
    # 定义搜索区域（小范围边界框）
    print("📍 计算搜索区域...")
    # 根据edge_size和10米分辨率计算边界框大小
    # edge_size=128像素，10米分辨率 = 1.28公里边长
    km_per_degree = 111.32  # 大约111.32公里每度
    half_size_deg = (edge_size * 10 / 1000) / (2 * km_per_degree)  # 转换为度数
    
    bbox = [
        lon - half_size_deg,  # 西经界
        lat - half_size_deg,  # 南纬界  
        lon + half_size_deg,  # 东经界
        lat + half_size_deg   # 北纬界
    ]
    
    print(f"搜索区域边界框: {bbox}")
    print(f"搜索时间范围: {start_date} 到 {end_date}")
    
    # 搜索Sentinel-2 L2A数据
    print("🔍 正在搜索Sentinel-2数据...")
    with tqdm(total=100, desc="搜索影像", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start_date}/{end_date}",
            limit=max_items
        )
        pbar.update(30)
        
        # 获取搜索结果
        items = list(search.items())
        pbar.update(70)
    
    print(f"✅ 找到 {len(items)} 个Sentinel-2数据集")
    
    if len(items) == 0:
        raise ValueError("未找到符合条件的Sentinel-2数据，请调整搜索参数")
    
    # 选择第一个数据集进行处理
    selected_item = items[0]
    print(f"📋 选择数据集: {selected_item.id}")
    print(f"📅 数据日期: {selected_item.datetime}")
    cloud_cover = selected_item.properties.get('eo:cloud_cover', 'N/A')
    print(f"☁️ 云覆盖: {cloud_cover}%")
    
    # 使用ODC-STAC加载数据
    print("📥 正在下载Sentinel-2数据...")
    
    # 指定要下载的波段
    bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    print(f"📡 下载波段: {bands}")
    
    # 模拟下载进度
    with tqdm(total=len(bands), desc="下载波段", unit="band") as pbar:
        # 加载数据
        dataset = stac_load(
            [selected_item],
            bands=bands,
            resolution=10,  # 10米分辨率
            chunks={"x": edge_size, "y": edge_size},
            patch_url=pc.sign,  # 签名URL以获取访问权限
            bbox=bbox,
            dtype="uint16",
            nodata=0
        )
        
        # 模拟每个波段的下载进度
        for i in range(len(bands)):
            time.sleep(0.2)  # 模拟下载时间
            pbar.set_postfix_str(f"波段 {bands[i]}")
            pbar.update(1)
    
    print(f"✅ 数据下载完成，形状: {dataset.dims}")
    
    # 计算数据大小
    data_size_mb = dataset.nbytes / (1024 * 1024) if hasattr(dataset, 'nbytes') else 0
    print(f"📊 数据大小: {data_size_mb:.2f} MB")
    
    return dataset, selected_item

def download_by_sentinel_id(sentinel_id, edge_size=128):
    """
    根据Sentinel-2影像ID下载数据
    目的：支持用户直接指定特定的Sentinel-2影像进行处理
    
    参数:
    sentinel_id: Sentinel-2影像ID
    edge_size: 图像边长（像素）
    
    返回:
    tuple: (dataset, item_info) 或 (None, None) 如果失败
    """
    print(f"🔍 正在根据Sentinel-2 ID下载数据...")
    print(f"🆔 目标影像ID: {sentinel_id}")
    
    try:
        # 连接到Planetary Computer STAC API
        print("🌐 连接Planetary Computer...")
        with tqdm(total=100, desc="连接API", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            catalog = Client.open(
                "https://planetarycomputer.microsoft.com/api/stac/v1",
                modifier=pc.sign_inplace
            )
            pbar.update(100)
        
        # 通过ID搜索，需要指定collection
        print("🔍 搜索影像信息...")
        item = None
        
        with tqdm(total=100, desc="搜索影像", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
            try:
                # 先尝试直接获取item
                pbar.set_postfix_str("直接搜索")
                item = catalog.get_item(sentinel_id)
                pbar.update(100)
                print(f"✅ 找到影像: {item.id}")
                print(f"📅 日期: {item.datetime}")
                print(f"☁️ 云覆盖: {item.properties.get('eo:cloud_cover', 'N/A')}%")
                
            except Exception as e1:
                pbar.update(50)
                print(f"⚠️ 直接搜索失败: {e1}")
                print("🔄 尝试通过collection搜索...")
                
                # 如果直接搜索失败，尝试通过collection搜索
                try:
                    pbar.set_postfix_str("collection搜索")
                    search = catalog.search(
                        collections=["sentinel-2-l2a"],
                        ids=[sentinel_id]
                    )
                    
                    items = list(search.items())
                    pbar.update(50)
                    
                    if len(items) == 0:
                        print(f"❌ 在Sentinel-2 L2A集合中未找到ID为 {sentinel_id} 的影像")
                        return None, None
                    
                    item = items[0]
                    print(f"✅ 在Sentinel-2 L2A集合中找到影像: {item.id}")
                    print(f"📅 日期: {item.datetime}")
                    print(f"☁️ 云覆盖: {item.properties.get('eo:cloud_cover', 'N/A')}%")
                    
                except Exception as e2:
                    print(f"❌ 通过collection搜索也失败: {e2}")
                    return None, None
        
        # 获取影像的地理边界
        bbox = item.bbox
        print(f"📍 地理范围: {bbox}")
        
        # 指定要下载的Sentinel-2波段
        bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
        print(f"📡 准备下载波段: {bands}")
        
        # 使用ODC-STAC加载数据
        print("📥 正在下载Sentinel-2数据...")
        
        with tqdm(total=len(bands), desc="下载波段", unit="band") as pbar:
            dataset = stac_load(
                [item],
                bands=bands,
                resolution=10,  # 10米分辨率
                chunks={"x": edge_size, "y": edge_size},
                patch_url=pc.sign,
                bbox=bbox,
                dtype="uint16",
                nodata=0
            )
            
            # 模拟每个波段的下载进度
            for i, band in enumerate(bands):
                time.sleep(0.2)  # 模拟下载时间
                pbar.set_postfix_str(f"波段 {band}")
                pbar.update(1)
        
        print(f"✅ 数据下载完成，形状: {dataset.dims}")
        
        # 计算数据大小
        data_size_mb = dataset.nbytes / (1024 * 1024) if hasattr(dataset, 'nbytes') else 0
        print(f"📊 数据大小: {data_size_mb:.2f} MB")
        
        return dataset, item
            
    except Exception as e:
        print(f"❌ 连接Planetary Computer失败: {e}")
        return None, None