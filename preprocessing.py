import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, TimeoutError
import rasterio

def process_band_parallel(args):
    """
    并行处理单个波段的数据
    目的：将波段数据加载和处理任务分配到不同线程
    
    参数:
    args: tuple包含(band_name, dataset_single, target_size)
    
    返回:
    tuple: (band_name, processed_data)
    """
    import time
    import gc
    
    band_name, dataset_single, target_height, target_width = args
    start_time = time.time()
    
    try:
        # 显示开始处理信息
        print(f"🔄 开始处理波段 {band_name}...")
        
        # 加载波段数据
        print(f"📥 {band_name}: 加载数据...")
        band_data = dataset_single[band_name].compute().values
        load_time = time.time() - start_time
        print(f"✅ {band_name}: 数据加载完成 ({load_time:.1f}秒)")
        
        # 检查数据形状
        original_shape = band_data.shape
        print(f"📏 {band_name}: 原始尺寸 {original_shape}")
        
        # 如果需要裁剪到目标尺寸
        if band_data.shape[0] != target_height or band_data.shape[1] != target_width:
            print(f"✂️ {band_name}: 开始裁剪到 {target_height}x{target_width}...")
            crop_start = time.time()
            
            # 中心裁剪
            start_y = max(0, (band_data.shape[0] - target_height) // 2)
            start_x = max(0, (band_data.shape[1] - target_width) // 2)
            end_y = min(band_data.shape[0], start_y + target_height)
            end_x = min(band_data.shape[1], start_x + target_width)
            
            band_data = band_data[start_y:end_y, start_x:end_x]
            crop_time = time.time() - crop_start
            print(f"✅ {band_name}: 裁剪完成 ({crop_time:.1f}秒)")
            
            # 如果仍然不够大，进行填充
            if band_data.shape[0] < target_height or band_data.shape[1] < target_width:
                print(f"🔧 {band_name}: 需要填充...")
                pad_start = time.time()
                
                padded_data = np.zeros((target_height, target_width), dtype=band_data.dtype)
                pad_y = (target_height - band_data.shape[0]) // 2
                pad_x = (target_width - band_data.shape[1]) // 2
                
                padded_data[pad_y:pad_y + band_data.shape[0], 
                           pad_x:pad_x + band_data.shape[1]] = band_data
                
                band_data = padded_data
                pad_time = time.time() - pad_start
                print(f"✅ {band_name}: 填充完成 ({pad_time:.1f}秒)")
        
        # 强制垃圾回收
        gc.collect()
        
        total_time = time.time() - start_time
        print(f"🎉 {band_name}: 处理完成！总耗时 {total_time:.1f}秒")
        
        return band_name, band_data
        
    except Exception as e:
        error_time = time.time() - start_time
        print(f"❌ 处理波段 {band_name} 时出错 ({error_time:.1f}秒): {e}")
        return band_name, None

def preprocess_data_optimized(dataset, target_size, system_config):
    """
    优化的数据预处理函数
    目的：使用并行处理或优化的单线程处理来加速数据预处理
    
    参数:
    dataset: xarray数据集
    target_size: 目标尺寸
    system_config: 系统配置字典
    
    返回:
    numpy.ndarray: 预处理后的数据数组 [波段, 高度, 宽度]
    """
    print("\n⚡ 开始优化预处理...")
    
    # 选择第一个时间片
    if 'time' in dataset.dims and len(dataset.time) > 0:
        dataset_single = dataset.isel(time=0)
    else:
        dataset_single = dataset
    
    # 获取波段列表
    bands_list = list(dataset_single.data_vars)
    print(f"📡 可用波段: {bands_list}")
    print(f"🔧 处理模式: {system_config['description']}")
    
    target_height = target_width = target_size
    
    if system_config['use_parallel']:
        # 并行处理模式
        if system_config.get('use_processes', False):
            print(f"🚀 使用 {system_config['max_workers']} 个进程并行处理...")
            executor_class = ProcessPoolExecutor
        else:
            print(f"🚀 使用 {system_config['max_workers']} 个线程并行处理...")
            executor_class = ThreadPoolExecutor
        
        # 准备参数
        args_list = [(band, dataset_single, target_height, target_width) for band in bands_list]
        
        # 使用进程池或线程池并行处理
        data_arrays = [None] * len(bands_list)
        band_to_index = {band: i for i, band in enumerate(bands_list)}
        
        # 添加超时处理
        max_timeout = 1200  # 20分钟超时
        
        with executor_class(max_workers=system_config['max_workers']) as executor:
            # 提交所有任务
            future_to_band = {
                executor.submit(process_band_parallel, args): args[0] 
                for args in args_list
            }
            
            # 使用进度条显示处理进度
            process_type = "进程" if system_config.get('use_processes', False) else "线程"
            with tqdm(total=len(bands_list), desc=f"并行处理波段({process_type})", unit="band") as pbar:
                completed_count = 0
                for future in as_completed(future_to_band, timeout=max_timeout):
                    band_name = future_to_band[future]
                    try:
                        # 设置单个任务超时
                        band_name_result, band_data = future.result(timeout=180)  # 3分钟单任务超时
                        if band_data is not None:
                            data_arrays[band_to_index[band_name_result]] = band_data
                            completed_count += 1
                            pbar.set_postfix_str(f"完成 {band_name_result} ({completed_count}/{len(bands_list)})")
                            print(f"✅ 波段 {band_name_result} 处理成功")
                        else:
                            print(f"❌ 波段 {band_name_result} 处理失败")
                        pbar.update(1)
                        
                        # 每完成一个波段，进行内存清理
                        if completed_count % 3 == 0:  # 每3个波段清理一次
                            import gc
                            gc.collect()
                            print(f"🧹 内存清理完成 ({completed_count}/{len(bands_list)})")
                            
                    except TimeoutError:
                        print(f"⏰ 波段 {band_name} 处理超时（>20分钟），跳过此波段")
                        pbar.update(1)
                    except Exception as e:
                        print(f"❌ 处理波段 {band_name} 时发生异常: {e}")
                        pbar.update(1)
        
        # 过滤掉失败的数据
        data_arrays = [data for data in data_arrays if data is not None]
        
    else:
        # 单线程处理模式（兼容性更好）
        print("🔄 使用单线程模式处理...")
        data_arrays = []
        
        with tqdm(total=len(bands_list), desc="处理波段", unit="band") as pbar:
            for band in bands_list:
                try:
                    # 分块加载以减少内存压力
                    band_data = dataset_single[band].compute().values
                    
                    # 裁剪到目标尺寸
                    if band_data.shape[0] != target_height or band_data.shape[1] != target_width:
                        band_data = crop_to_target_size_single(band_data, target_height, target_width)
                    
                    data_arrays.append(band_data)
                    pbar.set_postfix_str(f"完成 {band}")
                    pbar.update(1)
                    
                except Exception as e:
                    print(f"❌ 处理波段 {band} 时出错: {e}")
                    pbar.update(1)
    
    if not data_arrays:
        raise ValueError("❌ 所有波段处理都失败了！")
    
    # 合并为单个数组
    print("🔗 合并数据数组...")
    with tqdm(total=100, desc="数组合并", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}") as pbar:
        original_data = np.stack(data_arrays, axis=0)
        pbar.update(100)
    
    print(f"✅ 预处理完成！数据形状: {original_data.shape}")
    
    # 释放内存
    del data_arrays
    del dataset_single
    
    return original_data

def crop_to_target_size_single(data, target_height, target_width):
    """
    单波段数据裁剪函数
    目的：将单个波段数据裁剪到目标尺寸
    """
    height, width = data.shape
    
    # 计算裁剪的起始位置（中心裁剪）
    start_y = max(0, (height - target_height) // 2)
    start_x = max(0, (width - target_width) // 2)
    
    # 计算实际的结束位置
    end_y = min(height, start_y + target_height)
    end_x = min(width, start_x + target_width)
    
    # 裁剪数据
    cropped_data = data[start_y:end_y, start_x:end_x]
    
    # 如果裁剪后的尺寸仍然不够，进行填充
    if cropped_data.shape[0] < target_height or cropped_data.shape[1] < target_width:
        padded_data = np.zeros((target_height, target_width), dtype=data.dtype)
        pad_y = (target_height - cropped_data.shape[0]) // 2
        pad_x = (target_width - cropped_data.shape[1]) // 2
        
        padded_data[pad_y:pad_y + cropped_data.shape[0], 
                   pad_x:pad_x + cropped_data.shape[1]] = cropped_data
        
        cropped_data = padded_data
    
    return cropped_data

def crop_to_target_size(data, geoinfo, target_height, target_width):
    """
    裁剪数据到目标尺寸，并更新地理参考信息
    目的：确保数据尺寸与模型要求一致，并保持地理信息正确
    
    参数:
    data: numpy数组，形状为 [波段数, 高度, 宽度]
    geoinfo: 包含原始地理信息的字典
    target_height: 目标高度
    target_width: 目标宽度
    
    返回:
    tuple: (cropped_data, new_geoinfo)
    """
    bands, height, width = data.shape
    
    # 计算裁剪的起始位置（中心裁剪）
    start_y = max(0, (height - target_height) // 2)
    start_x = max(0, (width - target_width) // 2)
    
    # 计算实际的结束位置
    end_y = min(height, start_y + target_height)
    end_x = min(width, start_x + target_width)
    
    # 裁剪数据
    cropped_data = data[:, start_y:end_y, start_x:end_x]
    
    # 获取原始的transform
    original_transform = geoinfo['transform']
    
    # 计算裁剪后左上角的新地理坐标
    new_west, new_north = original_transform * (start_x, start_y)
    
    # 创建新的transform
    new_transform = rasterio.Affine(
        original_transform.a, original_transform.b, new_west,
        original_transform.d, original_transform.e, new_north
    )
    
    # 更新geoinfo
    new_geoinfo = geoinfo.copy()
    new_geoinfo['transform'] = new_transform
    new_geoinfo['width'] = cropped_data.shape[2]
    new_geoinfo['height'] = cropped_data.shape[1]
    
    # 如果裁剪后的尺寸仍然不够，进行填充
    if cropped_data.shape[1] < target_height or cropped_data.shape[2] < target_width:
        padded_data = np.zeros((bands, target_height, target_width), dtype=data.dtype)
        pad_y = (target_height - cropped_data.shape[1]) // 2
        pad_x = (target_width - cropped_data.shape[2]) // 2
        
        padded_data[:, 
                   pad_y:pad_y + cropped_data.shape[1], 
                   pad_x:pad_x + cropped_data.shape[2]] = cropped_data
        
        cropped_data = padded_data
        
        # 填充后，地理坐标也需要相应调整
        # 计算填充对左上角坐标的影响
        pad_west, pad_north = new_transform * (-pad_x, -pad_y)
        padded_transform = rasterio.Affine(
            new_transform.a, new_transform.b, pad_west,
            new_transform.d, new_transform.e, pad_north
        )
        new_geoinfo['transform'] = padded_transform
        new_geoinfo['width'] = cropped_data.shape[2]
        new_geoinfo['height'] = cropped_data.shape[1]

    print(f"数据尺寸调整: {data.shape} -> {cropped_data.shape}")
    print(f"地理信息已同步更新")
    return cropped_data, new_geoinfo 