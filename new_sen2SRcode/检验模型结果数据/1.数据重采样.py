import os
import multiprocessing
import logging
from datetime import datetime
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.enums import Resampling

TIFF_FOLDER = r"F:\data_agent\巴彦库仁镇_STF_clip"
OUTPUT_FOLDER = r"F:\data_agent\巴彦库仁镇_STF_clip_resample"

# 设置日志配置
log_filename = os.path.join(OUTPUT_FOLDER, f"resample_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def resample_file(input_path):
    """重采样单个TIFF文件，将分辨率降低4倍"""
    filename = os.path.basename(input_path)
    output_filename = filename.replace('.tif', '_resample4.tif')
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    
    try:
        with rasterio.open(input_path) as src:
            # 计算新的变换矩阵，分辨率降低4倍
            scale_factor = 4
            new_res_x = src.res[0] * scale_factor
            new_res_y = src.res[1] * scale_factor
            transform, width, height = calculate_default_transform(
                src.crs, src.crs, src.width, src.height, *src.bounds,
                resolution=(new_res_x, new_res_y)
            )
            
            # 更新输出文件配置
            profile = src.profile.copy()
            profile.update({
                'crs': src.crs,
                'transform': transform,
                'width': width,
                'height': height,
                'compress': 'lzw',  # LZW压缩
                'tiled': True,      # 启用分块输出
                'blockxsize': 256,  # 分块大小
                'blockysize': 256
            })
            
            # 创建输出文件并重投影
            with rasterio.open(output_path, 'w', **profile) as dst:
                for band in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, band),
                        destination=rasterio.band(dst, band),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=src.crs,
                        resampling=Resampling.average  # 使用平均值重采样，适合降采样
                    )
        
        logger.info(f"成功处理: {filename} -> {output_filename}")
        return True
        
    except Exception as e:
        logger.error(f"处理文件失败 {filename}: {str(e)}")
        return False

if __name__ == "__main__":
    # 创建输出文件夹
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # 获取所有TIFF文件
    tiff_files = [os.path.join(TIFF_FOLDER, f) for f in os.listdir(TIFF_FOLDER) if f.lower().endswith('.tif')]
    total_files = len(tiff_files)
    
    logger.info(f"开始批量重采样处理，共{total_files}个文件")
    logger.info(f"输入目录: {TIFF_FOLDER}")
    logger.info(f"输出目录: {OUTPUT_FOLDER}")
    logger.info(f"日志文件: {log_filename}")
    
    # 使用多进程池处理
    num_processes = multiprocessing.cpu_count()  # 使用所有可用CPU核心
    logger.info(f"使用{num_processes}个进程并行处理")
    
    start_time = datetime.now()
    
    with multiprocessing.Pool(processes=num_processes) as pool:
        results = pool.map(resample_file, tiff_files)
    
    # 统计处理结果
    success_count = sum(results)
    failed_count = total_files - success_count
    end_time = datetime.now()
    duration = end_time - start_time
    
    logger.info(f"\n=== 处理完成 ===")
    logger.info(f"总文件数: {total_files}")
    logger.info(f"成功处理: {success_count}")
    logger.info(f"处理失败: {failed_count}")
    logger.info(f"处理耗时: {duration}")
    logger.info(f"输出目录: {OUTPUT_FOLDER}")
    
    if failed_count == 0:
        logger.info("所有文件处理成功！")
    else:
        logger.warning(f"有{failed_count}个文件处理失败，请检查日志文件获取详细信息")