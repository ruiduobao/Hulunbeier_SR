#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用矢量文件的外接矩形范围批量裁剪tif文件
作者: 锐多宝 (ruiduobao)
功能: 读取矢量文件的外接矩形，批量裁剪指定路径下的所有tif文件
输出格式: LZW压缩、tile512、bigtif
"""

import os
import glob
import logging
from datetime import datetime
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.windows import from_bounds
from rasterio.profiles import default_gtiff_profile
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

# 设置日志
def setup_logging(output_dir):
    """
    设置日志记录
    """
    log_filename = f"clip_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(output_dir, log_filename)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def get_vector_bounds(vector_path):
    """
    获取矢量文件的外接矩形范围
    
    Args:
        vector_path (str): 矢量文件路径
    
    Returns:
        tuple: (minx, miny, maxx, maxy) 外接矩形坐标
    """
    try:
        # 读取矢量文件
        gdf = gpd.read_file(vector_path)
        
        # 获取总的外接矩形
        bounds = gdf.total_bounds
        
        # 返回边界坐标 (minx, miny, maxx, maxy)
        return bounds
    
    except Exception as e:
        logging.error(f"读取矢量文件失败: {e}")
        return None

def clip_single_tif(args):
    """
    裁剪单个tif文件的函数（用于多进程处理）
    支持大文件分块读取，避免内存溢出
    
    Args:
        args (tuple): 包含(tif_path, bounds, output_dir)的元组
    
    Returns:
        tuple: (success, tif_path, message)
    """
    tif_path, bounds, output_dir = args
    
    try:
        # 获取文件名（不含扩展名）
        filename = os.path.splitext(os.path.basename(tif_path))[0]
        output_path = os.path.join(output_dir, f"{filename}_clipped.tif")
        
        # 打开原始tif文件
        with rasterio.open(tif_path) as src:
            # 检查坐标系是否匹配（这里假设坐标系一致，实际使用中可能需要投影转换）
            
            # 计算裁剪窗口
            window = from_bounds(*bounds, src.transform)
            
            # 计算新的变换矩阵
            clipped_transform = src.window_transform(window)
            
            # 获取裁剪后的尺寸
            clipped_height = int(window.height)
            clipped_width = int(window.width)
            
            # 设置输出配置
            profile = src.profile.copy()
            profile.update({
                'height': clipped_height,
                'width': clipped_width,
                'transform': clipped_transform,
                'compress': 'lzw',  # LZW压缩
                'tiled': True,      # 启用瓦片
                'blockxsize': 512,  # 瓦片大小512x512
                'blockysize': 512,
                'bigtiff': 'yes'    # 启用BigTIFF
            })
            
            # 创建输出文件
            with rasterio.open(output_path, 'w', **profile) as dst:
                # 定义分块大小（可根据内存情况调整）
                chunk_size = 2048  # 每次读取2048x2048像素块
                
                # 按分块读取和写入数据
                for band_idx in range(1, src.count + 1):
                    # 分块处理每个波段
                    for row_start in range(0, clipped_height, chunk_size):
                        for col_start in range(0, clipped_width, chunk_size):
                            # 计算当前块的实际大小
                            row_end = min(row_start + chunk_size, clipped_height)
                            col_end = min(col_start + chunk_size, clipped_width)
                            
                            # 计算在原始窗口中的位置
                            chunk_window = rasterio.windows.Window(
                                col_off=window.col_off + col_start,
                                row_off=window.row_off + row_start,
                                width=col_end - col_start,
                                height=row_end - row_start
                            )
                            
                            # 读取当前块的数据
                            chunk_data = src.read(band_idx, window=chunk_window)
                            
                            # 写入当前块到输出文件
                            dst.write(
                                chunk_data,
                                band_idx,
                                window=rasterio.windows.Window(
                                    col_off=col_start,
                                    row_off=row_start,
                                    width=col_end - col_start,
                                    height=row_end - row_start
                                )
                            )
        
        return True, tif_path, f"成功裁剪: {filename} (分块处理)"
    
    except Exception as e:
        return False, tif_path, f"裁剪失败: {str(e)}"

def batch_clip_tifs(input_dir, vector_path, output_dir, max_workers=None):
    """
    批量裁剪tif文件
    
    Args:
        input_dir (str): 输入tif文件目录
        vector_path (str): 矢量文件路径
        output_dir (str): 输出目录
        max_workers (int): 最大进程数，默认为CPU核心数
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logging(output_dir)
    
    logger.info("开始批量裁剪处理...")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"矢量文件: {vector_path}")
    logger.info(f"输出目录: {output_dir}")
    
    # 获取矢量文件的外接矩形
    logger.info("读取矢量文件边界...")
    bounds = get_vector_bounds(vector_path)
    if bounds is None:
        logger.error("无法获取矢量文件边界，程序退出")
        return
    
    logger.info(f"矢量边界: minx={bounds[0]:.6f}, miny={bounds[1]:.6f}, maxx={bounds[2]:.6f}, maxy={bounds[3]:.6f}")
    
    # 查找所有tif文件
    tif_pattern = os.path.join(input_dir, "*.tif")
    tif_files = glob.glob(tif_pattern)
    
    if not tif_files:
        logger.warning(f"在目录 {input_dir} 中未找到tif文件")
        return
    
    logger.info(f"找到 {len(tif_files)} 个tif文件")
    
    # 设置进程数
    if max_workers is None:
        max_workers = min(multiprocessing.cpu_count(), len(tif_files))
    
    logger.info(f"使用 {max_workers} 个进程进行并行处理")
    
    # 准备参数列表
    args_list = [(tif_path, bounds, output_dir) for tif_path in tif_files]
    
    # 多进程处理
    success_count = 0
    failed_count = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_file = {executor.submit(clip_single_tif, args): args[0] for args in args_list}
        
        # 处理完成的任务
        for future in as_completed(future_to_file):
            success, tif_path, message = future.result()
            
            if success:
                success_count += 1
                logger.info(message)
            else:
                failed_count += 1
                logger.error(f"{os.path.basename(tif_path)}: {message}")
    
    # 输出处理结果统计
    logger.info("="*50)
    logger.info("处理完成！")
    logger.info(f"成功处理: {success_count} 个文件")
    logger.info(f"处理失败: {failed_count} 个文件")
    logger.info(f"总计文件: {len(tif_files)} 个")
    logger.info(f"输出目录: {output_dir}")
    logger.info("="*50)

def main():
    """
    主函数
    """
    # 配置参数
    vector_path = r"K:\地理所\工作\呼伦贝尔论文_20250818\数据\矢量数据\巴彦库仁镇.shp"  # 矢量文件路径
    input_dir = r"K:\地理所\工作\呼伦贝尔论文_20250818\数据\stf_output"  # 输入tif文件目录
    output_dir = r"F:\data_agent\巴彦库仁镇_STF_clip"  # 输出目录
    
    # 检查输入路径是否存在
    if not os.path.exists(vector_path):
        print(f"错误: 矢量文件不存在: {vector_path}")
        return
    
    if not os.path.exists(input_dir):
        print(f"错误: 输入目录不存在: {input_dir}")
        return
    
    # 开始批量处理
    batch_clip_tifs(input_dir, vector_path, output_dir)

if __name__ == "__main__":
    main()