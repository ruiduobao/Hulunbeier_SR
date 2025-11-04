#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量计算TIF文件的NDVI和EVI植被指数
作者: 锐多宝 (ruiduobao)
功能: 读取多波段TIF文件，计算NDVI和EVI植被指数并输出
输入: 4波段TIF文件 (红光、绿光、蓝光、近红外)
输出: NDVI和EVI的TIF文件，LZW压缩，int16格式，无效值为0
"""

import os
import glob
import logging
import numpy as np
from datetime import datetime
import rasterio
from rasterio.profiles import default_gtiff_profile
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

# 设置日志
def setup_logging(output_dir):
    """
    设置日志记录
    """
    log_filename = f"evi_ndvi_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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

def calculate_ndvi(red, nir):
    """
    计算NDVI (归一化植被指数)
    NDVI = (NIR - Red) / (NIR + Red)
    
    Args:
        red (numpy.ndarray): 红光波段数据
        nir (numpy.ndarray): 近红外波段数据
    
    Returns:
        numpy.ndarray: NDVI值数组
    """
    # 创建有效值掩膜，排除NaN、inf和负值
    valid_mask = np.isfinite(red) & np.isfinite(nir) & (red >= 0) & (nir >= 0)
    
    # 计算分母
    denominator = nir + red
    
    # 创建结果数组，初始化为0
    ndvi = np.zeros_like(red, dtype=np.float32)
    
    # 只对有效且分母不为零的像素计算NDVI
    valid_calc_mask = valid_mask & (denominator > 0)
    ndvi[valid_calc_mask] = (nir[valid_calc_mask] - red[valid_calc_mask]) / denominator[valid_calc_mask]
    
    # 将NDVI值限制在-1到1之间
    ndvi = np.clip(ndvi, -1, 1)
    
    return ndvi

def calculate_evi(blue, red, nir, G=2.5, C1=6, C2=7.5, L=1):
    """
    计算EVI (增强植被指数)
    EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)
    
    Args:
        blue (numpy.ndarray): 蓝光波段数据
        red (numpy.ndarray): 红光波段数据
        nir (numpy.ndarray): 近红外波段数据
        G (float): 增益因子，默认2.5
        C1 (float): 红光大气阻抗校正系数，默认6
        C2 (float): 蓝光大气阻抗校正系数，默认7.5
        L (float): 土壤调节因子，默认1
    
    Returns:
        numpy.ndarray: EVI值数组
    """
    # 创建有效值掩膜，排除NaN、inf和负值
    valid_mask = (np.isfinite(blue) & np.isfinite(red) & np.isfinite(nir) & 
                  (blue >= 0) & (red >= 0) & (nir >= 0))
    
    # 计算分母
    denominator = nir + C1 * red - C2 * blue + L
    
    # 创建结果数组，初始化为0
    evi = np.zeros_like(red, dtype=np.float32)
    
    # 只对有效且分母不为零的像素计算EVI
    valid_calc_mask = valid_mask & (np.abs(denominator) > 1e-10)  # 使用小的阈值避免接近零的分母
    evi[valid_calc_mask] = G * (nir[valid_calc_mask] - red[valid_calc_mask]) / denominator[valid_calc_mask]
    
    # 将EVI值限制在合理范围内（扩展范围以适应健康植被）
    # EVI理论范围通常为-1到1，但健康植被可能超过1，设置为-1到3的范围
    evi = np.clip(evi, -3, 5)
    
    return evi

def process_single_tif(args):
    """
    处理单个TIF文件，计算NDVI和EVI
    
    Args:
        args (tuple): 包含(tif_path, output_dir)的元组
    
    Returns:
        tuple: (success, tif_path, message)
    """
    tif_path, output_dir = args
    
    try:
        # 获取文件名（不含扩展名）
        filename = os.path.splitext(os.path.basename(tif_path))[0]
        ndvi_output_path = os.path.join(output_dir, f"{filename}_NDVI.tif")
        evi_output_path = os.path.join(output_dir, f"{filename}_EVI.tif")
        
        # 打开原始TIF文件
        with rasterio.open(tif_path) as src:
            # 检查波段数量
            if src.count < 4:
                return False, tif_path, f"波段数量不足，需要4个波段，实际有{src.count}个波段"
            
            # 读取四个波段数据 (红光、绿光、蓝光、近红外)
            red = src.read(3).astype(np.float32)    # 波段1: 红光
            green = src.read(2).astype(np.float32)  # 波段2: 绿光
            blue = src.read(1).astype(np.float32)   # 波段3: 蓝光
            nir = src.read(4).astype(np.float32)    # 波段4: 近红外
            
            # 创建无效值掩膜（处理NoData值）
            nodata_mask = (blue == src.nodata) | (green == src.nodata) | \
                         (red == src.nodata) | (nir == src.nodata) | \
                         (blue <= 0) | (green <= 0) | (red <= 0) | (nir <= 0)
            
            # 计算NDVI
            ndvi = calculate_ndvi(red, nir)
            
            # 计算EVI
            evi = calculate_evi(blue, red, nir)
            
            # 应用无效值掩膜
            ndvi[nodata_mask] = 0
            evi[nodata_mask] = 0
            
            # 转换为int16格式 (乘以10000以保持精度)
            ndvi_int16 = (ndvi * 10000).astype(np.int16)
            evi_int16 = (evi * 10000).astype(np.int16)
            
            # 设置输出配置
            profile = src.profile.copy()
            profile.update({
                'count': 1,           # 单波段输出
                'dtype': 'int16',     # int16格式
                'nodata': 0,          # 无效值设为0
                'compress': 'lzw',    # LZW压缩
                'tiled': True,        # 启用瓦片
                'blockxsize': 512,    # 瓦片大小512x512
                'blockysize': 512,
                'bigtiff': 'yes'      # 启用BigTIFF
            })
            
            # 写入NDVI文件
            with rasterio.open(ndvi_output_path, 'w', **profile) as dst:
                dst.write(ndvi_int16, 1)
                # 设置波段描述
                dst.set_band_description(1, 'NDVI (x10000)')
            
            # 写入EVI文件
            with rasterio.open(evi_output_path, 'w', **profile) as dst:
                dst.write(evi_int16, 1)
                # 设置波段描述
                dst.set_band_description(1, 'EVI (x10000)')
        
        return True, tif_path, f"成功计算NDVI和EVI: {filename}"
    
    except Exception as e:
        return False, tif_path, f"处理失败: {str(e)}"

def batch_calculate_indices(input_dir, output_dir, max_workers=None):
    """
    批量计算植被指数
    
    Args:
        input_dir (str): 输入TIF文件目录
        output_dir (str): 输出目录
        max_workers (int): 最大进程数，默认为CPU核心数
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logging(output_dir)
    
    logger.info("开始批量计算植被指数...")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_dir}")
    
    # 查找所有TIF文件
    tif_pattern = os.path.join(input_dir, "*.tif")
    tif_files = glob.glob(tif_pattern)
    
    if not tif_files:
        logger.warning(f"在目录 {input_dir} 中未找到TIF文件")
        return
    
    logger.info(f"找到 {len(tif_files)} 个TIF文件")
    
    # 设置进程数
    if max_workers is None:
        max_workers = min(multiprocessing.cpu_count()-30, len(tif_files))
    
    logger.info(f"使用 {max_workers} 个进程进行并行处理")
    logger.info("植被指数计算参数:")
    logger.info("  NDVI = (NIR - Red) / (NIR + Red)")
    logger.info("  EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)")
    logger.info("  输出格式: int16 (值乘以10000), 无效值=0, LZW压缩")
    
    # 准备参数列表
    args_list = [(tif_path, output_dir) for tif_path in tif_files]
    
    # 多进程处理
    success_count = 0
    failed_count = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_file = {executor.submit(process_single_tif, args): args[0] for args in args_list}
        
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
    logger.info(f"每个输入文件生成2个输出文件: *_NDVI.tif 和 *_EVI.tif")
    logger.info("="*50)

def main():
    """
    主函数
    """
    # 配置参数
    input_dir = r"K:\地理所\工作\呼伦贝尔论文_20250818\数据\巴彦库仁镇_STF_SR" # 输入TIF文件目录
    output_dir = r"F:\data_agent\样例示意图\10M_裁剪\New folder"  # 输出目录
    
    # 检查输入路径是否存在
    if not os.path.exists(input_dir):
        print(f"错误: 输入目录不存在: {input_dir}")
        return
    
    # 开始批量处理
    batch_calculate_indices(input_dir, output_dir)

if __name__ == "__main__":
    main()