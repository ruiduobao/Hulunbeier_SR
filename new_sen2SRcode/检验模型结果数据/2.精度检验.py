#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超分辨率重建精度检验脚本

功能说明：
本脚本用于评估Sen2SR模型的超分辨率重建效果，通过对比原始10米Sentinel-2影像与重建影像，
计算结构相似性（SSIM）和光谱角匹配（SAM）两个核心指标。

评估流程：
1. 原始10米影像 → 降采样至40米 → Sen2SR重建至10米
2. 对比原始10米影像与重建10米影像
3. 计算SSIM（空间结构保真度）和SAM（光谱保真度）指标
4. 只对比前4个波段（蓝、绿、红、近红外）

作者：锐多宝 (ruiduobao)
日期：2025-08-25
"""

import os
import numpy as np
import rasterio
import logging
from datetime import datetime
import multiprocessing
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from scipy.spatial.distance import cosine
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
# 数据路径配置
ORIGINAL_PATH = r"F:\data_agent\巴彦库仁镇_STF_clip"          # 原始10米影像路径
RESAMPLE_PATH = r"F:\data_agent\巴彦库仁镇_STF_clip_resample"  # 重采样40米影像路径
SR_PATH = r"F:\data_agent\巴彦库仁镇_STF_clip_resample_SR"     # 超分重建10米影像路径
OUTPUT_PATH = r"K:\地理所\工作\呼伦贝尔论文_20250818\数据\cal_SR_error"  # 精度结果输出路径

# 分析参数
TARGET_BANDS = [1, 2, 3, 4]  # 目标波段：蓝、绿、红、近红外
WINDOW_SIZE = 7              # SSIM计算窗口大小（必须为奇数）

# 创建输出目录和日志配置
os.makedirs(OUTPUT_PATH, exist_ok=True)
log_filename = os.path.join(OUTPUT_PATH, f"accuracy_assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== 核心计算函数 ====================

def calculate_ssim(img1, img2, window_size=7):
    """
    计算结构相似性指标（SSIM）
    
    SSIM公式：
    SSIM(x,y) = (2μxμy + C1)(2σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
    
    参数:
        img1, img2: 输入图像数组
        window_size: 计算窗口大小（必须为奇数）
    
    返回:
        ssim_value: SSIM值 (0-1，越接近1越相似)
    """
    try:
        # 确保数据类型一致
        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)
        
        # 创建有效像素掩膜（排除NaN和无效值）
        valid_mask = ~(np.isnan(img1) | np.isnan(img2) | 
                      np.isinf(img1) | np.isinf(img2))
        
        if np.sum(valid_mask) < 100:  # 有效像素太少
            logger.warning("有效像素数量不足，无法计算SSIM")
            return np.nan
        
        # 只使用有效像素计算数据范围
        valid_img1 = img1[valid_mask]
        valid_img2 = img2[valid_mask]
        
        data_range = max(valid_img1.max() - valid_img1.min(), 
                        valid_img2.max() - valid_img2.min())
        
        if data_range == 0:
            logger.warning("有效像素数据范围为0，无法计算SSIM")
            return np.nan
        
        # 对于SSIM计算，将NaN替换为有效像素的均值
        img1_filled = img1.copy()
        img2_filled = img2.copy()
        
        img1_filled[~valid_mask] = np.mean(valid_img1)
        img2_filled[~valid_mask] = np.mean(valid_img2)
        
        # 计算SSIM
        ssim_value = ssim(img1_filled, img2_filled, 
                         win_size=window_size,
                         data_range=data_range)
        
        return ssim_value
    except Exception as e:
        logger.error(f"SSIM计算错误: {str(e)}")
        return np.nan

def calculate_sam(spectrum1, spectrum2):
    """
    计算光谱角匹配（SAM）
    
    SAM公式：
    θ = arccos(Σ(xi*yi) / (√Σ(xi²) * √Σ(yi²)))
    
    参数:
        spectrum1, spectrum2: 光谱向量
    
    返回:
        sam_angle: 光谱角度值（弧度），越小越相似
    """
    try:
        # 展平为一维向量
        spec1 = spectrum1.flatten()
        spec2 = spectrum2.flatten()
        
        # 移除无效值
        valid_mask = ~(np.isnan(spec1) | np.isnan(spec2) | 
                      np.isinf(spec1) | np.isinf(spec2))
        
        if np.sum(valid_mask) == 0:
            return np.nan
            
        spec1_valid = spec1[valid_mask]
        spec2_valid = spec2[valid_mask]
        
        # 计算向量的模长
        norm1 = np.linalg.norm(spec1_valid)
        norm2 = np.linalg.norm(spec2_valid)
        
        if norm1 == 0 or norm2 == 0:
            return np.nan
            
        # 计算余弦相似度
        cos_angle = np.dot(spec1_valid, spec2_valid) / (norm1 * norm2)
        
        # 限制余弦值范围，避免数值误差
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        # 计算光谱角（弧度）
        sam_angle = np.arccos(cos_angle)
        
        return sam_angle
        
    except Exception as e:
        logger.error(f"SAM计算错误: {str(e)}")
        return np.nan

def process_single_image(args):
    """
    处理单个影像对的精度评估
    
    参数:
        args: (original_file, sr_file) 原始影像和超分影像文件路径元组
    
    返回:
        result_dict: 包含文件名和各项指标的字典
    """
    original_file, sr_file = args
    filename = os.path.basename(original_file)
    
    result = {
        'filename': filename,
        'ssim_band1': np.nan, 'ssim_band2': np.nan, 'ssim_band3': np.nan, 'ssim_band4': np.nan,
        'ssim_mean': np.nan,
        'sam_pixel_mean': np.nan, 'sam_pixel_std': np.nan,
        'sam_image_level': np.nan,
        'status': 'failed'
    }
    
    try:
        # 检查文件是否存在
        if not os.path.exists(original_file) or not os.path.exists(sr_file):
            logger.warning(f"文件不存在: {filename}")
            return result
            
        # 读取原始影像和超分影像
        with rasterio.open(original_file) as src_orig:
            with rasterio.open(sr_file) as src_sr:
                
                # 检查影像尺寸是否匹配（允许轻微差异）
                width_diff = abs(src_orig.width - src_sr.width)
                height_diff = abs(src_orig.height - src_sr.height)
                
                if width_diff > 5 or height_diff > 5:
                    logger.warning(f"影像尺寸差异过大: {filename} - 原始({src_orig.width}x{src_orig.height}) vs 超分({src_sr.width}x{src_sr.height})")
                    return result
                
                # 如果尺寸有轻微差异，裁剪到较小的尺寸
                min_width = min(src_orig.width, src_sr.width)
                min_height = min(src_orig.height, src_sr.height)
                
                if width_diff > 0 or height_diff > 0:
                    logger.info(f"检测到轻微尺寸差异: {filename} - 将裁剪到 {min_width}x{min_height}")
                
                # 检查波段数量
                if src_orig.count < 4 or src_sr.count < 4:
                    logger.warning(f"波段数量不足: {filename}")
                    return result
                
                # 读取前4个波段数据
                orig_bands = []
                sr_bands = []
                
                for band_idx in TARGET_BANDS:
                    # 读取完整波段数据
                    orig_band = src_orig.read(band_idx).astype(np.float64)
                    sr_band = src_sr.read(band_idx).astype(np.float64)
                    
                    # 如果尺寸不同，裁剪到相同尺寸
                    if orig_band.shape != sr_band.shape:
                        orig_band = orig_band[:min_height, :min_width]
                        sr_band = sr_band[:min_height, :min_width]
                    
                    # 处理无效值
                    orig_band[orig_band <= 0] = np.nan
                    sr_band[sr_band <= 0] = np.nan
                    
                    orig_bands.append(orig_band)
                    sr_bands.append(sr_band)
                
                # 计算各波段SSIM
                ssim_values = []
                for i, (orig_band, sr_band) in enumerate(zip(orig_bands, sr_bands)):
                    # 直接计算SSIM，有效像素检查已在calculate_ssim函数内部处理
                    ssim_val = calculate_ssim(orig_band, sr_band, WINDOW_SIZE)
                    
                    ssim_values.append(ssim_val)
                    result[f'ssim_band{i+1}'] = ssim_val
                
                # 计算平均SSIM
                valid_ssim = [s for s in ssim_values if not np.isnan(s)]
                if valid_ssim:
                    result['ssim_mean'] = np.mean(valid_ssim)
                
                # 计算SAM（像素级别）
                # 将4个波段组合成光谱向量
                orig_stack = np.stack(orig_bands, axis=0)  # (4, H, W)
                sr_stack = np.stack(sr_bands, axis=0)      # (4, H, W)
                
                # 创建有效像素掩膜（所有波段都有效）
                valid_mask = ~(np.isnan(orig_stack).any(axis=0) | 
                              np.isnan(sr_stack).any(axis=0))
                
                if np.sum(valid_mask) > 0:
                    # 提取有效像素的光谱向量
                    orig_spectra = orig_stack[:, valid_mask].T  # (N_pixels, 4)
                    sr_spectra = sr_stack[:, valid_mask].T      # (N_pixels, 4)
                    
                    # 计算每个像素的SAM
                    sam_values = []
                    for orig_spec, sr_spec in zip(orig_spectra, sr_spectra):
                        sam_val = calculate_sam(orig_spec, sr_spec)
                        if not np.isnan(sam_val):
                            sam_values.append(sam_val)
                    
                    if sam_values:
                        result['sam_pixel_mean'] = np.mean(sam_values)
                        result['sam_pixel_std'] = np.std(sam_values)
                    
                    # 计算影像级别SAM（整体光谱向量）
                    orig_mean_spectrum = np.nanmean(orig_spectra, axis=0)
                    sr_mean_spectrum = np.nanmean(sr_spectra, axis=0)
                    result['sam_image_level'] = calculate_sam(orig_mean_spectrum, sr_mean_spectrum)
                
                result['status'] = 'success'
                logger.info(f"成功处理: {filename}")
                
    except Exception as e:
        logger.error(f"处理文件失败 {filename}: {str(e)}")
        result['status'] = 'failed'
    
    return result

def find_matching_files():
    """
    查找匹配的原始影像和超分影像文件对（只处理8月20日数据）
    
    返回:
        file_pairs: [(original_file, sr_file), ...] 文件对列表
    """
    # 获取原始影像文件列表，只筛选8月20日的数据
    original_files = [f for f in os.listdir(ORIGINAL_PATH) 
                     if f.lower().endswith('.tif') and '2024_08_20' in f]
    
    file_pairs = []
    missing_sr_files = []
    
    for orig_file in original_files:
        # 构建对应的超分文件名（假设命名规则一致）
        sr_filename = orig_file.replace('_clipped.tif', '_clipped_resample4_SR.tif')
        
        orig_path = os.path.join(ORIGINAL_PATH, orig_file)
        sr_path = os.path.join(SR_PATH, sr_filename)
        
        if os.path.exists(sr_path):
            file_pairs.append((orig_path, sr_path))
        else:
            missing_sr_files.append(sr_filename)
    
    logger.info(f"找到8月20日匹配文件对: {len(file_pairs)}个")
    if missing_sr_files:
        logger.warning(f"缺失超分文件: {len(missing_sr_files)}个")
        for missing_file in missing_sr_files:
            logger.warning(f"  缺失: {missing_file}")
    
    return file_pairs

def main():
    """
    主函数：执行精度检验流程
    """
    logger.info("=== 开始超分辨率重建精度检验 ===")
    logger.info(f"原始影像路径: {ORIGINAL_PATH}")
    logger.info(f"超分影像路径: {SR_PATH}")
    logger.info(f"结果输出路径: {OUTPUT_PATH}")
    logger.info(f"日志文件: {log_filename}")
    logger.info(f"目标波段: {TARGET_BANDS} (蓝、绿、红、近红外)")
    
    # 查找匹配的文件对
    file_pairs = find_matching_files()
    
    if not file_pairs:
        logger.error("未找到匹配的文件对，程序退出")
        return
    
    logger.info(f"开始处理 {len(file_pairs)} 个文件对（单进程模式）")
    
    start_time = datetime.now()
    
    # 使用单进程处理，避免占用过多系统资源
    results = []
    for i, file_pair in enumerate(file_pairs, 1):
        logger.info(f"正在处理第 {i}/{len(file_pairs)} 个文件: {os.path.basename(file_pair[0])}")
        result = process_single_image(file_pair)
        results.append(result)
    
    # 统计处理结果
    success_count = sum(1 for r in results if r['status'] == 'success')
    failed_count = len(results) - success_count
    
    logger.info(f"处理完成: 成功 {success_count}个, 失败 {failed_count}个")
    
    # 保存结果到CSV文件
    if results:
        df = pd.DataFrame(results)
        
        # 保存详细结果
        detailed_csv = os.path.join(OUTPUT_PATH, f"accuracy_detailed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        df.to_csv(detailed_csv, index=False, encoding='utf-8-sig')
        logger.info(f"详细结果已保存: {detailed_csv}")
        
        # 计算并保存统计摘要
        successful_results = df[df['status'] == 'success']
        
        if len(successful_results) > 0:
            summary_stats = {
                '指标': ['SSIM_Band1', 'SSIM_Band2', 'SSIM_Band3', 'SSIM_Band4', 'SSIM_Mean', 
                       'SAM_Pixel_Mean', 'SAM_Image_Level'],
                '均值': [
                    successful_results['ssim_band1'].mean(),
                    successful_results['ssim_band2'].mean(),
                    successful_results['ssim_band3'].mean(),
                    successful_results['ssim_band4'].mean(),
                    successful_results['ssim_mean'].mean(),
                    successful_results['sam_pixel_mean'].mean(),
                    successful_results['sam_image_level'].mean()
                ],
                '标准差': [
                    successful_results['ssim_band1'].std(),
                    successful_results['ssim_band2'].std(),
                    successful_results['ssim_band3'].std(),
                    successful_results['ssim_band4'].std(),
                    successful_results['ssim_mean'].std(),
                    successful_results['sam_pixel_mean'].std(),
                    successful_results['sam_image_level'].std()
                ],
                '最小值': [
                    successful_results['ssim_band1'].min(),
                    successful_results['ssim_band2'].min(),
                    successful_results['ssim_band3'].min(),
                    successful_results['ssim_band4'].min(),
                    successful_results['ssim_mean'].min(),
                    successful_results['sam_pixel_mean'].min(),
                    successful_results['sam_image_level'].min()
                ],
                '最大值': [
                    successful_results['ssim_band1'].max(),
                    successful_results['ssim_band2'].max(),
                    successful_results['ssim_band3'].max(),
                    successful_results['ssim_band4'].max(),
                    successful_results['ssim_mean'].max(),
                    successful_results['sam_pixel_mean'].max(),
                    successful_results['sam_image_level'].max()
                ]
            }
            
            summary_df = pd.DataFrame(summary_stats)
            summary_csv = os.path.join(OUTPUT_PATH, f"accuracy_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            summary_df.to_csv(summary_csv, index=False, encoding='utf-8-sig')
            logger.info(f"统计摘要已保存: {summary_csv}")
            
            # 打印关键统计信息
            logger.info("\n=== 精度评估结果摘要 ===")
            logger.info(f"SSIM平均值: {successful_results['ssim_mean'].mean():.4f} ± {successful_results['ssim_mean'].std():.4f}")
            logger.info(f"SAM平均值: {successful_results['sam_pixel_mean'].mean():.4f} ± {successful_results['sam_pixel_mean'].std():.4f} (弧度)")
            logger.info(f"SAM平均值: {np.degrees(successful_results['sam_pixel_mean'].mean()):.2f}° ± {np.degrees(successful_results['sam_pixel_mean'].std()):.2f}° (角度)")
    
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info(f"\n总处理时间: {duration}")
    logger.info("=== 精度检验完成 ===")

if __name__ == "__main__":
    main()
