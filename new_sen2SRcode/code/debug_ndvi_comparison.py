#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NDVI计算对比测试脚本
目的：对比超分辨率前后NDVI计算的差异，诊断问题原因

主要功能：
1. 加载原始TIFF文件
2. 计算原始分辨率的NDVI
3. 应用超分辨率处理
4. 计算超分辨率后的NDVI
5. 对比分析差异
6. 输出详细的统计信息和可视化结果
"""

import os
import numpy as np
import rasterio
import torch
import mlstac
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from datetime import datetime

def load_single_tiff(file_path):
    """
    加载单个TIFF文件用于测试
    
    参数:
    file_path: TIFF文件路径
    
    返回:
    tuple: (data_array, geo_info, original_data)
    """
    print(f"📡 正在加载测试文件: {os.path.basename(file_path)}")
    
    with rasterio.open(file_path) as src:
        print(f"  - 尺寸: {src.width} x {src.height}")
        print(f"  - 波段数: {src.count}")
        print(f"  - 数据类型: {src.dtypes[0]}")
        
        # 读取前4个波段
        bands_to_read = min(4, src.count)
        original_data = src.read(list(range(1, bands_to_read + 1)))
        
        print(f"  - 原始波段顺序（假设）: [B, G, R, NIR]")
        print(f"  - 波段1统计: min={original_data[0].min()}, max={original_data[0].max()}, mean={original_data[0].mean():.2f}")
        print(f"  - 波段2统计: min={original_data[1].min()}, max={original_data[1].max()}, mean={original_data[1].mean():.2f}")
        print(f"  - 波段3统计: min={original_data[2].min()}, max={original_data[2].max()}, mean={original_data[2].mean():.2f}")
        print(f"  - 波段4统计: min={original_data[3].min()}, max={original_data[3].max()}, mean={original_data[3].mean():.2f}")
        
        # 重排序波段：[B(0), G(1), R(2), NIR(3)] -> [R(2), G(1), B(0), NIR(3)]
        reordered_data = original_data[[2, 1, 0, 3], :, :]
        print("  - 波段重排序: B,G,R,NIR -> R,G,B,NIR")
        
        geo_info = {
            'transform': src.transform,
            'crs': src.crs,
            'width': src.width,
            'height': src.height
        }
        
        return reordered_data, geo_info, original_data

def normalize_data(data):
    """
    数据归一化
    """
    print(f"  - 归一化前统计: min={data.min()}, max={data.max()}, mean={data.mean():.2f}")
    
    if data.dtype == np.uint16:
        max_val = data.max()
        if max_val > 10000:
            normalized = data.astype(np.float32) / 65535.0
            print(f"  - 使用65535归一化")
        elif max_val > 1000:
            normalized = data.astype(np.float32) / 10000.0
            print(f"  - 使用10000归一化")
        else:
            normalized = data.astype(np.float32) / max_val
            print(f"  - 使用最大值归一化")
    else:
        normalized = data.astype(np.float32)
        if normalized.max() > 1.0:
            normalized = normalized / normalized.max()
    
    print(f"  - 归一化后统计: min={normalized.min():.4f}, max={normalized.max():.4f}, mean={normalized.mean():.4f}")
    return normalized

def calculate_ndvi_original(original_data, band_order="BGRN"):
    """
    计算原始分辨率的NDVI
    
    参数:
    original_data: 原始数据 [C, H, W]
    band_order: 波段顺序，默认"BGRN"表示[Blue, Green, Red, NIR]
    
    返回:
    numpy.ndarray: NDVI结果
    """
    print(f"\n📊 计算原始分辨率NDVI (波段顺序: {band_order})...")
    
    if band_order == "BGRN":
        # 原始顺序：[B, G, R, NIR]
        red_idx, nir_idx = 2, 3
    elif band_order == "RGBN":
        # 重排序后：[R, G, B, NIR]
        red_idx, nir_idx = 0, 3
    else:
        raise ValueError(f"不支持的波段顺序: {band_order}")
    
    # 归一化数据
    normalized_data = normalize_data(original_data)
    
    red_band = normalized_data[red_idx, :, :]
    nir_band = normalized_data[nir_idx, :, :]
    
    print(f"  - 红光波段({red_idx})统计: min={red_band.min():.4f}, max={red_band.max():.4f}, mean={red_band.mean():.4f}")
    print(f"  - 近红外波段({nir_idx})统计: min={nir_band.min():.4f}, max={nir_band.max():.4f}, mean={nir_band.mean():.4f}")
    
    # 计算NDVI
    denominator = nir_band + red_band
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where(denominator != 0, (nir_band - red_band) / denominator, 0)
        ndvi = np.where(np.isfinite(ndvi), ndvi, 0)
    
    ndvi = np.clip(ndvi, -1, 1)
    
    print(f"  - 原始NDVI统计: min={ndvi.min():.4f}, max={ndvi.max():.4f}, mean={ndvi.mean():.4f}")
    
    return ndvi

def load_model_and_predict(data, model_path):
    """
    加载模型并进行超分辨率预测
    
    参数:
    data: 输入数据 [C, H, W]
    model_path: 模型路径
    
    返回:
    numpy.ndarray: 超分辨率结果
    """
    print(f"\n🚀 加载模型并进行超分辨率处理...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  - 设备: {device}")
    
    # 加载模型
    model = mlstac.load(model_path).compiled_model(device=device)
    
    # 转换为张量
    X = torch.from_numpy(data).float().to(device)
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"  - 输入张量形状: {X.shape}")
    
    # 超分辨率处理
    from fixed_predict_large import predict_large_fixed
    with torch.no_grad():
        superX = predict_large_fixed(X=X, model=model, overlap=32)
    
    result = superX.cpu().numpy()
    print(f"  - 超分辨率输出形状: {result.shape}")
    
    return result

def calculate_ndvi_super(super_data):
    """
    计算超分辨率后的NDVI
    
    参数:
    super_data: 超分辨率数据 [C, H, W]，顺序为[R, G, B, NIR]
    
    返回:
    numpy.ndarray: NDVI结果
    """
    print(f"\n📊 计算超分辨率NDVI...")
    
    # 超分辨率后的波段顺序是[R, G, B, NIR]
    red_band = super_data[0, :, :]
    nir_band = super_data[3, :, :]
    
    print(f"  - 红光波段统计: min={red_band.min():.4f}, max={red_band.max():.4f}, mean={red_band.mean():.4f}")
    print(f"  - 近红外波段统计: min={nir_band.min():.4f}, max={nir_band.max():.4f}, mean={nir_band.mean():.4f}")
    
    # 计算NDVI
    denominator = nir_band + red_band
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where(denominator != 0, (nir_band - red_band) / denominator, 0)
        ndvi = np.where(np.isfinite(ndvi), ndvi, 0)
    
    ndvi = np.clip(ndvi, -1, 1)
    
    print(f"  - 超分NDVI统计: min={ndvi.min():.4f}, max={ndvi.max():.4f}, mean={ndvi.mean():.4f}")
    
    return ndvi

def compare_ndvi_results(ndvi_original, ndvi_super, output_folder):
    """
    对比NDVI结果
    
    参数:
    ndvi_original: 原始NDVI
    ndvi_super: 超分辨率NDVI (需要下采样到原始分辨率)
    output_folder: 输出文件夹
    """
    print(f"\n📈 对比NDVI结果...")
    
    # 下采样超分辨率NDVI到原始分辨率
    from skimage.transform import resize
    ndvi_super_downsampled = resize(ndvi_super, ndvi_original.shape, 
                                   anti_aliasing=True, preserve_range=True)
    
    print(f"  - 原始NDVI形状: {ndvi_original.shape}")
    print(f"  - 超分NDVI形状: {ndvi_super.shape}")
    print(f"  - 下采样后超分NDVI形状: {ndvi_super_downsampled.shape}")
    
    # 计算差异
    diff = ndvi_super_downsampled - ndvi_original
    
    print(f"\n📊 统计对比:")
    print(f"  - 原始NDVI: min={ndvi_original.min():.4f}, max={ndvi_original.max():.4f}, mean={ndvi_original.mean():.4f}, std={ndvi_original.std():.4f}")
    print(f"  - 超分NDVI: min={ndvi_super_downsampled.min():.4f}, max={ndvi_super_downsampled.max():.4f}, mean={ndvi_super_downsampled.mean():.4f}, std={ndvi_super_downsampled.std():.4f}")
    print(f"  - 差异统计: min={diff.min():.4f}, max={diff.max():.4f}, mean={diff.mean():.4f}, std={diff.std():.4f}")
    print(f"  - 平均绝对误差: {np.mean(np.abs(diff)):.4f}")
    print(f"  - 均方根误差: {np.sqrt(np.mean(diff**2)):.4f}")
    
    # 创建可视化
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('NDVI计算对比分析', fontsize=16, fontweight='bold')
    
    # 原始NDVI
    im1 = axes[0, 0].imshow(ndvi_original, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[0, 0].set_title('原始分辨率NDVI')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    
    # 超分辨率NDVI（下采样）
    im2 = axes[0, 1].imshow(ndvi_super_downsampled, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[0, 1].set_title('超分辨率NDVI（下采样）')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # 差异图
    im3 = axes[0, 2].imshow(diff, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    axes[0, 2].set_title('NDVI差异 (超分 - 原始)')
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # 直方图对比
    axes[1, 0].hist(ndvi_original.flatten(), bins=50, alpha=0.7, label='原始NDVI', color='blue')
    axes[1, 0].hist(ndvi_super_downsampled.flatten(), bins=50, alpha=0.7, label='超分NDVI', color='red')
    axes[1, 0].set_xlabel('NDVI值')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].set_title('NDVI值分布对比')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 散点图
    sample_indices = np.random.choice(ndvi_original.size, min(10000, ndvi_original.size), replace=False)
    x_sample = ndvi_original.flatten()[sample_indices]
    y_sample = ndvi_super_downsampled.flatten()[sample_indices]
    
    axes[1, 1].scatter(x_sample, y_sample, alpha=0.5, s=1)
    axes[1, 1].plot([-1, 1], [-1, 1], 'r--', label='y=x')
    axes[1, 1].set_xlabel('原始NDVI')
    axes[1, 1].set_ylabel('超分NDVI')
    axes[1, 1].set_title('NDVI相关性分析')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 差异直方图
    axes[1, 2].hist(diff.flatten(), bins=50, alpha=0.7, color='green')
    axes[1, 2].set_xlabel('NDVI差异')
    axes[1, 2].set_ylabel('频次')
    axes[1, 2].set_title('NDVI差异分布')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, f'ndvi_comparison_{timestamp}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  - 对比图保存至: {output_path}")
    
    plt.show()
    
    return diff

def main():
    """
    主函数
    """
    # 配置路径
    test_file = "K:\\地理所\\工作\\呼伦贝尔论文_20250818\\数据\\SR_tiles_temp\\2024_03_08_sentinel_fused_r00_c00.tif"
    model_path = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"
    output_folder = "f:\\super_resolution\\code\\SR_CODE\\debug_output"
    
    print("🔍 开始NDVI计算对比测试")
    print(f"📁 测试文件: {test_file}")
    print(f"🤖 模型路径: {model_path}")
    print(f"📁 输出文件夹: {output_folder}")
    
    # 检查文件是否存在
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return
    
    # 1. 加载数据
    reordered_data, geo_info, original_data = load_single_tiff(test_file)
    
    # 2. 计算原始NDVI（两种波段顺序）
    print("\n" + "="*60)
    print("测试不同波段顺序的NDVI计算")
    print("="*60)
    
    ndvi_original_bgrn = calculate_ndvi_original(original_data, "BGRN")
    ndvi_original_rgbn = calculate_ndvi_original(reordered_data, "RGBN")
    
    # 3. 超分辨率处理
    print("\n" + "="*60)
    print("超分辨率处理")
    print("="*60)
    
    normalized_data = normalize_data(reordered_data)
    super_result = load_model_and_predict(normalized_data, model_path)
    
    # 4. 计算超分辨率NDVI
    ndvi_super = calculate_ndvi_super(super_result)
    
    # 5. 对比分析
    print("\n" + "="*60)
    print("对比分析")
    print("="*60)
    
    print("\n🔍 对比1: 原始BGRN顺序 vs 超分辨率")
    diff1 = compare_ndvi_results(ndvi_original_bgrn, ndvi_super, 
                                os.path.join(output_folder, "bgrn_vs_super"))
    
    print("\n🔍 对比2: 原始RGBN顺序 vs 超分辨率")
    diff2 = compare_ndvi_results(ndvi_original_rgbn, ndvi_super, 
                                os.path.join(output_folder, "rgbn_vs_super"))
    
    # 6. 波段顺序对比
    print("\n🔍 对比3: 不同波段顺序的原始NDVI")
    from skimage.transform import resize
    
    diff_band_order = ndvi_original_rgbn - ndvi_original_bgrn
    print(f"  - 波段顺序差异统计: min={diff_band_order.min():.4f}, max={diff_band_order.max():.4f}, mean={diff_band_order.mean():.4f}")
    
    if np.abs(diff_band_order.mean()) > 0.01:
        print("⚠️ 警告: 不同波段顺序计算的NDVI差异较大，可能存在波段顺序问题！")
    else:
        print("✅ 不同波段顺序的NDVI计算结果基本一致")
    
    print("\n🎉 NDVI对比测试完成！")
    print(f"📁 结果保存在: {output_folder}")

if __name__ == "__main__":
    main()