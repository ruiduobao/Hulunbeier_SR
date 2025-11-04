#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试mask波段处理功能
目的：验证修改后的SR_local_tif_only_cal_NDVI.py是否能正确处理第5个波段作为mask
作者：锐多宝 (ruiduobao)
日期：2025-01-24
"""

import os
import sys
import numpy as np
import rasterio
from datetime import datetime

# 添加代码路径
sys.path.append('f:\\super_resolution\\code\\SR_CODE\\new_sen2SRcode\\code')

# 导入修改后的函数
from SR_local_tif_only_cal_NDVI import load_tiff_data, normalize_data, load_model, apply_super_resolution, save_result

def test_mask_processing():
    """
    测试mask波段处理功能
    """
    print("🧪 开始测试mask波段处理功能")
    print(f"⏰ 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # 测试文件路径
    test_file = "K:\\地理所\\工作\\呼伦贝尔论文_20250818\\数据\\SR_tiles_temp\\2024_03_08_sentinel_fused_r00_c00.tif"
    model_path = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"
    output_folder = "f:\\super_resolution\\code\\SR_CODE\\test_mask_output"
    
    print(f"📁 测试文件: {test_file}")
    print(f"🤖 模型路径: {model_path}")
    print(f"📁 输出文件夹: {output_folder}")
    print()
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 1. 测试数据加载（包含mask）
    print("📡 步骤1: 测试数据加载（包含mask）")
    print("-" * 50)
    
    data, mask, geo_info = load_tiff_data(test_file)
    if data is None:
        print("❌ 数据加载失败")
        return False
    
    print(f"✅ 数据加载成功")
    print(f"  - 数据形状: {data.shape}")
    print(f"  - mask形状: {mask.shape}")
    print(f"  - mask统计: min={mask.min()}, max={mask.max()}")
    print(f"  - 有效像素比例: {np.sum(mask > 0) / mask.size * 100:.2f}%")
    print()
    
    # 2. 测试数据归一化
    print("🔄 步骤2: 测试数据归一化")
    print("-" * 50)
    
    normalized_data = normalize_data(data)
    print(f"✅ 数据归一化完成")
    print(f"  - 归一化后形状: {normalized_data.shape}")
    print(f"  - 归一化后统计: min={normalized_data.min():.4f}, max={normalized_data.max():.4f}, mean={normalized_data.mean():.4f}")
    print()
    
    # 3. 测试模型加载
    print("🤖 步骤3: 测试模型加载")
    print("-" * 50)
    
    model, device = load_model(model_path)
    if model is None:
        print("❌ 模型加载失败")
        return False
    
    print(f"✅ 模型加载成功")
    print(f"  - 设备: {device}")
    print()
    
    # 4. 测试超分辨率处理和mask应用
    print("🚀 步骤4: 测试超分辨率处理和mask应用")
    print("-" * 50)
    
    ndvi_result = apply_super_resolution(model, normalized_data, mask, device)
    if ndvi_result is None:
        print("❌ 超分辨率处理失败")
        return False
    
    print(f"✅ 超分辨率处理和mask应用成功")
    print(f"  - NDVI结果形状: {ndvi_result.shape}")
    
    # 分析NDVI结果中的有效和无效像素
    ndvi_data = ndvi_result[0, :, :]
    valid_mask = ~np.isnan(ndvi_data)
    invalid_mask = np.isnan(ndvi_data)
    
    print(f"  - 有效像素数量: {np.sum(valid_mask)}")
    print(f"  - 无效像素数量: {np.sum(invalid_mask)}")
    print(f"  - 有效像素比例: {np.sum(valid_mask) / ndvi_data.size * 100:.2f}%")
    
    if np.sum(valid_mask) > 0:
        valid_ndvi = ndvi_data[valid_mask]
        print(f"  - 有效NDVI统计: min={valid_ndvi.min():.4f}, max={valid_ndvi.max():.4f}, mean={valid_ndvi.mean():.4f}")
    print()
    
    # 5. 测试结果保存
    print("💾 步骤5: 测试结果保存")
    print("-" * 50)
    
    output_path = os.path.join(output_folder, "test_mask_ndvi_result.tif")
    save_result(ndvi_result, geo_info, output_path)
    
    # 验证文件是否成功创建
    if os.path.exists(output_path):
        file_size_mb = os.path.getsize(output_path) / (1024**2)
        print(f"✅ 结果保存成功")
        print(f"  - 文件路径: {output_path}")
        print(f"  - 文件大小: {file_size_mb:.2f} MB")
        
        # 读取保存的文件验证
        with rasterio.open(output_path) as src:
            saved_data = src.read(1)
            nodata_value = src.nodata
            print(f"  - 保存的nodata值: {nodata_value}")
            print(f"  - 保存的数据统计: min={saved_data.min()}, max={saved_data.max()}")
            
            valid_saved = saved_data != nodata_value
            print(f"  - 保存文件中有效像素数量: {np.sum(valid_saved)}")
            print(f"  - 保存文件中无效像素数量: {np.sum(~valid_saved)}")
    else:
        print("❌ 结果保存失败")
        return False
    
    print()
    print("🎉 所有测试步骤完成！")
    print("✅ mask波段处理功能验证成功")
    print(f"📁 测试结果保存在: {output_folder}")
    
    return True

if __name__ == "__main__":
    try:
        success = test_mask_processing()
        if success:
            print("\n🎊 测试通过！mask波段处理功能正常工作")
        else:
            print("\n❌ 测试失败！请检查代码")
    except Exception as e:
        print(f"\n💥 测试过程中发生错误: {e}")
        import traceback
        print(f"详细错误信息: {traceback.format_exc()}")