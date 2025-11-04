#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试NDVI计算修复效果
目的：验证超分辨率输出范围限制后的NDVI计算是否正常

主要功能：
1. 加载一个测试TIFF文件
2. 应用修复后的超分辨率处理和NDVI计算
3. 输出详细的统计信息
4. 保存结果进行验证
"""

import os
import sys
import numpy as np
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入修复后的处理函数
from SR_local_tif_only_cal_NDVI import (
    load_tiff_data, 
    normalize_data, 
    load_model, 
    apply_super_resolution,
    save_result
)

def test_ndvi_fix():
    """
    测试NDVI计算修复效果
    """
    print("🧪 开始测试NDVI计算修复效果")
    print(f"⏰ 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 配置路径
    test_file = "K:\\地理所\\工作\\呼伦贝尔论文_20250818\\数据\\SR_tiles_temp\\2024_03_08_sentinel_fused_r00_c00.tif"
    model_path = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"
    output_folder = "f:\\super_resolution\\code\\SR_CODE\\test_fix_output"
    
    print(f"📁 测试文件: {test_file}")
    print(f"🤖 模型路径: {model_path}")
    print(f"📁 输出文件夹: {output_folder}")
    
    # 检查测试文件是否存在
    if not os.path.exists(test_file):
        print(f"❌ 测试文件不存在: {test_file}")
        return
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    try:
        print("\n" + "="*60)
        print("步骤1: 加载模型")
        print("="*60)
        
        # 加载模型
        model, device = load_model(model_path)
        if model is None:
            print("❌ 模型加载失败")
            return
        
        print("\n" + "="*60)
        print("步骤2: 加载测试数据")
        print("="*60)
        
        # 加载测试数据
        data, geo_info = load_tiff_data(test_file)
        if data is None:
            print("❌ 数据加载失败")
            return
        
        print("\n" + "="*60)
        print("步骤3: 数据归一化")
        print("="*60)
        
        # 数据归一化
        normalized_data = normalize_data(data)
        
        print("\n" + "="*60)
        print("步骤4: 超分辨率处理和NDVI计算（修复版本）")
        print("="*60)
        
        # 应用修复后的超分辨率处理
        ndvi_result = apply_super_resolution(model, normalized_data, device)
        if ndvi_result is None:
            print("❌ 超分辨率处理失败")
            return
        
        print("\n" + "="*60)
        print("步骤5: 保存修复后的NDVI结果")
        print("="*60)
        
        # 保存结果
        base_name = os.path.splitext(os.path.basename(test_file))[0]
        output_path = os.path.join(output_folder, f"{base_name}_NDVI_FIXED.tif")
        save_result(ndvi_result, geo_info, output_path)
        
        print("\n" + "="*60)
        print("测试结果总结")
        print("="*60)
        
        print(f"✅ 修复后NDVI统计:")
        ndvi_data = ndvi_result[0, :, :]
        print(f"  - 最小值: {ndvi_data.min():.4f}")
        print(f"  - 最大值: {ndvi_data.max():.4f}")
        print(f"  - 平均值: {ndvi_data.mean():.4f}")
        print(f"  - 标准差: {ndvi_data.std():.4f}")
        
        # 检查NDVI值分布
        valid_pixels = np.sum(np.isfinite(ndvi_data))
        total_pixels = ndvi_data.size
        print(f"  - 有效像素: {valid_pixels}/{total_pixels} ({100*valid_pixels/total_pixels:.1f}%)")
        
        # 检查NDVI值范围是否合理
        if ndvi_data.min() >= -1.0 and ndvi_data.max() <= 1.0:
            print("✅ NDVI值范围正常 [-1, 1]")
        else:
            print("⚠️ NDVI值范围异常")
        
        print(f"\n📁 修复后的NDVI文件已保存: {output_path}")
        print("🎉 测试完成！")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        print(f"详细错误信息: {traceback.format_exc()}")

if __name__ == "__main__":
    test_ndvi_fix()