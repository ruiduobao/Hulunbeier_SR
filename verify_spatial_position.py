#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
空间位置验证脚本
用于验证超分辨率处理后的GeoTIFF文件是否保持了正确的空间位置
"""

import rasterio
import numpy as np
from pathlib import Path

def verify_spatial_position(original_file, processed_file, scale_factor=4):
    """
    验证处理后文件的空间位置是否正确
    
    Args:
        original_file: 原始GeoTIFF文件路径
        processed_file: 处理后的GeoTIFF文件路径
        scale_factor: 预期的缩放因子
    """
    print(f"🔍 验证空间位置...")
    print(f"原始文件: {original_file}")
    print(f"处理文件: {processed_file}")
    print(f"预期缩放因子: {scale_factor}")
    print("-" * 60)
    
    # 读取原始文件信息
    with rasterio.open(original_file) as src_orig:
        orig_transform = src_orig.transform
        orig_crs = src_orig.crs
        orig_bounds = src_orig.bounds
        orig_width = src_orig.width
        orig_height = src_orig.height
        
        print(f"📍 原始文件信息:")
        print(f"  - 尺寸: {orig_width} x {orig_height}")
        print(f"  - 坐标系: {orig_crs}")
        print(f"  - 像素大小: {orig_transform.a:.6f} x {abs(orig_transform.e):.6f}")
        print(f"  - 左上角坐标: ({orig_transform.c:.6f}, {orig_transform.f:.6f})")
        print(f"  - 边界范围: {orig_bounds}")
    
    # 读取处理后文件信息
    with rasterio.open(processed_file) as src_proc:
        proc_transform = src_proc.transform
        proc_crs = src_proc.crs
        proc_bounds = src_proc.bounds
        proc_width = src_proc.width
        proc_height = src_proc.height
        
        print(f"\n📍 处理后文件信息:")
        print(f"  - 尺寸: {proc_width} x {proc_height}")
        print(f"  - 坐标系: {proc_crs}")
        print(f"  - 像素大小: {proc_transform.a:.6f} x {abs(proc_transform.e):.6f}")
        print(f"  - 左上角坐标: ({proc_transform.c:.6f}, {proc_transform.f:.6f})")
        print(f"  - 边界范围: {proc_bounds}")
    
    # 验证结果
    print(f"\n✅ 验证结果:")
    
    # 1. 检查坐标系是否一致
    crs_match = orig_crs == proc_crs
    print(f"  - 坐标系一致: {'✅' if crs_match else '❌'} {crs_match}")
    
    # 2. 检查尺寸缩放是否正确
    width_scale = proc_width / orig_width
    height_scale = proc_height / orig_height
    size_correct = abs(width_scale - scale_factor) < 0.1 and abs(height_scale - scale_factor) < 0.1
    print(f"  - 尺寸缩放正确: {'✅' if size_correct else '❌'} (实际: {width_scale:.2f}x{height_scale:.2f}, 预期: {scale_factor}x{scale_factor})")
    
    # 3. 检查像素大小是否正确缩放
    pixel_scale_x = orig_transform.a / proc_transform.a
    pixel_scale_y = abs(orig_transform.e) / abs(proc_transform.e)
    pixel_correct = abs(pixel_scale_x - scale_factor) < 0.1 and abs(pixel_scale_y - scale_factor) < 0.1
    print(f"  - 像素大小缩放正确: {'✅' if pixel_correct else '❌'} (实际: {pixel_scale_x:.2f}x{pixel_scale_y:.2f}, 预期: {scale_factor}x{scale_factor})")
    
    # 4. 检查左上角坐标是否一致（应该完全相同）
    coord_diff_x = abs(orig_transform.c - proc_transform.c)
    coord_diff_y = abs(orig_transform.f - proc_transform.f)
    coord_correct = coord_diff_x < 1e-6 and coord_diff_y < 1e-6
    print(f"  - 左上角坐标一致: {'✅' if coord_correct else '❌'} (差异: {coord_diff_x:.6f}, {coord_diff_y:.6f})")
    
    # 5. 检查边界范围是否一致
    bounds_diff = [
        abs(orig_bounds[0] - proc_bounds[0]),  # left
        abs(orig_bounds[1] - proc_bounds[1]),  # bottom
        abs(orig_bounds[2] - proc_bounds[2]),  # right
        abs(orig_bounds[3] - proc_bounds[3])   # top
    ]
    bounds_correct = all(diff < 1e-6 for diff in bounds_diff)
    print(f"  - 边界范围一致: {'✅' if bounds_correct else '❌'} (最大差异: {max(bounds_diff):.6f})")
    
    # 总体评估
    all_correct = crs_match and size_correct and pixel_correct and coord_correct and bounds_correct
    print(f"\n🎯 总体评估: {'✅ 空间位置完全正确!' if all_correct else '❌ 存在空间位置问题!'}")
    
    return all_correct

def main():
    """主函数"""
    # 查找最新的处理结果
    output_dir = Path("F:/data_agent/SR_image_output")
    
    # 查找最新的原始文件和超分辨率文件
    original_files = list(output_dir.glob("*_original_*.tif"))
    super_files = list(output_dir.glob("*_super_resolution_*.tif"))
    
    if not original_files or not super_files:
        print("❌ 未找到处理结果文件")
        return
    
    # 使用最新的文件
    original_file = max(original_files, key=lambda x: x.stat().st_mtime)
    super_file = max(super_files, key=lambda x: x.stat().st_mtime)
    
    print(f"🚀 开始验证空间位置...")
    print(f"时间: {Path(__file__).stat().st_mtime}")
    print("=" * 60)
    
    # 执行验证
    result = verify_spatial_position(original_file, super_file, scale_factor=4)
    
    print("=" * 60)
    if result:
        print("🎉 验证完成：空间位置修复成功！")
    else:
        print("⚠️  验证完成：仍存在空间位置问题，需要进一步调试。")

if __name__ == "__main__":
    main()