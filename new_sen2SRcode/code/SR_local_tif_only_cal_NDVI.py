#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量TIFF文件超分辨率处理和NDVI计算脚本
目的：批量处理本地TIFF文件，应用超分辨率模型，计算NDVI指数并保存

主要功能：
1. 加载本地TIFF文件（期望波段顺序：蓝、绿、红、近红外）
2. 重排序波段为模型期望格式（红、绿、蓝、近红外）
3. 应用SEN2SRLite_RGBN超分辨率模型
4. 使用超分辨率后的红光和近红外波段计算NDVI
5. 将NDVI保存为int16格式，值范围0-10000，使用LZW压缩

输出格式：
- 数据类型：int16
- 值范围：0-10000 (对应NDVI的-1到1)
- 压缩方式：LZW
- 文件命名：原文件名_NDVI.tif

更新日志：
- 移除了不再使用的save_ndvi_tiff_optimized函数
- 统一使用rasterio进行文件保存
- 优化了内存使用和文件压缩
- 专注于NDVI计算而非输出所有波段
"""

import os
import glob
import mlstac
import torch
import numpy as np
import rasterio
from tqdm import tqdm
import sen2sr
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
import shutil

def load_tiff_files(tiff_folder):
    """
    从指定文件夹加载所有TIFF文件
    目的：批量处理本地TIFF文件进行超分辨率处理
    
    参数:
    tiff_folder: TIFF文件所在文件夹路径
    
    返回:
    list: TIFF文件路径列表
    """
    print(f"📁 正在扫描TIFF文件夹: {tiff_folder}")
    
    # 支持多种TIFF文件扩展名
    tiff_patterns = ['*.tif']
    tiff_files = []
    
    for pattern in tiff_patterns:
        files = glob.glob(os.path.join(tiff_folder, pattern))
        tiff_files.extend(files)
    
    print(f"✅ 找到 {len(tiff_files)} 个TIFF文件")
    return sorted(tiff_files)

def load_tiff_data(file_path):
    """
    从TIFF文件加载数据
    目的：读取本地TIFF文件的遥感数据，支持mask波段处理
    
    参数:
    file_path: TIFF文件路径
    
    返回:
    tuple: (data_array, mask_array, geo_info)
    """
    print(f"📡 正在加载: {os.path.basename(file_path)}")
    
    try:
        with rasterio.open(file_path) as src:
            # 获取文件信息
            print(f"  - 尺寸: {src.width} x {src.height}")
            print(f"  - 波段数: {src.count}")
            print(f"  - 数据类型: {src.dtypes[0]}")
            
            # 读取前4个波段 (假设为BGRN顺序)
            bands_to_read = min(4, src.count)
            data = src.read(list(range(1, bands_to_read + 1)))  # 读取波段1-4
            
            # 读取第5个波段作为mask（如果存在）
            mask = None
            if src.count >= 5:
                mask = src.read(5)  # 读取第5个波段作为mask
                print(f"  - 检测到mask波段，mask统计: min={mask.min()}, max={mask.max()}")
                print(f"  - 有效像素数量: {np.sum(mask > 0)}, 无效像素数量: {np.sum(mask == 0)}")
            else:
                print("  - 未检测到mask波段，将创建全有效mask")
                mask = np.ones((src.height, src.width), dtype=np.uint8)
            
            # 重新排列波段顺序：假设输入是 [B, G, R, NIR]，模型需要 [R, G, B, NIR]
            if src.count >= 4:
                # 重排序：[B(0), G(1), R(2), NIR(3)] -> [R(2), G(1), B(0), NIR(3)]
                data = data[[2, 1, 0, 3], :, :]
                print("  - 波段重排序: B,G,R,NIR -> R,G,B,NIR")
            
            # 获取地理信息
            geo_info = {
                'transform': src.transform,
                'crs': src.crs,
                'width': src.width,
                'height': src.height
            }
            
            print(f"  - 数据形状: {data.shape}")
            print(f"  - mask形状: {mask.shape}")
            print(f"  - 原始数据统计: min={data.min()}, max={data.max()}, mean={data.mean():.2f}")
            
            # 检查数据是否全为0
            if data.max() == 0:
                print("⚠️ 警告: 原始TIFF数据全为0，可能是无效文件")
            
            return data, mask, geo_info
            
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None, None, None

def normalize_data(data):
    """
    数据归一化
    目的：将遥感数据归一化到模型期望的范围
    
    参数:
    data: 输入数据数组
    
    返回:
    numpy.ndarray: 归一化后的数据
    """
    print(f"  - 原始数据统计: min={data.min()}, max={data.max()}, mean={data.mean():.2f}")
    
    # 根据数据类型和实际值范围进行归一化

    # 可能是0-10000范围（Sentinel-2常见）
    normalized = data.astype(np.float32) / 10000.0
    print(f"  - 使用10000归一化 (检测到最大值: {data.max()})")

    
    print(f"  - 归一化后统计: min={normalized.min():.4f}, max={normalized.max():.4f}, mean={normalized.mean():.4f}")
    return normalized

def load_model(model_path):
    """
    加载超分辨率模型
    目的：加载本地的SEN2SRLite_RGBN模型
    
    参数:
    model_path: 模型文件夹路径
    
    返回:
    model: 加载的模型
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 设备: {device}")
    print(f"📦 正在加载模型: {model_path}")
    
    try:
        model = mlstac.load(model_path).compiled_model(device=device)
        print("✅ 模型加载成功")
        return model, device
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None

def apply_super_resolution(model, data, mask, device):
    """
    应用超分辨率处理并计算NDVI
    目的：使用sen2sr.predict_large处理大尺寸图像，然后计算NDVI，并应用mask掩膜
    
    参数:
    model: 超分辨率模型
    data: 输入数据 [C, H, W] - 期望顺序为[R, G, B, NIR]
    mask: mask数组 [H, W] - 0表示无效像素，非0表示有效像素
    device: 计算设备
    
    返回:
    numpy.ndarray: NDVI结果 [1, H, W]，无效像素设为NaN
    """
    print("🚀 正在进行超分辨率处理...")
    
    try:
        # 转换为PyTorch张量
        X = torch.from_numpy(data).float().to(device)
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        print(f"  - 输入张量形状: {X.shape}")
        
        # 使用predict_large处理大图像 (官方参数顺序: model=model, X=X, overlap=overlap)
        # 使用修复版本来解决张量尺寸不匹配问题
        from fixed_predict_large import predict_large_fixed
        with torch.no_grad():
            superX = predict_large_fixed(X=X, model=model, overlap=32)
        
        # 转换回numpy
        result = superX.cpu().numpy()
        print(f"  - 超分辨率输出形状: {result.shape}")
        
        # 提取红光和近红外波段进行NDVI计算
        # 波段顺序为[R, G, B, NIR]，所以红光=0，近红外=3
        red_band = result[0, :, :]    # 红光波段
        nir_band = result[3, :, :]    # 近红外波段
        
        print("📊 正在计算NDVI...")
        print(f"  - 超分前红光波段统计: min={red_band.min():.4f}, max={red_band.max():.4f}, mean={red_band.mean():.4f}")
        print(f"  - 超分前近红外波段统计: min={nir_band.min():.4f}, max={nir_band.max():.4f}, mean={nir_band.mean():.4f}")
        
        # 🔧 关键修复：将超分辨率输出限制在合理范围[0,1]内
        # 这是解决NDVI计算差异大的关键步骤
        print("🔧 正在限制超分辨率输出到合理范围[0,1]...")
        red_band = np.clip(red_band, 0.0, 1.0)    # 限制红光波段到[0,1]
        nir_band = np.clip(nir_band, 0.0, 1.0)    # 限制近红外波段到[0,1]
        
        print(f"  - 限制后红光波段统计: min={red_band.min():.4f}, max={red_band.max():.4f}, mean={red_band.mean():.4f}")
        print(f"  - 限制后近红外波段统计: min={nir_band.min():.4f}, max={nir_band.max():.4f}, mean={nir_band.mean():.4f}")
        
        # 计算NDVI: (NIR - Red) / (NIR + Red)
        # 避免除零错误和无效值警告
        denominator = nir_band + red_band
        
        # 使用numpy错误处理来抑制除零和无效值警告
        with np.errstate(divide='ignore', invalid='ignore'):
            ndvi = np.where(denominator != 0, (nir_band - red_band) / denominator, 0)
            # 处理可能的NaN和Inf值
            ndvi = np.where(np.isfinite(ndvi), ndvi, 0)
        
        # 将NDVI限制在[-1, 1]范围内
        ndvi = np.clip(ndvi, -1, 1)
        
        print(f"  - NDVI统计（应用mask前）: min={ndvi.min():.4f}, max={ndvi.max():.4f}, mean={ndvi.mean():.4f}")
        
        # 🎭 应用mask掩膜：将无效像素设为NaN
        print("🎭 正在应用mask掩膜...")
        
        # 由于超分辨率会改变图像尺寸，需要将mask也进行相应的缩放
        scale_factor_h = ndvi.shape[0] / mask.shape[0]
        scale_factor_w = ndvi.shape[1] / mask.shape[1]
        
        if scale_factor_h != 1.0 or scale_factor_w != 1.0:
            print(f"  - 缩放mask: 原始{mask.shape} -> 目标{ndvi.shape}")
            print(f"  - 缩放因子: H={scale_factor_h:.2f}, W={scale_factor_w:.2f}")
            # 使用最近邻插值缩放mask，保持0/1的二值特性
            mask_resized = zoom(mask, (scale_factor_h, scale_factor_w), order=0)
        else:
            mask_resized = mask
        
        # 应用mask：mask=0的像素设为NaN
        ndvi_masked = np.where(mask_resized > 0, ndvi, np.nan)
        
        # 计算有效像素的统计信息
        valid_pixels = np.sum(~np.isnan(ndvi_masked))
        invalid_pixels = np.sum(np.isnan(ndvi_masked))
        print(f"  - 有效像素数量: {valid_pixels}")
        print(f"  - 无效像素数量: {invalid_pixels}")
        
        if valid_pixels > 0:
            valid_ndvi = ndvi_masked[~np.isnan(ndvi_masked)]
            print(f"  - NDVI统计（应用mask后）: min={valid_ndvi.min():.4f}, max={valid_ndvi.max():.4f}, mean={valid_ndvi.mean():.4f}")
        else:
            print("  - ⚠️ 警告: 没有有效像素！")
        
        # 扩展维度以匹配输出格式 [1, H, W]
        ndvi_result = ndvi_masked[np.newaxis, :, :]
        
        print(f"  - 最终NDVI形状: {ndvi_result.shape}")
        print("✅ 超分辨率处理、NDVI计算和mask应用完成")
        
        return ndvi_result
        
    except Exception as e:
        print(f"❌ 超分辨率处理失败: {e}")
        import traceback
        print(f"  详细错误信息: {traceback.format_exc()}")
        return None

def save_result(result, geo_info, output_path):
    """
    保存NDVI结果
    目的：将NDVI结果保存为单波段GeoTIFF文件，使用int16格式和lzw压缩
    
    参数:
    result: NDVI结果数组，形状为[1, H, W]，值范围[-1, 1]
    geo_info: 地理信息
    output_path: 输出文件路径
    """
    print(f"💾 正在保存NDVI结果: {output_path}")
    print(f"  - 结果数据形状: {result.shape}")
    print(f"  - 结果数据类型: {result.dtype}")
    
    # 计算文件大小估算 (int16 = 2 bytes)
    estimated_size_mb = (result.shape[1] * result.shape[2] * 2) / (1024**2)
    print(f"  - 估算文件大小: {estimated_size_mb:.2f} MB")
    
    try:
        # 检查输出目录是否存在
        output_dir = os.path.dirname(output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"  - 创建输出目录: {output_dir}")
        
        # 更新地理变换（4倍超分辨率）
        transform = geo_info['transform']
        new_transform = rasterio.Affine(
            transform.a / 4,  # 像素大小缩小4倍
            transform.b,
            transform.c,
            transform.d,
            transform.e / 4,  # 像素大小缩小4倍
            transform.f
        )
        
        print("  - 正在转换NDVI数据格式...")
        # 获取NDVI数据（单波段）
        ndvi_data = result[0, :, :].astype(np.float32)
        
        # 计算有效像素的统计信息
        valid_mask = ~np.isnan(ndvi_data)
        valid_pixels = np.sum(valid_mask)
        total_pixels = ndvi_data.size
        
        if valid_pixels > 0:
            valid_ndvi = ndvi_data[valid_mask]
            print(f"  - 原始NDVI统计（有效像素）: min={valid_ndvi.min():.4f}, max={valid_ndvi.max():.4f}, mean={valid_ndvi.mean():.4f}")
            print(f"  - 有效像素: {valid_pixels}/{total_pixels} ({100*valid_pixels/total_pixels:.1f}%)")
        else:
            print("  - ⚠️ 警告: 没有有效的NDVI像素！")
        
        # 将NDVI从[-1,1]转换为[0,10000]
        # -1 -> 0, 0 -> 5000, 1 -> 10000
        # 首先处理有效值
        ndvi_scaled = np.full_like(ndvi_data, np.nan, dtype=np.float32)
        ndvi_scaled[valid_mask] = ((ndvi_data[valid_mask] + 1) / 2) * 10000
        
        # 处理无效值：NaN和Inf都设为nodata值
        nodata_value = -9999  # 使用-9999作为nodata值，更明确
        ndvi_scaled = np.where(np.isnan(ndvi_scaled), nodata_value, ndvi_scaled)
        ndvi_scaled = np.where(np.isinf(ndvi_scaled), nodata_value, ndvi_scaled)
        
        # 转换为int16并限制范围
        # 对于有效值，限制在[0, 10000]范围内；无效值保持为nodata_value
        valid_data_mask = ndvi_scaled != nodata_value
        ndvi_int16 = np.full_like(ndvi_scaled, nodata_value, dtype=np.int16)
        ndvi_int16[valid_data_mask] = np.clip(ndvi_scaled[valid_data_mask], 0, 10000).astype(np.int16)
        
        # 统计转换后的数据
        valid_final_mask = ndvi_int16 != nodata_value
        if np.sum(valid_final_mask) > 0:
            valid_final = ndvi_int16[valid_final_mask]
            print(f"  - 转换后统计（有效像素）: min={valid_final.min()}, max={valid_final.max()}, mean={valid_final.mean():.0f}")
        else:
            print("  - ⚠️ 转换后没有有效像素")
        
        print("  - 正在写入NDVI GeoTIFF文件...")
        # 保存单波段NDVI GeoTIFF，使用int16格式和lzw压缩
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=ndvi_int16.shape[0],
            width=ndvi_int16.shape[1],
            count=1,  # 单波段
            dtype=np.int16,  # 使用int16格式
            crs=geo_info['crs'],
            transform=new_transform,
            compress='lzw',  # lzw压缩
            predictor=2,     # 预测器
            nodata=nodata_value,  # 设置nodata值
            tiled=True,      # 使用分块存储
            blockxsize=512,  # 分块大小
            blockysize=512,
            BIGTIFF='IF_SAFER'  # 根据需要使用BigTIFF
        ) as dst:
            # 写入NDVI数据
            dst.write(ndvi_int16, 1)
            
            # 设置波段描述和元数据
            dst.set_band_description(1, "NDVI (Normalized Difference Vegetation Index)")
            dst.update_tags(1, 
                NDVI_SCALE='10000',
                NDVI_OFFSET='5000', 
                NDVI_RANGE='0-10000 (0=-1, 5000=0, 10000=1)',
                DESCRIPTION='NDVI scaled to int16: (NDVI+1)/2*10000'
            )
        
        # 验证文件是否成功创建
        if os.path.exists(output_path):
            file_size_mb = os.path.getsize(output_path) / (1024**2)
            print(f"✅ NDVI文件保存成功!")
            print(f"  - 文件路径: {output_path}")
            print(f"  - 实际文件大小: {file_size_mb:.2f} MB")
            print(f"  - 数据格式: int16, 值范围: 0-10000")
            print(f"  - 压缩方式: LZW")
        else:
            print("❌ 文件未成功创建")
        
    except MemoryError as e:
        print(f"❌ 内存不足: {e}")
        print("  建议：减少处理的图像尺寸或增加系统内存")
    except OSError as e:
        print(f"❌ 磁盘空间或权限错误: {e}")
        print("  建议：检查磁盘空间和文件夹写入权限")
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        print(f"  错误类型: {type(e).__name__}")
        import traceback
        print(f"  详细错误信息: {traceback.format_exc()}")

def move_files_to_final_folder(middle_folder, final_folder):
    """
    将中间文件夹中的所有文件转移到最终输出文件夹
    
    参数:
    middle_folder: 中间输出文件夹
    final_folder: 最终输出文件夹
    """
    print(f"\n📦 正在转移文件从 {middle_folder} 到 {final_folder}")
    
    # 确保最终输出文件夹存在
    os.makedirs(final_folder, exist_ok=True)
    
    # 获取中间文件夹中的所有文件
    files_to_move = glob.glob(os.path.join(middle_folder, "*"))
    
    if not files_to_move:
        print("  - 中间文件夹为空，无需转移")
        return
    
    moved_count = 0
    for file_path in files_to_move:
        if os.path.isfile(file_path):
            filename = os.path.basename(file_path)
            dest_path = os.path.join(final_folder, filename)
            
            try:
                shutil.move(file_path, dest_path)
                moved_count += 1
                print(f"  - 已转移: {filename}")
            except Exception as e:
                print(f"  - ❌ 转移失败 {filename}: {e}")
    
    print(f"✅ 成功转移 {moved_count} 个文件到最终输出文件夹")

def process_tiff_files(tiff_folder, model_path, output_folder_middle, output_folder_final, batch_size=40):
    """
    批量处理TIFF文件，每处理batch_size个文件后转移到最终文件夹
    目的：对文件夹中的所有TIFF文件进行超分辨率处理，分批转移结果
    
    参数:
    tiff_folder: 输入TIFF文件夹
    model_path: 模型路径
    output_folder_middle: 中间输出文件夹
    output_folder_final: 最终输出文件夹
    batch_size: 批处理大小，默认40个文件
    """
    # 创建输出文件夹
    os.makedirs(output_folder_middle, exist_ok=True)
    os.makedirs(output_folder_final, exist_ok=True)
    
    # 加载模型
    model, device = load_model(model_path)
    if model is None:
        return
    
    # 获取TIFF文件列表
    tiff_files = load_tiff_files(tiff_folder)
    if not tiff_files:
        print("❌ 未找到TIFF文件")
        return
    
    print(f"📊 批处理配置: 每 {batch_size} 个文件转移一次")
    
    # 处理每个文件
    processed_count = 0
    for i, tiff_file in enumerate(tiff_files, 1):
        print(f"\n{'='*60}")
        print(f"处理文件 {i}/{len(tiff_files)}: {os.path.basename(tiff_file)}")
        print(f"{'='*60}")
        
        # 加载数据（包含mask）
        data, mask, geo_info = load_tiff_data(tiff_file)
        if data is None:
            continue
        
        # 数据归一化
        normalized_data = normalize_data(data)
        
        # 超分辨率处理并计算NDVI（应用mask掩膜）
        ndvi_result = apply_super_resolution(model, normalized_data, mask, device)
        if ndvi_result is None:
            continue
        
        # 保存NDVI结果到中间文件夹
        base_name = os.path.splitext(os.path.basename(tiff_file))[0]
        output_path = os.path.join(output_folder_middle, f"{base_name}_NDVI.tif")
        save_result(ndvi_result, geo_info, output_path)
        
        processed_count += 1
        print(f"✅ 文件 {i}/{len(tiff_files)} 处理完成 (已处理: {processed_count})")
        
        # 检查是否需要转移文件
        if processed_count % batch_size == 0:
            print(f"\n🔄 已处理 {processed_count} 个文件，开始转移到最终文件夹...")
            move_files_to_final_folder(output_folder_middle, output_folder_final)
            print(f"继续处理剩余文件...\n")
    
    # 处理完所有文件后，转移剩余的文件
    remaining_files = glob.glob(os.path.join(output_folder_middle, "*"))
    if remaining_files:
        print(f"\n🔄 处理完成，转移剩余 {len(remaining_files)} 个文件到最终文件夹...")
        move_files_to_final_folder(output_folder_middle, output_folder_final)
    
    print(f"\n🎉 所有文件处理完成！最终结果保存在: {output_folder_final}")
    print(f"📊 总共处理了 {processed_count} 个文件")

if __name__ == "__main__":
    # 配置路径
    TIFF_FOLDER = "K:\地理所\工作\呼伦贝尔论文_20250818\数据\stf_output_split"  # 输入TIFF文件夹
    MODEL_PATH = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"  # 本地模型路径
    OUTPUT_FOLDER_middle = "f:\\super_resolution\\code\\SR_CODE\\output_sr_results2"  # 中间文件夹
    OUTPUT_FOLDER = "K:\地理所\工作\呼伦贝尔论文_20250818\数据\sentinel_SR_NDVI" #输出文件夹
    BATCH_SIZE = 40  # 批处理大小
    
    print("🚀 开始批量超分辨率处理")
    print(f"📁 输入文件夹: {TIFF_FOLDER}")
    print(f"🤖 模型路径: {MODEL_PATH}")
    print(f"📁 中间输出文件夹: {OUTPUT_FOLDER_middle}")
    print(f"📁 最终输出文件夹: {OUTPUT_FOLDER}")
    print(f"📦 批处理大小: {BATCH_SIZE} 个文件")
    
    # 开始处理
    process_tiff_files(TIFF_FOLDER, MODEL_PATH, OUTPUT_FOLDER_middle, OUTPUT_FOLDER, BATCH_SIZE)