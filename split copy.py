import os
import sys
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
import glob
from tqdm import tqdm

# === PROJ环境修复 - 必须在任何地理库导入前执行 ===
def setup_proj_environment():
    """在导入任何地理库前设置PROJ环境"""
    # 从当前Python可执行文件路径推断conda环境
    python_path = sys.executable
    conda_env = os.path.dirname(python_path)
    
    # 尝试多个可能的PROJ路径
    possible_proj_paths = [
        os.path.join(conda_env, "Library", "share", "proj"),
        os.path.join(conda_env, "share", "proj"),
        os.path.join(os.path.dirname(conda_env), "Library", "share", "proj"),
        os.path.join(os.path.dirname(conda_env), "share", "proj")
    ]
    
    proj_found = False
    for proj_path in possible_proj_paths:
        if os.path.exists(proj_path):
            os.environ["PROJ_DATA"] = proj_path
            os.environ["PROJ_LIB"] = proj_path
            os.environ["GDAL_DATA"] = os.path.join(os.path.dirname(proj_path), "gdal")
            os.environ["PYPROJ_GLOBAL_CONTEXT"] = "ON"
            print(f"🔧 PROJ环境已配置: {proj_path}")
            proj_found = True
            break
    
    if not proj_found:
        print(f"⚠️ 未找到PROJ路径，尝试使用系统默认配置")
        # 设置基本环境变量
        os.environ["PYPROJ_GLOBAL_CONTEXT"] = "ON"

# 在任何导入前执行PROJ修复
setup_proj_environment()
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP重复库问题

def find_geotiff_files(input_dir):
    """
    查找输入目录中的所有GeoTIFF文件
    目的：递归搜索指定目录下的所有.tif和.tiff文件
    
    Args:
        input_dir (str): 输入目录路径
    
    Returns:
        list: GeoTIFF文件路径列表
    """
    # 支持的文件扩展名
    extensions = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
    
    geotiff_files = []
    
    # 递归搜索所有支持的文件格式
    for ext in extensions:
        pattern = os.path.join(input_dir, '**', ext)
        files = glob.glob(pattern, recursive=True)
        geotiff_files.extend(files)
    
    # 去重并排序
    geotiff_files = sorted(list(set(geotiff_files)))
    
    return geotiff_files

def calculate_tile_dimensions(width, height, target_tile_size=1024):
    """
    计算瓦片尺寸，生成固定大小的瓦片（适合模型处理）
    目的：将图像分割为固定尺寸的瓦片，避免模型处理时的张量尺寸问题
    
    Args:
        width (int): 图像宽度
        height (int): 图像高度
        target_tile_size (int): 目标瓦片尺寸，默认1024
    
    Returns:
        tuple: (tile_width_list, tile_height_list, cols, rows) 瓦片尺寸列表和网格数量
    """
    # 计算需要多少个瓦片来覆盖整个图像
    cols = (width + target_tile_size - 1) // target_tile_size  # 向上取整
    rows = (height + target_tile_size - 1) // target_tile_size  # 向上取整
    
    print(f"将生成 {rows}x{cols} = {rows*cols} 个瓦片，每个瓦片最大尺寸: {target_tile_size}x{target_tile_size}")
    
    # 计算每个瓦片的实际尺寸
    tile_widths = []
    tile_heights = []
    
    for col in range(cols):
        start_x = col * target_tile_size
        end_x = min(start_x + target_tile_size, width)
        tile_width = end_x - start_x
        tile_widths.append(tile_width)
    
    for row in range(rows):
        start_y = row * target_tile_size
        end_y = min(start_y + target_tile_size, height)
        tile_height = end_y - start_y
        tile_heights.append(tile_height)
    
    return tile_widths, tile_heights, cols, rows

def split_geotiff_to_tiles(input_file, output_dir, target_tile_size=1024):
    """
    将单个GeoTIFF文件分割为固定尺寸的瓦片
    目的：将大的tif文件分割为适合模型处理的小瓦片文件
    
    Args:
        input_file (str): 输入GeoTIFF文件路径
        output_dir (str): 输出目录路径
        target_tile_size (int): 目标瓦片尺寸，默认1024
    
    Returns:
        list: 生成的瓦片文件路径列表
    """
    print(f"正在处理文件: {os.path.basename(input_file)}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取文件基本信息
    file_stem = os.path.splitext(os.path.basename(input_file))[0]
    
    tile_files = []
    
    with rasterio.open(input_file) as src:
        # 获取图像基本信息
        width = src.width
        height = src.height
        count = src.count
        dtype = src.dtypes[0]  # 修复：使用dtypes[0]获取第一个波段的数据类型
        crs = src.crs
        transform = src.transform
        
        print(f"原始图像尺寸: {width} x {height}, 波段数: {count}")
        
        # 计算瓦片尺寸
        tile_widths, tile_heights, cols, rows = calculate_tile_dimensions(width, height, target_tile_size)
        
        print(f"瓦片宽度分布: {tile_widths}")
        print(f"瓦片高度分布: {tile_heights}")
        print(f"网格尺寸: {rows} 行 x {cols} 列")
        
        # 生成瓦片
        for row in range(rows):
            for col in range(cols):
                # 计算瓦片在原图中的位置
                start_x = col * target_tile_size
                start_y = row * target_tile_size
                tile_width = tile_widths[col]
                tile_height = tile_heights[row]
                
                # 创建窗口
                window = Window(start_x, start_y, tile_width, tile_height)
                
                # 读取瓦片数据
                tile_data = src.read(window=window)
                
                # 计算瓦片的地理变换
                tile_transform = rasterio.windows.transform(window, transform)
                
                # 生成输出文件名
                tile_filename = f"{file_stem}_r{row:02d}_c{col:02d}.tif"
                tile_path = os.path.join(output_dir, tile_filename)
                
                # 保存瓦片
                with rasterio.open(
                    tile_path,
                    'w',
                    driver='GTiff',
                    height=tile_height,
                    width=tile_width,
                    count=count,
                    dtype=dtype,
                    crs=crs,
                    transform=tile_transform,
                    compress='lzw',  # 使用LZW压缩减小文件大小
                    BIGTIFF='YES'    # 启用BigTIFF支持，处理大于4GB的文件
                ) as dst:
                    dst.write(tile_data)
                
                tile_files.append(tile_path)
                print(f"生成瓦片: {tile_filename} ({tile_width}x{tile_height})")
                print(f"  位置: ({start_x}, {start_y}) 到 ({start_x + tile_width}, {start_y + tile_height})")
    
    print(f"文件 {os.path.basename(input_file)} 分割完成，共生成 {len(tile_files)} 个瓦片")
    return tile_files

def batch_split_geotiffs(input_dir, output_dir, target_tile_size=1024):
    """
    批量分割输入目录中的所有GeoTIFF文件
    目的：处理整个文件夹中的所有tif文件
    
    Args:
        input_dir (str): 输入目录路径
        output_dir (str): 输出目录路径
        target_tile_size (int): 目标瓦片尺寸，默认1024
    
    Returns:
        dict: 处理结果统计
    """
    print(f"🚀 开始批量分割GeoTIFF文件")
    print(f"📁 输入目录: {input_dir}")
    print(f"📁 输出目录: {output_dir}")
    print(f"📐 目标瓦片尺寸: {target_tile_size}x{target_tile_size}")
    print("="*60)
    
    # 查找所有GeoTIFF文件
    geotiff_files = find_geotiff_files(input_dir)
    
    if not geotiff_files:
        print(f"⚠️ 在目录 {input_dir} 中未找到GeoTIFF文件")
        return {'total': 0, 'success': 0, 'failed': 0, 'tiles_generated': 0}
    
    print(f"📋 找到 {len(geotiff_files)} 个GeoTIFF文件:")
    for i, file_path in enumerate(geotiff_files, 1):
        print(f"  {i}. {os.path.basename(file_path)}")
    print()
    
    # 处理统计
    total_files = len(geotiff_files)
    success_count = 0
    failed_count = 0
    total_tiles = 0
    
    # 批量处理
    for file_path in tqdm(geotiff_files, desc="分割文件", unit="文件"):
        try:
            tile_files = split_geotiff_to_tiles(file_path, output_dir, target_tile_size)
            success_count += 1
            total_tiles += len(tile_files)
            print(f"✅ 成功: {os.path.basename(file_path)} -> {len(tile_files)} 个瓦片")
        except Exception as e:
            failed_count += 1
            print(f"❌ 失败: {os.path.basename(file_path)} - 错误: {str(e)}")
        print()
    
    # 输出处理结果
    print("="*60)
    print(f"🎉 批量分割完成！")
    print(f"📊 处理统计:")
    print(f"  - 总文件数: {total_files}")
    print(f"  - 成功处理: {success_count}")
    print(f"  - 处理失败: {failed_count}")
    print(f"  - 成功率: {success_count/total_files*100:.1f}%")
    print(f"  - 生成瓦片总数: {total_tiles}")
    print(f"📁 输出目录: {output_dir}")
    print("="*60)
    
    return {
        'total': total_files,
        'success': success_count,
        'failed': failed_count,
        'tiles_generated': total_tiles
    }

def main():
    """
    主函数：处理命令行参数并执行批量分割
    """
    # 默认路径配置
    default_input_dir = "F:\\data_agent\\SR_image_input"  # 输入目录
    default_output_dir = "F:\\data_agent\\SR_tiles_temp"   # 中间瓦片目录
    
    # 检查命令行参数
    if len(sys.argv) >= 2:
        input_dir = sys.argv[1]
    else:
        input_dir = default_input_dir
    
    if len(sys.argv) >= 3:
        output_dir = sys.argv[2]
    else:
        output_dir = default_output_dir
    
    # 检查输入目录是否存在
    if not os.path.exists(input_dir):
        print(f"❌ 错误: 输入目录不存在: {input_dir}")
        print(f"请确保输入目录存在，或者使用以下命令格式:")
        print(f"python split.py <输入目录> [输出目录]")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 执行批量分割
    try:
        result = batch_split_geotiffs(input_dir, output_dir, target_tile_size=1024)
        
        if result['success'] > 0:
            print(f"🎊 分割任务成功完成！")
        else:
            print(f"⚠️ 没有文件被成功处理")
            
    except Exception as e:
        print(f"❌ 批量处理过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()