import os
import mlstac
import torch
import numpy as np
import rasterio
import sen2sr
from tqdm import tqdm
import itertools

def define_iteration_debug(dimension: tuple, chunk_size: int, overlap: int = 0):
    """调试版本的define_iteration"""
    print(f"  - 图像尺寸: {dimension}")
    print(f"  - 块大小: {chunk_size}")
    print(f"  - 重叠: {overlap}")
    
    # Define the iteration
    x_range = range(0, dimension[1], chunk_size - overlap)
    y_range = range(0, dimension[0], chunk_size - overlap)
    
    print(f"  - X范围: {list(x_range)}")
    print(f"  - Y范围: {list(y_range)}")
    
    # Create the iteration
    iteration = list(itertools.product(x_range, y_range))
    print(f"  - 初始块数: {len(iteration)}")
    
    # Fix the last chunk
    iteration = fix_lastchunk_debug(iteration, dimension, chunk_size)
    print(f"  - 修正后块数: {len(iteration)}")
    
    return iteration

def fix_lastchunk_debug(iterchunks, s2dim, chunk_size):
    """调试版本的fix_lastchunk"""
    print(f"  - 修正前块坐标: {iterchunks[:5]}...")  # 显示前5个
    
    # Fix the last chunk
    for i, (x, y) in enumerate(iterchunks):
        orig_x, orig_y = x, y
        if x + chunk_size > s2dim[1]:
            x = s2dim[1] - chunk_size
        if y + chunk_size > s2dim[0]:
            y = s2dim[0] - chunk_size
        if orig_x != x or orig_y != y:
            print(f"    修正块 {i}: ({orig_x}, {orig_y}) -> ({x}, {y})")
        iterchunks[i] = (x, y)
    
    # Remove duplicates
    before_dedup = len(iterchunks)
    iterchunks = list(set(iterchunks))
    after_dedup = len(iterchunks)
    if before_dedup != after_dedup:
        print(f"  - 去重: {before_dedup} -> {after_dedup}")
    
    return iterchunks

def predict_large_debug(
    X: torch.Tensor,
    model: torch.nn.Module,
    overlap: int = 32,
) -> torch.Tensor:
    
    print(f"\n🔍 调试predict_large:")
    print(f"  - 输入张量形状: {X.shape}")
    print(f"  - 重叠: {overlap}")
    
    # Run always in patches of 128x128 with 32 of overlap
    nruns = define_iteration_debug(
        dimension=(X.shape[1], X.shape[2]),
        chunk_size=128,
        overlap=overlap,
    )
    
    print(f"\n📊 将处理 {len(nruns)} 个块")
    
    # Define the output metadata        
    for index, point in enumerate(tqdm(nruns)):        
        
        print(f"\n块 {index+1}/{len(nruns)}: 坐标 {point}")
        
        # Read a block of the image        
        Xchunk = X[:, point[1] : (point[1] + 128), point[0] : (point[0] + 128)]
        print(f"  - 提取块形状: {Xchunk.shape}")
        
        # Store original chunk dimensions for later cropping
        original_h, original_w = Xchunk.shape[1], Xchunk.shape[2]
        print(f"  - 原始尺寸: {original_h} x {original_w}")
        
        # Ensure the chunk is exactly 128x128 by padding if necessary
        if Xchunk.shape[1] != 128 or Xchunk.shape[2] != 128:
            print(f"  - 需要填充到128x128")
            # Create a 128x128 chunk filled with zeros
            padded_chunk = torch.zeros((Xchunk.shape[0], 128, 128), dtype=Xchunk.dtype, device=Xchunk.device)
            # Copy the actual data to the padded chunk
            padded_chunk[:, :Xchunk.shape[1], :Xchunk.shape[2]] = Xchunk
            Xchunk = padded_chunk
            print(f"  - 填充后形状: {Xchunk.shape}")
        
        # Predict the SR
        try:
            result = model(Xchunk[None]).squeeze(0)
            print(f"  - 模型输出形状: {result.shape}")
        except Exception as e:
            print(f"  - ❌ 模型预测失败: {e}")
            return None
        
        # If index is 0, calculate resolution factor and create the output image
        if index == 0:
            res_n = result.shape[1] // 128
            print(f"  - 分辨率倍数: {res_n}")
            output_shape = (result.shape[0], X.shape[1] * res_n, X.shape[2] * res_n)
            print(f"  - 输出图像形状: {output_shape}")
            output = torch.zeros(
                output_shape,
                dtype=result.dtype,
                device="cpu",
            )
        
        # Crop the result to match the original chunk size (scaled by resolution factor)
        if original_h != 128 or original_w != 128:
            crop_h, crop_w = original_h * res_n, original_w * res_n
            print(f"  - 裁剪结果到: {crop_h} x {crop_w}")
            result = result[:, :crop_h, :crop_w]
            print(f"  - 裁剪后形状: {result.shape}")
            

        # Define the offset in the output space
        # If the point is at the border, the offset is 0 
        # otherwise consider the overlap
        offset_x = point[0] * res_n + overlap * res_n // 2
        offset_y = point[1] * res_n + overlap * res_n // 2
        if point[0] == 0:
            offset_x = 0
        if point[1] == 0:
            offset_y = 0        
        
        print(f"  - 初始偏移: ({offset_x}, {offset_y})")
        
        # Our output is always 128*res_n x 128*res_n, 
        # Crop this batch output in order to fit in the 
        # output image
        skip = overlap * res_n // 2
        print(f"  - 跳过像素: {skip}")

        # Work in the X axis
        if offset_x == 0: # Initial border
            length_x = 128 * res_n - skip
            result = result[:, :, :length_x]
            print(f"  - X轴初始边界: length_x={length_x}")
        elif (offset_x + 128) == X.shape[2]:
            length_x = 128 * res_n
            result = result[:, :, :length_x]
            print(f"  - X轴最终边界: length_x={length_x}")
        else:
            length_x = 128 * res_n - skip
            result = result[:, :, skip:(128 * res_n)]
            print(f"  - X轴中间: length_x={length_x}, skip={skip}")
            
        # Work in the Y axis
        if offset_y == 0:            
            length_y = 128 * res_n - skip
            result = result[:, :length_y, :]
            print(f"  - Y轴初始边界: length_y={length_y}")
        elif (offset_y + 128) == X.shape[1]:
            length_y = 128 * res_n
            result = result[:, :length_y, :]
            print(f"  - Y轴最终边界: length_y={length_y}")
        else:
            length_y = 128 * res_n - skip
            result = result[:, skip:(128 * res_n), :]
            print(f"  - Y轴中间: length_y={length_y}, skip={skip}")
        
        print(f"  - 最终结果形状: {result.shape}")
        print(f"  - 写入位置: [{offset_y}:{offset_y + length_y}, {offset_x}:{offset_x + length_x}]")
        
        # 检查边界
        if offset_y + length_y > output.shape[1] or offset_x + length_x > output.shape[2]:
            print(f"  - ⚠️ 边界溢出警告!")
            print(f"    输出形状: {output.shape}")
            print(f"    写入范围: Y[{offset_y}:{offset_y + length_y}], X[{offset_x}:{offset_x + length_x}]")
        
        # Write the result in the output image
        try:
            output[:, offset_y:(offset_y + length_y), offset_x:(offset_x + length_x)] = result.detach().cpu()
            print(f"  - ✅ 成功写入")
        except Exception as e:
            print(f"  - ❌ 写入失败: {e}")
            return None
        
        # 处理所有块，但在出错时停止
        # if index >= 50:  # 处理前50个块
        #     print(f"\n🛑 调试模式：只处理前51个块")
        #     break

    return output

def test_debug():
    """调试大图像处理"""
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 设备: {device}")
    
    # 加载模型
    model_path = "f:\\super_resolution\\code\\SR_CODE\\model\\SEN2SRLite_RGBN"
    print(f"📦 正在加载模型: {model_path}")
    
    try:
        model = mlstac.load(model_path).compiled_model(device=device)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 加载TIFF文件
    tiff_file = "F:\\data_agent\\SR_tiles_temp\\2024_03_08_sentinel_fused_r03_c07.tif"
    
    if not os.path.exists(tiff_file):
        print(f"❌ 文件不存在: {tiff_file}")
        return
    
    print(f"📡 正在加载: {os.path.basename(tiff_file)}")
    
    with rasterio.open(tiff_file) as src:
        # 读取前4个波段
        data = src.read([1, 2, 3, 4])
        
        # 重排序波段: [B, G, R, NIR] -> [R, G, B, NIR]
        data = data[[2, 1, 0, 3], :, :]
        
        print(f"  - 数据形状: {data.shape}")
        print(f"  - 数据类型: {data.dtype}")
        print(f"  - 数据范围: {data.min()} - {data.max()}")
        
        # 归一化
        if data.dtype == np.uint16:
            if data.max() > 10000:
                data = data.astype(np.float32) / 65535.0
            elif data.max() > 1000:
                data = data.astype(np.float32) / 10000.0
            else:
                data = data.astype(np.float32) / data.max()
        else:
            data = data.astype(np.float32) / 255.0
        
        print(f"  - 归一化后范围: {data.min():.4f} - {data.max():.4f}")
        
        # 转换为张量
        X = torch.from_numpy(data).float().to(device)
        print(f"  - 张量形状: {X.shape}")
        
        # 测试调试版本的predict_large
        print("\n🚀 测试调试版本的predict_large...")
        try:
            with torch.no_grad():
                result = predict_large_debug(X, model, overlap=32)
            if result is not None:
                print(f"\n✅ 调试成功！输出形状: {result.shape}")
            else:
                print(f"\n❌ 调试失败！")
        except Exception as e:
            print(f"❌ 调试失败: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_debug()