import os
import mlstac
import torch
import numpy as np
import rasterio
import sen2sr

def test_small_patch():
    """测试128x128小块的超分辨率处理"""
    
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
    
    # 加载一个TIFF文件并提取128x128的块
    tiff_file = "F:\\data_agent\\SR_tiles_temp\\2024_03_08_sentinel_fused_r03_c07.tif"
    
    if not os.path.exists(tiff_file):
        print(f"❌ 文件不存在: {tiff_file}")
        return
    
    print(f"📡 正在加载: {os.path.basename(tiff_file)}")
    
    with rasterio.open(tiff_file) as src:
        # 读取前4个波段的128x128块
        data = src.read([1, 2, 3, 4], window=rasterio.windows.Window(0, 0, 128, 128))
        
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
        
        # 测试直接模型调用（128x128）
        print("\n🚀 测试直接模型调用（128x128）...")
        try:
            with torch.no_grad():
                result_direct = model(X[None]).squeeze(0)
            print(f"✅ 直接调用成功！输出形状: {result_direct.shape}")
        except Exception as e:
            print(f"❌ 直接调用失败: {e}")
            return
        
        # 测试predict_large函数
        print("\n🚀 测试predict_large函数...")
        try:
            with torch.no_grad():
                result_large = sen2sr.predict_large(model=model, X=X, overlap=32)
            print(f"✅ predict_large成功！输出形状: {result_large.shape}")
        except Exception as e:
            print(f"❌ predict_large失败: {e}")
            import traceback
            traceback.print_exc()
            return
        
        print("\n🎉 所有测试通过！")

if __name__ == "__main__":
    test_small_patch()