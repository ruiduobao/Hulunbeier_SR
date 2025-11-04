import itertools
import torch

def define_iteration(dimension, chunk_size, overlap=0):
    dimy, dimx = dimension
    if chunk_size > max(dimx, dimy):
        return [(0, 0)]
    
    y_step = chunk_size - overlap
    x_step = chunk_size - overlap
    
    iterchunks = list(itertools.product(range(0, dimy, y_step), range(0, dimx, x_step)))
    
    def fix_lastchunk(iterchunks, s2dim, chunk_size):
        itercontainer = []
        for index_i, index_j in iterchunks:
            if index_i + chunk_size > s2dim[0]:
                index_i = max(s2dim[0] - chunk_size, 0)
            if index_j + chunk_size > s2dim[1]:
                index_j = max(s2dim[1] - chunk_size, 0)
            itercontainer.append((index_i, index_j))
        return itercontainer
    
    return fix_lastchunk(iterchunks, dimension, chunk_size)

# 模拟predict_large函数的块提取逻辑
def test_chunk_extraction():
    # 创建测试张量
    X = torch.randn(4, 1920, 2048)
    print(f'Input tensor shape: {X.shape}')
    
    nruns = define_iteration(dimension=(X.shape[1], X.shape[2]), chunk_size=128, overlap=32)
    print(f'Total chunks: {len(nruns)}')
    
    problematic_chunks = []
    
    for index, point in enumerate(nruns):
        # 模拟predict_large中的块提取
        Xchunk = X[:, point[1] : (point[1] + 128), point[0] : (point[0] + 128)]
        
        # 检查块的实际尺寸
        actual_shape = Xchunk.shape
        if actual_shape[1] != 128 or actual_shape[2] != 128:
            problematic_chunks.append((index, point, actual_shape))
            
        # 只打印前几个和最后几个
        if index < 5 or index >= len(nruns) - 5:
            print(f'Chunk {index}: start=({point[1]},{point[0]}), extracted_shape={actual_shape[1:]}')  
    
    if problematic_chunks:
        print(f'\nFound {len(problematic_chunks)} problematic chunks:')
        for idx, point, shape in problematic_chunks:
            print(f'  Chunk {idx}: start=({point[1]},{point[0]}), shape={shape[1:]}')
    else:
        print('\nAll chunks are 128x128 as expected!')
        
    # 检查边界情况
    print(f'\nImage dimensions: {X.shape[1]}x{X.shape[2]}')
    print(f'1920 % 96 = {1920 % 96}')  # 96 = 128 - 32 (step size)
    print(f'2048 % 96 = {2048 % 96}')
    
test_chunk_extraction()