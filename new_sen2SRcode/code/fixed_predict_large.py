import torch
import itertools
from tqdm import tqdm

def define_iteration_fixed(dimension: tuple, chunk_size: int, overlap: int = 0):
    """修复版本的define_iteration"""
    
    # Define the iteration
    x_range = range(0, dimension[1], chunk_size - overlap)
    y_range = range(0, dimension[0], chunk_size - overlap)
    
    # Create the iteration
    iteration = list(itertools.product(x_range, y_range))
    
    # Fix the last chunk
    iteration = fix_lastchunk_fixed(iteration, dimension, chunk_size)
    
    return iteration

def fix_lastchunk_fixed(iterchunks, s2dim, chunk_size):
    """修复版本的fix_lastchunk"""
    
    # Fix the last chunk
    for i, (x, y) in enumerate(iterchunks):
        if x + chunk_size > s2dim[1]:
            x = s2dim[1] - chunk_size
        if y + chunk_size > s2dim[0]:
            y = s2dim[0] - chunk_size
        iterchunks[i] = (x, y)
    
    # Remove duplicates
    iterchunks = list(set(iterchunks))
    
    return iterchunks

def predict_large_fixed(
    X: torch.Tensor,
    model: torch.nn.Module,
    overlap: int = 32,
) -> torch.Tensor:
    
    # Run always in patches of 128x128 with 32 of overlap
    nruns = define_iteration_fixed(
        dimension=(X.shape[1], X.shape[2]),
        chunk_size=128,
        overlap=overlap,
    )
    
    # Define the output metadata        
    for index, point in enumerate(tqdm(nruns)):        
        
        # Read a block of the image        
        Xchunk = X[:, point[1] : (point[1] + 128), point[0] : (point[0] + 128)]
        
        # Store original chunk dimensions for later cropping
        original_h, original_w = Xchunk.shape[1], Xchunk.shape[2]
        
        # Ensure the chunk is exactly 128x128 by padding if necessary
        if Xchunk.shape[1] != 128 or Xchunk.shape[2] != 128:
            # Create a 128x128 chunk filled with zeros
            padded_chunk = torch.zeros((Xchunk.shape[0], 128, 128), dtype=Xchunk.dtype, device=Xchunk.device)
            # Copy the actual data to the padded chunk
            padded_chunk[:, :Xchunk.shape[1], :Xchunk.shape[2]] = Xchunk
            Xchunk = padded_chunk
        
        # Predict the SR
        result = model(Xchunk[None]).squeeze(0)
        
        # If index is 0, calculate resolution factor and create the output image
        if index == 0:
            res_n = result.shape[1] // 128
            output = torch.zeros(
                (result.shape[0], X.shape[1] * res_n, X.shape[2] * res_n),
                dtype=result.dtype,
                device="cpu",
            )
        
        # Crop the result to match the original chunk size (scaled by resolution factor)
        if original_h != 128 or original_w != 128:
            result = result[:, :original_h * res_n, :original_w * res_n]
            

        # Define the offset in the output space
        # If the point is at the border, the offset is 0 
        # otherwise consider the overlap
        offset_x = point[0] * res_n + overlap * res_n // 2
        offset_y = point[1] * res_n + overlap * res_n // 2
        if point[0] == 0:
            offset_x = 0
        if point[1] == 0:
            offset_y = 0        
            
        
        
        # Our output is always 128*res_n x 128*res_n, 
        # Crop this batch output in order to fit in the 
        # output image
        #         
        # There is three conditions:
        #  - The patch is at the initial borders        
        #  - The patch is at the final borders
        #  - The patch is in the middle of the image
        skip = overlap * res_n // 2

        # Work in the X axis
        if offset_x == 0: # Initial border
            length_x = 128 * res_n - skip
            result = result[:, :, :length_x]
        elif (offset_x + 128) == X.shape[2]:
            length_x = 128 * res_n
            result = result[:, :, :length_x]
        else:
            skip = overlap * res_n // 2
            length_x = 128 * res_n - skip
            result = result[:, :, skip:(128 * res_n)]
            
        # Work in the Y axis
        if offset_y == 0:            
            length_y = 128 * res_n - skip
            result = result[:, :length_y, :]            
        elif (offset_y + 128) == X.shape[1]:
            length_y = 128 * res_n
            result = result[:, :length_y, :]            
        else:
            length_y = 128 * res_n - skip
            result = result[:, skip:(128 * res_n), :]
        
        # Write the result in the output image
        output[:, offset_y:(offset_y + length_y), offset_x:(offset_x + length_x)] = result.detach().cpu()

    return output