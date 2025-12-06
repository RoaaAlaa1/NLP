"""
Clear GPU memory and check available VRAM.
Run this before training if you're getting OOM errors.
"""

import torch
import gc
import os

def clear_gpu_memory():
    """Clear all GPU memory."""
    if torch.cuda.is_available():
        # Clear PyTorch cache
        torch.cuda.empty_cache()
        
        # Force garbage collection
        gc.collect()
        
        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats()
        
        print("✓ GPU memory cleared!")
        print_gpu_memory()
    else:
        print("No CUDA device available.")

def print_gpu_memory():
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        total_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        free = total_memory - allocated
        
        print("\nGPU Memory Status:")
        print(f"  Total:     {total_memory:.2f} GiB")
        print(f"  Allocated: {allocated:.2f} GiB")
        print(f"  Reserved:  {reserved:.2f} GiB")
        print(f"  Free:      {free:.2f} GiB")
        print()

if __name__ == "__main__":
    print("Clearing GPU memory...")
    clear_gpu_memory()
    
    # Set memory optimization environment variable
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    print("✓ Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    print("\nYou can now run training with: python scripts/train.py")
