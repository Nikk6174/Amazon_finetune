import subprocess
import torch
import os

def get_gpu_memory():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,nounits,noheader'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.returncode == 0:
            free_memory = [int(x) for x in result.stdout.strip().split('\n')]
            return free_memory[0] if free_memory else 0
        return 0
    except Exception as e:
        return 0

def optimize_batch_size(base_batch_size=1, gradient_accumulation_steps=16):
    free_memory_mb = get_gpu_memory()
    
    if free_memory_mb < 3000:
        return 1, 32
    elif free_memory_mb < 4000:
        return 1, 16
    else:
        return base_batch_size, gradient_accumulation_steps

def clear_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

if __name__ == "__main__":
    free_mem = get_gpu_memory()
    print(f"Free GPU Memory: {free_mem} MB")
    
    batch_size, accum_steps = optimize_batch_size()
    print(f"Recommended batch_size: {batch_size}, gradient_accumulation_steps: {accum_steps}")