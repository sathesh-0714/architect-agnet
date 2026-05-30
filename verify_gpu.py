import sys
import os

def verify_environment():
    print("=" * 60)
    print("QISKIT METAL ARCHITECT AGENT - ENVIRONMENT VERIFICATION")
    print("=" * 60)
    print(f"Python Version: {sys.version}")
    print(f"Current Working Directory: {os.getcwd()}")
    
    # Check for numpy
    try:
        import numpy as np
        print(f"Numpy: AVAILABLE (v{np.__version__})")
    except ImportError:
        print("Numpy: NOT AVAILABLE")
        
    # Check for matplotlib
    try:
        import matplotlib
        print(f"Matplotlib: AVAILABLE (v{matplotlib.__version__})")
    except ImportError:
        print("Matplotlib: NOT AVAILABLE")
        
    # Check for tqdm
    try:
        import tqdm
        print("Tqdm: AVAILABLE")
    except ImportError:
        print("Tqdm: NOT AVAILABLE")
        
    # Check for PyTorch
    try:
        import torch
        print(f"PyTorch: AVAILABLE (v{torch.__version__})")
        cuda_avail = torch.cuda.is_available()
        print(f"CUDA Available: {cuda_avail}")
        if cuda_avail:
            print(f"CUDA Device Count: {torch.cuda.device_count()}")
            print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
            # Run a small tensor calculation on GPU
            print("Running sample tensor calculation on GPU...")
            x = torch.rand(5, 3).cuda()
            y = torch.rand(5, 3).cuda()
            z = x + y
            print(f"Tensor calculation successful! Result device: {z.device}")
        else:
            print("CUDA is NOT available in PyTorch. Please install PyTorch with CUDA support.")
    except ImportError:
        print("PyTorch: NOT AVAILABLE")
        
    # Check for Transformers
    try:
        import transformers
        print(f"Transformers: AVAILABLE (v{transformers.__version__})")
    except ImportError:
        print("Transformers: NOT AVAILABLE")
        
    # Check for Datasets
    try:
        import datasets
        print(f"Datasets: AVAILABLE (v{datasets.__version__})")
    except ImportError:
        print("Datasets: NOT AVAILABLE")
        
    # Check for Tokenizers
    try:
        import tokenizers
        print(f"Tokenizers: AVAILABLE")
    except ImportError:
        print("Tokenizers: NOT AVAILABLE")
    print("=" * 60)

if __name__ == "__main__":
    verify_environment()
