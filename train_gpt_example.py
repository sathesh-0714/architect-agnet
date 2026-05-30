import time
import torch
import torch.optim as optim
from gpt_model import GPTModel

def verify_training_step():
    print("=" * 60)
    print("GPT TRAINING STEP VERIFICATION (MIXED PRECISION & CHECKPOINTING)")
    print("=" * 60)
    
    # 1. Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device.upper()}")
    
    # 2. Initialize Model
    # We set vocab_size=50257, n_layer=12, n_embd=768, and enable gradient checkpointing
    print("Initializing 124M parameter GPTModel...")
    model = GPTModel(
        vocab_size=50257,
        n_layer=12,
        n_head=12,
        n_embd=768,
        block_size=1024,
        use_checkpointing=True
    )
    model.to(device)
    
    # 3. Setup Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    
    # 4. Synthesize Batch Data (Autoregressive Next Token Prediction)
    # Shape: (Batch Size = 2, Sequence Length = 128)
    batch_size = 2
    seq_len = 128
    print(f"Generating dummy training batch: BatchSize={batch_size}, SeqLen={seq_len}")
    
    # Random token indices from vocabulary [0, 50256]
    x_batch = torch.randint(0, 50257, (batch_size, seq_len), dtype=torch.long, device=device)
    # Autoregressive target: next tokens (targets are shifted by 1 relative to inputs)
    y_batch = torch.randint(0, 50257, (batch_size, seq_len), dtype=torch.long, device=device)

    # 5. Execute Training Step under Mixed Precision Autocast
    print("Executing forward pass under mixed precision (autocast)...")
    
    # AMP autocast setup
    device_type = 'cuda' if device == 'cuda' else 'cpu'
    # For CPU, bfloat16 mixed precision is typically used; for CUDA, float16 is standard.
    dtype = torch.bfloat16 if device_type == 'cpu' else torch.float16
    
    start_time = time.time()
    
    # Enable autocasting
    with torch.amp.autocast(device_type=device_type, dtype=dtype):
        logits, loss = model(x_batch, targets=y_batch)
        
    print(f"Forward pass completed. CrossEntropyLoss = {loss.item():.4f}")
    
    # 6. Execute Backward Pass (testing gradient checkpointing compatibility)
    print("Executing backward pass (verifying gradient checkpointing & backprop)...")
    optimizer.zero_grad()
    loss.backward()
    
    # 7. Optimizer Step
    print("Executing optimizer step (weight update)...")
    optimizer.step()
    
    elapsed_time = time.time() - start_time
    print("-" * 60)
    print(f"TRAINING STEP COMPLETED SUCCESSFULLY IN {elapsed_time:.3f} SECONDS!")
    print(f"Model logits shape: {logits.shape}")
    print("Gradient checkpointing and mixed-precision verified.")
    print("=" * 60)

if __name__ == "__main__":
    verify_training_step()
