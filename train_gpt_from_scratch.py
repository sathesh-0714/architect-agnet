import os
import sys
import json
import time
import argparse
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

# Add the parent directory to the path so we can import from script.gpt_model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gpt_model import GPTModel

class SFTDataset(Dataset):
    """
    Custom PyTorch Dataset for Supervised Fine-Tuning (SFT) of the custom GPT model.
    Pads and tokenizes sequences such that the loss is only calculated on the assistant response (constraints).
    """
    def __init__(self, filepath, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        print(f"Loading SFT data from {filepath}...")
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))
        print(f"Loaded {len(self.examples)} examples.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        prompt = example["prompt"]
        constraints_str = json.dumps(example["constraints"])
        
        # Build prompt-response template
        # Standard format: <|endoftext|>Prompt: {prompt}\nConstraints: {constraints}<|endoftext|>
        full_text = f"<|endoftext|>Prompt: {prompt}\nConstraints: {constraints_str}<|endoftext|>"
        
        # Tokenize
        encodings = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids = encodings["input_ids"].squeeze(0)
        
        # For SFT, we calculate loss only on the target part (Constraints).
        # We search for where the "Constraints: " string begins in token ids to mask the prompt.
        prompt_text = f"<|endoftext|>Prompt: {prompt}\nConstraints: "
        prompt_encodings = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        prompt_len = prompt_encodings["input_ids"].size(1)
        
        # Create targets
        # Standard causal targets are shifted left by 1 (handled in cross entropy loss usually),
        # but here we set all elements in targets up to prompt_len to -100 (ignored in loss computation).
        targets = input_ids.clone()
        targets[:prompt_len] = -100
        
        # Also replace padding token IDs in target with -100
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 50256
        targets[input_ids == pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "targets": targets
        }


def save_checkpoint(state, checkpoint_dir, filename):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(state, checkpoint_path)
    return checkpoint_path


def train(args):
    print("=" * 70)
    print("CUSTOM GPT FROM-SCRATCH TRAINING PIPELINE")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device.type.upper()}")
    if device.type == "cuda":
        print(f"Active GPU: {torch.cuda.get_device_name(0)}")

    if not os.path.exists(args.dataset_path):
        print(f"Dataset not found at {args.dataset_path}. Programmatically generating standard dataset...")
        from dataset_generator import DatasetGenerator
        generator = DatasetGenerator()
        generator.generate_dataset(200, "data")
        args.dataset_path = "data/dataset_1000_architect.jsonl"

    print("Loading tokenizer (GPT2Tokenizer)...")
    try:
        from transformers import GPT2TokenizerFast as GPT2Tokenizer
    except ImportError:
        from transformers import GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    dataset = SFTDataset(args.dataset_path, tokenizer, max_length=args.max_length)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    print(f"Training subset size  : {len(train_dataset)}")
    print(f"Validation subset size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print("Initializing custom GPTModel...")
    model = GPTModel(
        vocab_size=50257,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.max_length,
        use_checkpointing=args.use_checkpointing
    )
    model.to(device)
    model.print_summary()

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == 'cuda'
    dtype = torch.float16 if use_amp else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    writer = None
    if args.use_tensorboard:
        if TENSORBOARD_AVAILABLE:
            writer = SummaryWriter(log_dir=args.output_dir)
        else:
            print("WARNING: TensorBoard is not available. Install torch.utils.tensorboard to enable TensorBoard logging.")

    print("-" * 70)
    print(f"Starting training for {args.epochs} epochs (Total Steps: {total_steps})...")
    print("-" * 70)

    train_losses = []
    val_losses = []
    step_metrics = []

    best_val_loss = float('inf')
    patience_counter = 0
    stop_training = False

    start_time = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in progress_bar:
            x = batch["input_ids"].to(device, non_blocking=True)
            y = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad()
            
            with torch.amp.autocast(enabled=use_amp, device_type=device.type, dtype=dtype):
                _, loss = model(x, targets=y)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            epoch_loss += loss.item()
            global_step += 1

            train_losses.append(loss.item())
            step_metrics.append(global_step)

            if writer:
                writer.add_scalar('train/loss', loss.item(), global_step)
                writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)

            progress_bar.set_postfix({
                'step': global_step,
                'loss': f"{loss.item():.4f}",
                'lr': f"{scheduler.get_last_lr()[0]:.2e}"
            })

            if global_step % args.log_interval == 0 or global_step == total_steps:
                val_loss = evaluate(model, val_loader, device, device.type, dtype)
                val_losses.append((global_step, val_loss))
                if writer:
                    writer.add_scalar('val/loss', val_loss, global_step)
                print(f"\n[Step {global_step}] Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}")

                improved = val_loss + args.early_stopping_delta < best_val_loss
                if improved:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_path = save_checkpoint({
                        'step': global_step,
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': val_loss
                    }, args.output_dir, f"best_val_step_{global_step}.pt")
                    print(f"Saved best checkpoint: {best_path}")
                else:
                    patience_counter += 1
                    print(f"No improvement. Patience {patience_counter}/{args.early_stopping_patience}")

                if patience_counter >= args.early_stopping_patience:
                    print("Early stopping triggered because validation loss stopped improving.")
                    stop_training = True

            if global_step % args.checkpoint_steps == 0:
                ckpt_path = save_checkpoint({
                    'step': global_step,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item()
                }, args.output_dir, f"checkpoint_step_{global_step}.pt")
                print(f"Saved periodic checkpoint: {ckpt_path}")

            if stop_training:
                break

        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} completed. Average training loss: {avg_epoch_loss:.4f}")

        epoch_path = save_checkpoint({
            'epoch': epoch,
            'step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_epoch_loss
        }, args.output_dir, f"epoch_{epoch}.pt")
        print(f"Saved epoch checkpoint: {epoch_path}")

        if stop_training:
            break

    total_time = time.time() - start_time
    print("-" * 70)
    print(f"TRAINING COMPLETED SUCCESSFULLY IN {total_time/60:.2f} MINUTES!")

    final_path = os.path.join(args.output_dir, "gpt_from_scratch_final.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Saved final weights to {final_path}")

    if writer:
        writer.close()

    plot_curves(step_metrics, train_losses, val_losses, args.output_dir)
    print("=" * 70)

def evaluate(model, val_loader, device, device_type, dtype):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x = batch["input_ids"].to(device)
            y = batch["targets"].to(device)
            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                _, loss = model(x, targets=y)
            val_loss += loss.item()
    return val_loss / len(val_loader) if len(val_loader) > 0 else 0.0

def plot_curves(steps, train_losses, val_losses, output_dir):
    plt.figure(figsize=(10, 5))
    plt.plot(steps, train_losses, label="Train Loss", color="#ff007f", alpha=0.6)
    
    if val_losses:
        val_steps, val_vals = zip(*val_losses)
        plt.plot(val_steps, val_vals, label="Validation Loss", color="#00f5d4", marker="o", linewidth=2)
        
    plt.title("GPT Training Loss Curve (From Scratch)", fontsize=14, color="#1d1a39")
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Cross-Entropy Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    
    plot_path = os.path.join(output_dir, "training_loss_curve.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training performance curve plot to {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom GPT model from scratch")
    parser.add_argument("--dataset_path", type=str, default="data/dataset_1000_architect.jsonl", help="Path to JSONL dataset")
    parser.add_argument("--output_dir", type=str, default="model/gpt-from-scratch", help="Directory to save custom model weights")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max_length", type=int, default=256, help="Maximum context length")
    parser.add_argument("--n_layer", type=int, default=12, help="Number of transformer layer blocks")
    parser.add_argument("--n_head", type=int, default=12, help="Number of attention heads")
    parser.add_argument("--n_embd", type=int, default=768, help="Hidden dimensions size")
    parser.add_argument("--use_checkpointing", action="store_true", default=True, help="Enable gradient checkpointing")
    parser.add_argument("--log_interval", type=int, default=50, help="Evaluate and print every N steps")
    parser.add_argument("--checkpoint_steps", type=int, default=200, help="Save checkpoint every N training steps")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="Early stopping patience in validation checks")
    parser.add_argument("--early_stopping_delta", type=float, default=0.001, help="Minimum improvement threshold to reset early stopping")
    parser.add_argument("--use_tensorboard", action="store_true", default=False, help="Enable TensorBoard logging")

    # In practice we parse command line arguments
    args = parser.parse_args(args=[] if 'ipykernel' in sys.modules else None)

    # Run training
    train(args)
