import os
import sys
import json
import torch
import torch.nn.functional as F

# Add the parent directory to the path so we can import from script.gpt_model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gpt_model import GPTModel

def sample_top_k_top_p(logits, top_k=50, top_p=0.9, temperature=0.7):
    """
    Filters logits using top-k and/or nucleus (top-p) filtering and samples next token.
    """
    # Scale by temperature
    logits = logits / max(1e-5, temperature)
    
    # Top-K filtering
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = float('-inf')
        
    # Top-P (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Map sorted indices back to original indices
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
        
    # Sample from multinomial distribution
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token

def generate(model, tokenizer, prompt, max_new_tokens=256, temperature=0.7, top_k=50, top_p=0.9, device="cpu"):
    """
    Generates constraints autoregressively using custom GPT model checkpoint.
    """
    model.eval()
    
    # Format input prompt matching training template
    input_text = f"<|endoftext|>Prompt: {prompt}\nConstraints: "
    
    # Tokenize input
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    
    generated = input_ids
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop inputs if they exceed block size limit of model
            if generated.size(1) > model.block_size:
                x_input = generated[:, -model.block_size:]
            else:
                x_input = generated
                
            # Forward pass to get logits for the last token
            logits, _ = model(x_input)
            
            # Select last timestep logits and squeeze batch dim: (vocab_size)
            next_token_logits = logits[0, -1, :]
            
            # Sample next token
            next_token = sample_top_k_top_p(
                next_token_logits.unsqueeze(0), 
                top_k=top_k, 
                top_p=top_p, 
                temperature=temperature
            )
            
            # Append next token to context
            generated = torch.cat((generated, next_token), dim=1)
            
            # Check for End of Text token
            if next_token.item() == tokenizer.eos_token_id:
                break
                
    # Decode only the newly generated tokens
    new_tokens = generated[0, input_ids.size(1):]
    generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return generated_text

def main():
    print("=" * 60)
    print("CUSTOM GPT CORE AUTO-REGRESSIVE CONSTRAINTS GENERATOR")
    print("=" * 60)
    
    # 1. Setup tokenizer
    try:
        from transformers import GPT2TokenizerFast as GPT2Tokenizer
    except ImportError:
        from transformers import GPT2Tokenizer
        
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # 2. Check for checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir = "model/gpt-from-scratch"
    checkpoint_path = os.path.join(checkpoint_dir, "gpt_from_scratch_final.pt")
    
    # Initialize model
    model = GPTModel(
        vocab_size=50257,
        n_layer=12,
        n_head=12,
        n_embd=768,
        block_size=512,
        use_checkpointing=False
    )
    
    if os.path.exists(checkpoint_path):
        print(f"Loading custom model weights from: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print("Model weights loaded successfully.")
    else:
        print(f"WARNING: Checkpoint {checkpoint_path} not found. Running generation with randomly initialized weights for demonstration purposes...")
        
    model.to(device)
    
    # Sample prompt
    sample_prompt = "Design a 127-qubit superconducting transmon grid layout with surface-code QEC decoder"
    print(f"\nPrompt: '{sample_prompt}'")
    print("Generating constraints block...")
    
    output = generate(
        model, 
        tokenizer, 
        prompt=sample_prompt, 
        max_new_tokens=256, 
        temperature=0.7, 
        top_k=50, 
        top_p=0.9, 
        device=device
    )
    
    print("\n--- GENERATED CONSTRAINTS BLOCK ---")
    print(output)
    print("-----------------------------------\n")

if __name__ == "__main__":
    main()
