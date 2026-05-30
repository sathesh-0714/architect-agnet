import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class LayerNorm(nn.Module):
    """
    Custom Layer Normalization module implemented from scratch.
    Normalizes activations across the last (hidden) dimension.
    """
    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias

class CausalSelfAttention(nn.Module):
    """
    Causally-masked Multi-Head Self-Attention module implemented from scratch.
    """
    def __init__(self, n_embd, n_head, bias=True, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0, "hidden dimension must be divisible by head count"
        
        # Key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        
        # Regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        
        # Flash attention or causal mask buffer
        self.register_buffer("bias", torch.tril(torch.ones(1024, 1024))
                                     .view(1, 1, 1024, 1024))

    def forward(self, x):
        B, T, C = x.size() # Batch size, Sequence length, Embedding dimension (n_embd)

        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape to (B, n_head, T, head_size)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        # Self-attention: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        # Scale dot-product
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # Apply causal mask (lower triangular)
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        
        # Softmax & Dropout
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        # Multiply by value matrix: (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = att @ v 
        
        # Re-assemble all head outputs side-by-side: (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection and residue dropout
        y = self.resid_dropout(self.c_proj(y))
        return y

class FeedForward(nn.Module):
    """
    Standard Feed-Forward Network (MLP) within the transformer block.
    """
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        # Standard GPT MLP goes up to 4x embedding dimension
        self.c_fc    = nn.Linear(n_embd, 4 * n_embd)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    """
    A single pre-LN Transformer Layer Block.
    """
    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        self.ln_1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout=dropout)
        self.ln_2 = LayerNorm(n_embd)
        self.mlp  = FeedForward(n_embd, dropout=dropout)

    def forward(self, x):
        # Pre-LayerNorm residuals
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPTModel(nn.Module):
    """
    GPT-style Language Model built completely from scratch in PyTorch.
    Optimized for GPU mixed-precision and gradient checkpointing support.
    """
    def __init__(self, vocab_size=50257, n_layer=12, n_head=12, n_embd=768, block_size=1024, dropout=0.1, use_checkpointing=False):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.use_checkpointing = use_checkpointing

        # Embedding layer
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(vocab_size, n_embd),
            wpe = nn.Embedding(block_size, n_embd),
            drop = nn.Dropout(dropout),
            h = nn.ModuleList([Block(n_embd, n_head, dropout=dropout) for _ in range(n_layer)]),
            ln_f = LayerNorm(n_embd),
        ))
        
        # Next-token prediction head
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Tie weights between embedding and output head (GPT standard)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)
        print(f"GPTModel initialized. Use Checkpointing = {use_checkpointing}")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def enable_gradient_checkpointing(self, enable=True):
        self.use_checkpointing = enable
        print(f"Gradient Checkpointing set to: {enable}")

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, f"Cannot forward sequence of length {t}, block size limit is {self.block_size}"
        
        # Create position indices: (t)
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # shape (1, t)

        # Forward token and position embeddings
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (1, t, n_embd)
        
        x = self.transformer.drop(tok_emb + pos_emb)

        # Forward through all 12 blocks
        for block in self.transformer.h:
            if self.use_checkpointing and self.training:
                # Custom checkpoint function wrapper to avoid storing intermediate activations
                # We define a helper block forward that takes only tensor input
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                x = checkpoint(create_custom_forward(block), x, use_reentrant=False)
            else:
                x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # Calculate logits and compute cross entropy loss for next-token prediction
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
            return logits, loss
        else:
            # Only return logits for the final token during generation to speed up inference
            logits = self.lm_head(x[:, [-1], :]) # note: maintaining 3D shape (b, 1, vocab_size)
            return logits, None

    def get_parameter_count(self):
        """
        Calculates total and trainable parameter counts.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # Account for tied weights (lm_head and wte share the same weights)
        tied_params = self.transformer.wte.weight.numel()
        
        return {
            "total_raw": total_params,
            "total_unique": total_params - tied_params,
            "trainable": trainable_params
        }

    def print_summary(self):
        """
        Outputs a highly structured, detailed parameter and layer summary to the console.
        """
        counts = self.get_parameter_count()
        print("=" * 60)
        print("GPT MODEL ARCHITECTURE SUMMARY (FROM SCRATCH)")
        print("=" * 60)
        print(f"Vocabulary Size      : {self.vocab_size}")
        print(f"Layers (Block Count) : {len(self.transformer.h)}")
        print(f"Hidden Dimensions    : {self.transformer.wte.weight.size(1)}")
        print(f"Attention Heads      : {self.transformer.h[0].attn.n_head}")
        print(f"Block Context Size   : {self.block_size}")
        print("-" * 60)
        print(f"Total Parameters     : {counts['total_raw']:,} (including tied weights)")
        print(f"Unique Parameters    : {counts['total_unique']:,} (with weight tying)")
        print(f"Trainable Parameters : {counts['trainable']:,}")
        print("=" * 60)
        
if __name__ == "__main__":
    # Test initialization locally
    model = GPTModel(use_checkpointing=True)
    model.print_summary()
