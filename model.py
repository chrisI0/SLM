import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    """
    Computes Multi-Head Causal Self-Attention.
    This allows tokens to attend to previous tokens but NOT future tokens.
    """
    def __init__(self, n_embd, n_head, bias=True):
        super().__init__()
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        
        # Key, Query, Value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        
        self.n_head = n_head
        self.n_embd = n_embd
        
        # Causal mask. This ensures attention is only paid to current and past tokens.
        # Register buffer tells PyTorch this is part of state, but not a trainable parameter.
        # Max sequence length (context window) we support is 1024 for buffers.
        self.register_buffer("bias", torch.tril(torch.ones(1024, 1024))
                                     .view(1, 1, 1024, 1024))

    def forward(self, x):
        B, T, C = x.size() # Batch size, Sequence length, Embedding dimension (n_embd)

        # 1. Project input to Q, K, V (Query, Key, Value)
        # We project to 3 * n_embd, then split into Q, K, V
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        
        # 2. Reshape for multi-head attention:
        # Split embedding dimension C into n_head heads of size head_size (C // n_head)
        # Shape change: (B, T, C) -> (B, T, n_head, head_size) -> (B, n_head, T, head_size)
        # Transposing n_head to dim 1 allows batch-matrix-multiplication across heads.
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # 3. Scaled dot-product attention
        # Query x Key^T scaled by sqrt(head_size)
        # Shape: (B, n_head, T, head_size) x (B, n_head, head_size, T) -> (B, n_head, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1) ** 0.5))
        
        # Apply causal mask: mask out future positions with negative infinity.
        # This makes softmax assign them exactly 0 probability.
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        
        # Softmax to get probability distribution over context
        att = F.softmax(att, dim=-1)
        
        # 4. Multiply by Value (V) to get output representation
        # Shape: (B, n_head, T, T) x (B, n_head, T, head_size) -> (B, n_head, T, head_size)
        y = att @ v
        
        # 5. Concatenate heads back together and project output
        # (B, n_head, T, head_size) -> (B, T, n_head, head_size) -> (B, T, C)
        # contiguous() guarantees the memory layout is contiguous after transpose.
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final output projection
        return self.c_proj(y)


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (Feed-Forward network).
    Expands the representation to a higher dimension, applies activation, and projects back.
    """
    def __init__(self, n_embd, bias=True):
        super().__init__()
        # Standard GPT-2 design projects embedding dimension to 4x size, then back.
        self.c_fc    = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * n_embd, n_embd, bias=bias)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """
    Transformer Block: combines LayerNorm, Multi-Head Attention, and MLP with Residual connections.
    Uses Pre-LayerNorm (LN is applied *before* the layer, which improves training stability).
    """
    def __init__(self, n_embd, n_head, bias=True):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, bias)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, bias)

    def forward(self, x):
        # 1. Attention path with skip connection
        x = x + self.attn(self.ln_1(x))
        # 2. MLP path with skip connection
        x = x + self.mlp(self.ln_2(x))
        return x


class SLM(nn.Module):
    """
    Small Language Model (Decoder-Only GPT-style Transformer).
    """
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, bias=True):
        super().__init__()
        self.block_size = block_size
        
        # Token embedding layer
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # Position embedding layer (learnable positional embeddings)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # Stack of Transformer blocks
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, bias) for _ in range(n_layer)])
        
        # Final LayerNorm
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Linear classifier head (projects embedding back to vocabulary logits)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=bias)
        
        # Initialize weights properly (improves training convergence)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        
        # Ensure input sequence length does not exceed model's supported context window (block_size)
        assert t <= self.block_size, f"Cannot forward sequence of length {t}, block size is only {self.block_size}"
        
        # Generate position indices (0, 1, ..., t-1)
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        
        # Token Embeddings + Positional Embeddings
        tok_emb = self.token_embedding_table(idx) # shape (b, t, n_embd)
        pos_emb = self.position_embedding_table(pos) # shape (t, n_embd)
        
        # Combine them (addition broadcasted across batch dimension)
        x = tok_emb + pos_emb # shape (b, t, n_embd)
        
        # Pass through the stack of Transformer blocks
        x = self.blocks(x) # shape (b, t, n_embd)
        
        # Apply final LayerNorm
        x = self.ln_f(x) # shape (b, t, n_embd)
        
        # Project representation to logits over vocabulary
        logits = self.lm_head(x) # shape (b, t, vocab_size)
        
        loss = None
        if targets is not None:
            # CrossEntropyLoss expects logits of shape (N, C) and targets of shape (N)
            # where N is the total number of tokens (B * T) and C is the vocabulary size
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens starting from a prompt (idx of shape (B, T)).
        """
        for _ in range(max_new_tokens):
            # Crop the context if it exceeds the maximum block size
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            
            # Forward pass to get logits for the last token in the sequence
            logits, _ = self(idx_cond)
            
            # Focus only on the last time step
            logits = logits[:, -1, :] / temperature # shape (B, vocab_size)
            
            # Optional: top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            # Softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # shape (B, 1)
            
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # shape (B, T+1)
            
        return idx


# Main block for testing model creation and verifying tensor shapes
if __name__ == "__main__":
    print("Testing SLM Model components...")
    
    # Vocabulary size (e.g., 65 unique characters)
    vocab_size = 65
    # Batch size (B), Sequence length (T)
    B, T = 4, 32
    
    # Model config (small/micro model for local testing)
    n_embd = 128
    n_head = 4
    n_layer = 3
    block_size = 64
    
    print(f"Configuring tiny model: n_embd={n_embd}, n_head={n_head}, n_layer={n_layer}, block_size={block_size}")
    model = SLM(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head, n_layer=n_layer, block_size=block_size)
    
    # Create random token indices
    dummy_input = torch.randint(0, vocab_size, (B, T))
    dummy_targets = torch.randint(0, vocab_size, (B, T))
    
    print(f"Input tensor shape: {dummy_input.shape}")
    logits, loss = model(dummy_input, dummy_targets)
    
    print(f"Logits shape: {logits.shape} (Expected: ({B}, {T}, {vocab_size}))")
    print(f"Loss value: {loss.item():.4f}")
    
    # Test generation
    generated = model.generate(dummy_input, max_new_tokens=10)
    print(f"Generated sequence shape: {generated.shape} (Expected: ({B}, {T + 10}))")
    print("\nModel sanity check PASSED successfully!")
