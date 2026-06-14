import os
import time
import torch
from model import SLM

# ==========================================
# 1. HYPERPARAMETERS & CONFIGURATION
# ==========================================
# We set these parameters so it can run quickly and fit easily on your 4GB GTX 1650.
batch_size = 32          # How many independent sequences do we process in parallel?
block_size = 64          # What is the maximum context length for predictions?
max_iters = 2500         # How many training iterations to run?
eval_interval = 250      # How often do we evaluate and print loss?
learning_rate = 1e-3     # Learning rate for the optimizer (AdamW)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 100         # Number of batches to average for loss estimation

# Model Architecture Configuration (Micro size: ~0.2M parameters, fits 4GB easily)
n_embd = 128
n_head = 4
n_layer = 4
bias = True

print(f"Using device: {device.upper()}")
if device == 'cuda':
    print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")

# ==========================================
# 2. DATA LOADING & TOKENIZATION
# ==========================================
# Read the dataset
dataset_path = 'input.txt'
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Could not find dataset file '{dataset_path}'. Please run 'python download_data.py' first.")

with open(dataset_path, 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Dataset loaded. Total length: {len(text):,} characters.")

# Create the Character-level Vocabulary (Tokenization)
# We find all unique characters in the text and sort them.
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocabulary size: {vocab_size} unique characters.")
print(f"Character List: {''.join(repr(c) for c in chars[:20])} ...")

# Create lookup tables: mapping characters to integers and vice versa
char_to_int = { ch:i for i,ch in enumerate(chars) }
int_to_char = { i:ch for i,ch in enumerate(chars) }

# Encoder: takes a string, outputs a list of integers
encode = lambda s: [char_to_int[c] for c in s]
# Decoder: takes a list of integers, outputs a string
decode = lambda l: ''.join([int_to_char[i] for i in l])

# Encode the entire dataset and store in a PyTorch tensor
data = torch.tensor(encode(text), dtype=torch.long)
print(f"Dataset converted to tensor of shape {data.shape}")

# Train / Validation Split (90% training, 10% validation)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# ==========================================
# 3. DATA BATCHING UTILITY
# ==========================================
def get_batch(split):
    """
    Generate a small batch of inputs (x) and targets (y).
    Each batch item consists of a sequence of tokens of length block_size.
    Targets are shifted by 1 position (predicting the next token).
    """
    data_split = train_data if split == 'train' else val_data
    # Pick random starting indices in the dataset
    # We subtract block_size to avoid index out of bounds when grabbing target (offset + 1)
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    
    # Extract inputs (x) and targets (y)
    x = torch.stack([data_split[i:i+block_size] for i in ix])
    y = torch.stack([data_split[i+1:i+block_size+1] for i in ix])
    
    # Move tensors to active device (CPU or GPU)
    x, y = x.to(device), y.to(device)
    return x, y

# ==========================================
# 4. LOSS ESTIMATION UTILITY
# ==========================================
@torch.no_grad()
def estimate_loss(model):
    """
    Evaluate the model's loss on both training and validation splits.
    We average over multiple batches to reduce noise.
    """
    out = {}
    model.eval() # Put model in evaluation mode (disables dropout, affects layernorm if needed)
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train() # Put model back in training mode
    return out

# ==========================================
# 5. INITIALIZE MODEL & OPTIMIZER
# ==========================================
print("\nInitializing model...")
model = SLM(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head, n_layer=n_layer, block_size=block_size, bias=bias)
model.to(device)

# Print parameter count
param_count = sum(p.numel() for p in model.parameters())
print(f"Model Parameters: {param_count / 1e6:.3f} Million parameters.")

# Use AdamW Optimizer (standard for LLMs)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ==========================================
# 6. TRAINING LOOP
# ==========================================
print("\nStarting training loop...")
start_time = time.time()
best_val_loss = float('inf')

for iter in range(max_iters + 1):

    # 1. Periodically evaluate loss and save checkpoints
    if iter % eval_interval == 0:
        losses = estimate_loss(model)
        time_elapsed = time.time() - start_time
        print(f"Step {iter:5d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Time: {time_elapsed:.1f}s")
        
        # Save checkpoint if it's the best validation loss seen so far
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'vocab_size': vocab_size,
                'chars': chars,
                'hyperparameters': {
                    'n_embd': n_embd,
                    'n_head': n_head,
                    'n_layer': n_layer,
                    'block_size': block_size
                }
            }
            torch.save(checkpoint, 'ckpt.pt')
            print("  ==> Saved best model checkpoint to 'ckpt.pt'")

        # Periodically generate a small text snippet from the model during training
        # This lets you see the model's English generation skills improve in real time!
        context = torch.zeros((1, 1), dtype=torch.long, device=device) # Start with a newline/zero token
        generated_text = decode(model.generate(context, max_new_tokens=150)[0].tolist())
        print("\n--- SAMPLE GENERATION FROM CURRENT MODEL STATE ---")
        print(generated_text)
        print("--------------------------------------------------\n")

    # 2. Get batch of training data
    xb, yb = get_batch('train')

    # 3. Forward pass (evaluate the loss)
    logits, loss = model(xb, yb)

    # 4. Backward pass & optimization step
    optimizer.zero_grad(set_to_none=True) # Reset gradients
    loss.backward()                      # Backpropagation
    optimizer.step()                     # Update model parameters

print(f"\nTraining completed! Total time: {time.time() - start_time:.2f} seconds.")
print("The final model is saved as 'ckpt.pt'. Run 'python generate.py' to generate custom text!")
