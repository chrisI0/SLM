import os
import torch
from model import SLM

def main():
    # Check for the Colab optimized checkpoint first, then fallback to local checkpoint
    checkpoint_path = 'colab_slm_vectored_ckpt.pt'
    if not os.path.exists(checkpoint_path):
        checkpoint_path = 'ckpt.pt'

    if not os.path.exists(checkpoint_path):
        print("Error: No checkpoint file found.")
        print("Please download 'colab_slm_vectored_ckpt.pt' or run 'python train.py' to generate 'ckpt.pt'.")
        return

    print(f"Loading checkpoint from '{checkpoint_path}'...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract metadata and vocabulary
    chars = checkpoint['chars']
    vocab_size = checkpoint['vocab_size']
    hp = checkpoint['hyperparameters']
    
    char_to_int = { ch:i for i,ch in enumerate(chars) }
    int_to_char = { i:ch for i,ch in enumerate(chars) }
    encode = lambda s: [char_to_int[c] for c in s if c in char_to_int]
    decode = lambda l: ''.join([int_to_char[i] for i in l])
    
    print(f"Loaded configuration: n_embd={hp['n_embd']}, n_head={hp['n_head']}, n_layer={hp['n_layer']}, block_size={hp['block_size']}")
    print(f"Vocabulary Size: {vocab_size}")
    
    # Reconstruct the model architecture
    model = SLM(
        vocab_size=vocab_size, 
        n_embd=hp['n_embd'], 
        n_head=hp['n_head'], 
        n_layer=hp['n_layer'], 
        block_size=hp['block_size']
    )
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("Model successfully loaded and placed on device:", device.upper())
    
    print("\n" + "="*50)
    print("      SLM Text Generator (Decoder-Only Transformer)")
    print("="*50)
    print("Type a prompt below to start generating text.")
    print("Or press Enter with empty input to start from a blank/newline.")
    print("Type 'exit' or 'quit' to stop.")
    print("="*50)
    
    while True:
        try:
            prompt = input("\nEnter prompt: ")
            if prompt.lower() in ['exit', 'quit']:
                break
                
            # If prompt is empty, start with a newline (index 0 usually or a space)
            if len(prompt) == 0:
                context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
            else:
                encoded = encode(prompt)
                if not encoded:
                    print("Warning: All characters in your prompt are unknown to the vocabulary.")
                    context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
                else:
                    context_idx = torch.tensor([encoded], dtype=torch.long, device=device)
            
            # Parameters for generation
            num_tokens = input("Tokens to generate (default 200): ")
            num_tokens = int(num_tokens) if num_tokens.strip().isdigit() else 200
            
            temp = input("Temperature (default 0.8; higher = more random, lower = more creative/safe): ")
            temp = float(temp) if temp.strip().replace('.', '', 1).isdigit() else 0.8
            if temp <= 0:
                temp = 1e-5 # prevent divide by zero
                
            top_k = input("Top-k filtering (default 10, enter 'None' for no filter): ")
            if top_k.strip().lower() == 'none':
                top_k = None
            else:
                top_k = int(top_k) if top_k.strip().isdigit() else 10
            
            print("\nGenerating text...")
            print("-" * 40)
            
            # Generate and decode
            generated_ids = model.generate(context_idx, max_new_tokens=num_tokens, temperature=temp, top_k=top_k)
            # Take the first sequence in batch and decode
            output_text = decode(generated_ids[0].tolist())
            print(output_text)
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\nExiting generator.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
