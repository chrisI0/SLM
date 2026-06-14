import os
import time
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from model import SLM

# ==========================================
# 1. INITIALIZE FASTAPI & LOAD MODEL
# ==========================================
app = FastAPI(
    title="SLM Text Generator Playground",
    description="A web interface for prompting a custom trained educational Small Language Model."
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Web server loading model on device: {device.upper()}")

checkpoint_path = "ckpt.pt"
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(
        f"Checkpoint file '{checkpoint_path}' not found. "
        f"Please ensure you have trained the model or downloaded the Colab checkpoint."
    )

# Load checkpoint
checkpoint = torch.load(checkpoint_path, map_location=device)
chars = checkpoint["chars"]
vocab_size = checkpoint["vocab_size"]
hp = checkpoint["hyperparameters"]

char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [char_to_int[c] for c in s if c in char_to_int]
decode = lambda l: "".join([int_to_char[i] for i in l])

# Reconstruct the model
model = SLM(
    vocab_size=vocab_size,
    n_embd=hp["n_embd"],
    n_head=hp["n_head"],
    n_layer=hp["n_layer"],
    block_size=hp["block_size"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Calculate parameter count
param_count = sum(p.numel() for p in model.parameters())

print(f"Model successfully loaded! Params: {param_count / 1e6:.2f}M")

# ==========================================
# 2. API REQUEST & RESPONSE MODELS
# ==========================================
class GenerationRequest(BaseModel):
    prompt: str = Field(default="", description="The text prompt to start generation with.")
    max_new_tokens: int = Field(default=200, ge=10, le=1000, description="Number of tokens to generate.")
    temperature: float = Field(default=0.8, ge=0.01, le=2.0, description="Controls randomness. Lower is more predictable.")
    top_k: Optional[int] = Field(default=10, ge=1, le=100, description="Only select from top K candidates. None for no filter.")

class ModelInfo(BaseModel):
    parameter_count_million: float
    n_embd: int
    n_head: int
    n_layer: int
    block_size: int
    vocab_size: int
    device: str

class GenerationResponse(BaseModel):
    generated_text: str
    time_taken_seconds: float
    tokens_per_second: float
    num_tokens: int
    model_info: ModelInfo

# ==========================================
# 3. ROUTE HANDLERS
# ==========================================
@app.post("/api/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    try:
        start_time = time.perf_counter()
        
        # 1. Encode prompt
        prompt_str = request.prompt
        if len(prompt_str) == 0:
            # Start with a newline index (typically 0 in our Shakespeare vocab)
            context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        else:
            encoded = encode(prompt_str)
            if not encoded:
                # Fallback to zero if none of the characters are in vocab
                context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
            else:
                context_idx = torch.tensor([encoded], dtype=torch.long, device=device)

        # 2. Run inference
        with torch.no_grad():
            generated_ids = model.generate(
                context_idx,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k
            )
        
        # 3. Calculate metrics
        end_time = time.perf_counter()
        duration = end_time - start_time
        
        # Decode results
        output_tokens = generated_ids[0].tolist()
        # The number of *newly* generated tokens is the length of output minus prompt length
        prompt_len = context_idx.shape[1]
        new_tokens_count = len(output_tokens) - prompt_len
        tokens_per_sec = new_tokens_count / duration if duration > 0 else 0
        
        generated_text = decode(output_tokens)
        
        model_info = ModelInfo(
            parameter_count_million=round(param_count / 1e6, 2),
            n_embd=hp["n_embd"],
            n_head=hp["n_head"],
            n_layer=hp["n_layer"],
            block_size=hp["block_size"],
            vocab_size=vocab_size,
            device=device.upper()
        )
        
        return GenerationResponse(
            generated_text=generated_text,
            time_taken_seconds=round(duration, 3),
            tokens_per_second=round(tokens_per_sec, 2),
            num_tokens=new_tokens_count,
            model_info=model_info
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/api/model-info", response_model=ModelInfo)
async def get_model_info():
    return ModelInfo(
        parameter_count_million=round(param_count / 1e6, 2),
        n_embd=hp["n_embd"],
        n_head=hp["n_head"],
        n_layer=hp["n_layer"],
        block_size=hp["block_size"],
        vocab_size=vocab_size,
        device=device.upper()
    )

@app.get("/", response_class=FileResponse)
async def serve_index():
    # Serve index.html from the templates folder
    index_path = os.path.join("templates", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend templates/index.html not found.")
    return FileResponse(index_path)

if __name__ == "__main__":
    import uvicorn
    # Start the server on port 8000
    print("Starting Uvicorn web server at http://127.0.0.1:8000")
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
