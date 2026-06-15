import os
import time
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
from model import SLM

# ==========================================
# 1. INITIALIZE FASTAPI & STATE MANAGEMENT
# ==========================================
app = FastAPI(
    title="SLM Text Generator Playground",
    description="A web interface for prompting custom trained educational Small Language Models."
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
print(f"Web server active. Target device: {device.upper()}")

class ModelState:
    """
    Manages loading and swapping of SLM model checkpoints.
    """
    def __init__(self):
        self.model: Optional[SLM] = None
        self.vocab_size: int = 0
        self.chars: List[str] = []
        self.hp: dict = {}
        self.char_to_int: dict = {}
        self.int_to_char: dict = {}
        self.param_count: int = 0
        self.active_filename: str = ""

    def encode(self, s: str) -> List[int]:
        return [self.char_to_int[c] for c in s if c in self.char_to_int]

    def decode(self, l: List[int]) -> str:
        return "".join([self.int_to_char[i] for i in l])

    def load_checkpoint(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint file '{filepath}' not found.")
        
        print(f"Loading model checkpoint: {filepath}...")
        checkpoint = torch.load(filepath, map_location=device)
        
        self.chars = checkpoint["chars"]
        self.vocab_size = checkpoint["vocab_size"]
        self.hp = checkpoint["hyperparameters"]

        self.char_to_int = {ch: i for i, ch in enumerate(self.chars)}
        self.int_to_char = {i: ch for i, ch in enumerate(self.chars)}

        # Reconstruct model architecture dynamically based on checkpoint hyperparameters
        new_model = SLM(
            vocab_size=self.vocab_size,
            n_embd=self.hp["n_embd"],
            n_head=self.hp["n_head"],
            n_layer=self.hp["n_layer"],
            block_size=self.hp["block_size"]
        )
        new_model.load_state_dict(checkpoint["model_state_dict"])
        new_model.to(device)
        new_model.eval()

        self.model = new_model
        self.param_count = sum(p.numel() for p in new_model.parameters())
        self.active_filename = os.path.basename(filepath)
        print(f"Model successfully loaded! Parameter count: {self.param_count / 1e6:.2f}M")

state = ModelState()

# Default loading sequence
default_checkpoint = None
for name in ["colab_slm_vectored_ckpt.pt", "ckpt.pt"]:
    if os.path.exists(name):
        default_checkpoint = name
        break

if default_checkpoint:
    try:
        state.load_checkpoint(default_checkpoint)
    except Exception as e:
        print(f"Failed to load default checkpoint '{default_checkpoint}': {e}")
else:
    print("WARNING: No model checkpoint found. Server started in unloaded state.")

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
    filename: str

class GenerationResponse(BaseModel):
    generated_text: str
    time_taken_seconds: float
    tokens_per_second: float
    num_tokens: int
    model_info: ModelInfo

class SelectModelRequest(BaseModel):
    filename: str

# ==========================================
# 3. ROUTE HANDLERS
# ==========================================
@app.get("/api/models")
async def list_models():
    """
    List all model checkpoints (.pt) available in the project directory.
    """
    files = [f for f in os.listdir(".") if f.endswith(".pt") and os.path.isfile(f)]
    return {
        "models": files,
        "active_model": state.active_filename if state.model else None
    }

@app.post("/api/select-model")
async def select_model(request: SelectModelRequest):
    """
    Dynamically swap the currently loaded model checkpoint.
    """
    filename = request.filename
    # Prevent path traversal
    filename = os.path.basename(filename)
    if not filename.endswith(".pt") or not os.path.exists(filename):
        raise HTTPException(status_code=400, detail="Invalid model filename or file does not exist.")
    
    try:
        state.load_checkpoint(filename)
        return {
            "status": "success",
            "message": f"Successfully loaded model: {filename}",
            "model_info": {
                "parameter_count_million": round(state.param_count / 1e6, 2),
                "n_embd": state.hp["n_embd"],
                "n_head": state.hp["n_head"],
                "n_layer": state.hp["n_layer"],
                "block_size": state.hp["block_size"],
                "vocab_size": state.vocab_size,
                "device": device.upper(),
                "filename": state.active_filename
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

@app.post("/api/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    if not state.model:
        raise HTTPException(status_code=400, detail="No model checkpoint loaded. Please place a checkpoint in the folder and select it.")
    
    try:
        start_time = time.perf_counter()
        
        # 1. Encode prompt
        prompt_str = request.prompt
        if len(prompt_str) == 0:
            context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        else:
            encoded = state.encode(prompt_str)
            if not encoded:
                context_idx = torch.zeros((1, 1), dtype=torch.long, device=device)
            else:
                context_idx = torch.tensor([encoded], dtype=torch.long, device=device)

        # 2. Run inference
        with torch.no_grad():
            generated_ids = state.model.generate(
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
        prompt_len = context_idx.shape[1]
        new_tokens_count = len(output_tokens) - prompt_len
        tokens_per_sec = new_tokens_count / duration if duration > 0 else 0
        
        generated_text = state.decode(output_tokens)
        
        model_info = ModelInfo(
            parameter_count_million=round(state.param_count / 1e6, 2),
            n_embd=state.hp["n_embd"],
            n_head=state.hp["n_head"],
            n_layer=state.hp["n_layer"],
            block_size=state.hp["block_size"],
            vocab_size=state.vocab_size,
            device=device.upper(),
            filename=state.active_filename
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
    if not state.model:
        raise HTTPException(status_code=404, detail="No model loaded.")
    return ModelInfo(
        parameter_count_million=round(state.param_count / 1e6, 2),
        n_embd=state.hp["n_embd"],
        n_head=state.hp["n_head"],
        n_layer=state.hp["n_layer"],
        block_size=state.hp["block_size"],
        vocab_size=state.vocab_size,
        device=device.upper(),
        filename=state.active_filename
    )

@app.get("/", response_class=FileResponse)
async def serve_index():
    index_path = os.path.join("templates", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend templates/index.html not found.")
    return FileResponse(index_path)

if __name__ == "__main__":
    import uvicorn
    print("Starting Uvicorn web server at http://127.0.0.1:8000")
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
