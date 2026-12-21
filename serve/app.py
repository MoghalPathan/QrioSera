import os 
import threading
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field

from qriosera.generate import generate
from qriosera.model import GPT, GPTConfig
from qriosera.tokenizer import load_tokenizer

BASE = Path(__file__).resolve().parent
MODEL_REPO = os.environ.get("MODEL_REPO", "MoghalPathan/QrioSera-1")
MODEL_FILE = "qriosera_30m.pt"
MODEL_PATH = os.environ.get("MODEL_PATH", "checkpoints/qriosera_30m.pt")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
TOK_DIR = os.environ.get("TOK_DIR", "tokenizer")

device = "cpu"
ckpt =torch.load(MODEL_PATH, map_location=device)
cfg = GPTConfig(**ckpt["config"])
model = GPT(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

tok = load_tokenizer(TOK_DIR)
eos_id = tok.token_to_id("<eos>")
lock = threading.Lock()

app = FastAPI(title="QrioSera")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=200, ge=1, le=300)
    temperature: float = Field(default=0.8, ge=0.1, le=1.5)
    top_k: int = Field(default=40, ge=1, le=200)


@app.get("/")
def home():
    return FileResponse(BASE /  "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "parameters": model.num_params()}


@app.post("/generate")
def generate_text(req: GenerateRequest):
    ids = tok.encode(req.prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with lock:
        out = generate(
            model, idx, req.max_new_tokens, eos_id,
            temperature=req.temperature, top_k=req.top_k,
        )
    new_ids = out[0].tolist()[len(ids):]
    if eos_id in new_ids:
        new_ids = new_ids[:new_ids.index(eos_id)]
    text = tok.decode(ids + new_ids)
    return {"text": text, "tokens": len(new_ids)}