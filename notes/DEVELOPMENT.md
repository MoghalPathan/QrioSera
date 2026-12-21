# Qriosera - Devlopement Document

Version 0.1

## 1. OVERVIEW
Qriosera is a small GPT-style language model built from scratch to learn how LLMs work. It is trained on short stories and runs on a free Colab T4 GPU.

## 2. Objectives
- Write a tokenizer, transformr and training loop byhand in PyTorch
- train a model of about 10M parameters
- Later: fine-tune a small open model, then deploy it with FastAPI

## 3. Architecture
GPT-style decoder-only transformer. 8 layers, 8 heads, width 512, context 256
tokens, vocab 8000, 29,430,784 parameters. Pre-LayerNorm blocks (causal
self-attention + MLP), learned position embeddings, tied input and output
embeddings.

## 4. Technology Stack
Python, PyTorch, Hugging Face tokenizers and datasets, VS Code , Github, Google Colab (T4 GPU)

## 5. Dataset and Training
Dataset: TinyStories (200,000 train stories, 5,000 validation), byte-level BPE
tokenizer (vocab 8000) trained on 50,000 stories. Stored as uint16 arrays
(train 44.3M tokens, val 0.98M tokens).
Training: AdamW (lr 6e-4 to 6e-5, cosine decay, 200 warmup steps, weight decay
0.1), batch 64, context 256, fp16, gradient clipping 1.0, 5000 iterations.

## 6. Experiments and Results
Run 1 (Colab T4, about 11 minutes): loss 9.07 at start, train 1.86 and val 1.94
at the end, gap about 0.08 (no overfitting). Best checkpoint: iteration 4750.
Sample: coherent short story with correct grammar. Weakness: characters appear
without introduction and sentences can break near the end.

Sampling test (prompt "One day, a little girl named Mia"): temperature 0.5 gives
clean, safe text; 0.8 is balanced but starts repeating objects and drifts names
over 200 tokens; 1.2 is creative but breaks logic. Limits at 10M parameters:
weak long-range consistency (names, objects).

Run 2 (30M model, 500,000 stories = 110.7M train tokens, Colab T4, 5000
iterations, about 0.29 s per step): val loss 1.78 (train 1.72), best 1.7746
at iteration 4750, against 1.94 for the 10M model. Gap between train and val
about 0.06. Training resumed correctly from last.pt after a Colab disconnect.

Sample (30M, temperature 0.8): clear story structure (problem, helper, ending),
stops with <eos>. Remaining weaknesses: small logic slips and repeated nouns.

## 7. Problems and Solutions
| Problem | Solution |
|---|---|
| specuial_tokens error in tokenizer.py | Typo, fixed to special_tokens |
| SyntaxError in train.py (makedirs) | Bracket moved after exist_ok=True |
| abspath error in train.py | Typo fixed |
| vocab_size error in model.py | Typo fixed |
| autocast error in train.py | Typo fixed |
| train directory error in train.py | Typo fixed |
| Attention missing forward | Typo forword, fixed to forward |
| torch has no attribute lomg in generate.py | Typo, fixed to long |
| args.max_new_tokens error in generate.py | Typo fixed |
| unrecognized argument --temperature in generate.py | Typo temprature, fixed to temperature |
| Page failed on the server: file not found | Folder name typed as STATIC; Linux is case-sensitive, Windows is not. Fixed to static |
| Container could not find uvicorn | Typo in Dockerfile PATH (.local.bin instead of .local/bin) |
| torch install failed in Docker build | Pip index changed; upgraded pip and pinned the CPU wheel |

## 8. Development Log
| Date | What was done | Status |
|---|---|---|
| Dec 09 | Colab T4 GPU checked | Done |
| Dec 09 | GitHub repo and folder structure created | Done |
| Dec 09 | tokenizer.py written | Done |
| Dec 10 | tokenizer.py done, project pushed to GitHub | Done |
| Dec 10 | data.py written(TinyStories, train.bin and val.bin, get_batch) | In progress |
| Dec 14 | data.py done| Done |
| Dec 14 | model.py written (GPT, 4 layers, about 10M params) | In progress |
| Dec 14 | model.py done| Done |
| Dec 14 | train.py written (AdamW, cosine LR, fp16, checkpoints) | In progress |
| Dec 14 | train.py done | Done |
| Dec 14 | generate.py written (temperature and top-k sampling) | In progress |
| Dec 14 | generate.py done | Done |
| Dec 14 | All 5 code files pushed, ready for first Colab run | Done |
| Dec 14 | data.py, model.py, train.py, generate.py written | Done |
| Dec 14 | Colab setup, data prepared (44.3M train tokens) | Done |
| Dec 14 | Fixed 9 typos across tokenizer, model, train and generate | Done |
| Dec 14 | First training run finished, val loss 1.94 | Done |
| Dec 14 | First story generated | Done |
| Dec 14 | Sampling tests at 3 temperatures | Done |
| Dec 14 | Scaled model to 8 layers, width 512 (29.4M parameters), data to 500k stories | Done |
| Dec 14 | Second training run finished, val loss 1.78 | Done |
| Dec 14 | 30M model samples checked, better structure than 10M | Done |
| Dec 14 | Exported lean weights (113 MB), deployment started | Done |
| Dec 14 | serve/app.py written (FastAPI: /generate, /health) | In progress |
| Dec 15 | serve/static/index.html written (web page) | In progress |
| Dec 15 | Server and web page tested locally, working | Done |
| Dec 15 | Model published om Hugging Face (qioSera-1, public) | Done |
| Dec 15 | space/ folder written (DockerFile, requirements, README) | In progress |
| Dec 16 | EC2 server qriosera-server launched, Docker installed | Done |
| Dec 16 | Container running on the server, health check and story test passed | Done |
| Dec 21 | DuckDNS auto update (cron), Caddy HTTPS | Done |
| Dec 21 | QrioSera live at https://qriosera.duckdns.org | Done |
| Dec 21 | Model card and tokenizer uploaded to Hugging Face | Done |


## 9. Future Improvements
- Stage 2: fine-tuning
- Stage 3: deployment and evaluation