# QrioSera

QrioSera is a 29.4M-parameter GPT-style language model written and trained from scratch in PyTorch. It generates short children's stories — a focused from-scratch build, not a general-purpose chat assistant.

[![QrioSera Platform landing page](docs/platform.webp)](https://qriosera.duckdns.org)

- **Live platform:** [qriosera.duckdns.org](https://qriosera.duckdns.org) — API keys, playground, usage logs, docs and a public HTTP API
- **Platform repo:** [MoghalPathan/host](https://github.com/MoghalPathan/host) (Next.js + libSQL)
- **Weights:** [MoghalPathan/QrioSera-1](https://huggingface.co/MoghalPathan/QrioSera-1) on Hugging Face
- **Portfolio case study:** [navedkorabu.vercel.app/projects/qriosera](https://navedkorabu.vercel.app/projects/qriosera)

QrioSera-1 uses 8 layers, 8 attention heads, width 512, a 256-token context and an 8,000-token byte-level BPE vocabulary. The live demo runs through the developer platform in [`host`](https://github.com/MoghalPathan/host), which proxies generations to the FastAPI inference server in `serve/`.

## Screenshots

**Live demo — the real QrioSera-1 generating a story, no sign-up needed:**

[![QrioSera-1 live demo generating a story](docs/live-demo.webp)](https://qriosera.duckdns.org)

| Model & training page | Mission Control |
| --- | --- |
| [![Model and training repository page](docs/model.webp)](https://qriosera.duckdns.org/model) | [![Mission Control status board](docs/status.webp)](https://qriosera.duckdns.org/status) |
| Live repository stats, architecture and inference server health at [`/model`](https://qriosera.duckdns.org/model) | Live service checks, aggregate usage and published limits at [`/status`](https://qriosera.duckdns.org/status) |

## Results

| Model | Layers | Width | Parameters | Training stories | Validation loss |
|---|---:|---:|---:|---:|---:|
| 10M | 4 | 384 | 10.3M | 200,000 | 1.94 |
| 30M (QrioSera-1) | 8 | 512 | 29.4M | 500,000 | 1.78 |

Both models were trained for 5,000 steps on a Colab T4 GPU. The 30M run took
about 30 minutes. QrioSera-1 uses 8 attention heads and a 256-token context.

## Features

- Byte-level BPE tokenizer with an 8,000-token vocabulary
- Handwritten decoder-only transformer with causal self-attention
- Training with AdamW, cosine learning-rate decay, mixed precision, and resumable checkpoints
- Text generation with temperature and top-k sampling
- FastAPI server with `/health` and `/generate` endpoints

## Project layout

```text
qriosera/   Tokenizer, data preparation, model, and generation
scripts/    Training script
serve/      FastAPI server and static web assets
space/      Docker configuration for deployment
notes/      Development notes
docs/       Screenshots
```

## Setup

Python 3.10 or later is recommended. From the repository root, install the
dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

## Prepare training data

Download and prepare TinyStories data and train the tokenizer:

```bash
python -m qriosera.data
```

This creates `data/train.bin`, `data/val.bin`, and tokenizer files under
`tokenizer/`. The data is downloaded from Hugging Face, so this step requires
an internet connection and can take time.

## Train

Training runs on a GPU when CUDA is available; otherwise it runs on CPU and
will be much slower. Checkpoints are written to `checkpoints/`.

```bash
python scripts/train.py --out checkpoints --max_iters 5000
```

## Generate a story

After training, generate text from the best checkpoint:

```bash
python -m qriosera.generate \
  --ckpt checkpoints/best.pt \
  --prompt "Once upon a time"
```

## Run the API server

Start the server from the repository root:

```bash
uvicorn serve.app:app --host 127.0.0.1 --port 8000
```

If `checkpoints/qriosera_30m.pt` is not present, the server downloads the
pretrained weights from the Hugging Face repository on startup. Check the
server health:

```bash
curl http://127.0.0.1:8000/health
```

Generate a story with the API:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Once upon a time","max_new_tokens":120}'
```

## Limitations

QrioSera is trained for simple children's stories. It can produce grammatical
sentences, but may repeat words, confuse names, or lose track of a story's
logic. It is not a chat assistant.

## Dataset and license

The model was trained on [TinyStories](https://arxiv.org/abs/2305.07759)
(Eldan and Li, 2023). This project is licensed under the Apache License 2.0;
see [LICENSE](LICENSE).
