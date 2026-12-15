# QrioSera

A small GPT-style language model written and trained from scratch in Pytorch. IT writes children's stories.

Model weights: https://huggingface.co/MoghalPathan/QrioSera-1

# Results

| Model | Layers | Width | Parameters | Training stories | Validation loss |
|---|---|---|---|---|---|
| 10M | 4 | 384 | 10.3M | 200,000 | 1.94 |
| 30M (QrioSera-1) | 8 | 512 | 29.4M | 500,000 | 1.78 |

Both were trained for 5000 steps on a free colav T4 GPU. The 30M run took about 15 minutes.

## What is inside

- Byte-level BPE tokenizer (vacabulary of 8000)
- Decoder-only transformer with casual self-attention, written by hand
- Training loop with AdamW, cosine learning rate, mixed precision and resumable checkpoints
- Sampling with temperature and top-k
- FastAPI server with a small web page

## Project structure

```
qriosera /   tokenizer, data, model, generation
scripts/     training scripts
serve/       FastAPI server and web page
space/       DockerFile and requirements for deployment
notes/       devlopement document
```

## How to run 

Install and prepare the data:

```
pip install -r requirements.txt
python -m qriosera.data
```

Train (a GPU is needed, for example a freee Colab T4):

```
python scripts/train.py --out checkpoints --max_iters 5000
```

Generate a story:

```
python -m qriosera.generate --ckpt checkpoints/best.pt --prompt "Once upon a time"
```

Run the web page (needs `pip install fastapi uvicorn huggingface_hub`):

```
uvicorn serve.app:app --port 8000
```

The server downloads the weights from the Hugging Face model page if they are not found in `chekpoints/`.

##Limitations

QrioSera only knows simple children's stories. It keeps sentences correct, but over a longer story it can repeat words, mix up names and break the logic. It is a learning projrct and not a chat assistant.

## Data

trained on TinyStories (Elden and Li, 2023): https://arxiv.org/abs/2305.07759

## License

Apache License 2.0. See the LICENSE file.