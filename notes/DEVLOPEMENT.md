# Qriosera - Devlopement Document

Version 0.1

## 1. OVERVIEW
Qriosera is a small GPT-style language model built from scratch to learn how LLMs work. It is trained on short stories and runs on a free Colab T4 GPU.

## 2. Objectives
- Wrte a tokennizer, transformr and training loop byhand in PyTorch
- train a model of about 10M parameters
- Later: fine-tune a small open model, then deploy it with FastAPI

## 3. Architecture
GPT-style decoder-only transformer. 4 layers, 6 heads, width 384, context 256 tokens, vocab 8000, about 10M parameters.
Pre_LayerNorm blocks
(casual self-attention + MLP), learned position embeddings, tied input and output embeddings.

## 4. Technology Stack
Python. PuTorch, Hugging Face tokenizers and datasets, VS Code , Github, Google Colab (T4 GPU)

## 5. Dataset and Training
Dataset: TinyStories (200,000 train stories, 5,000 validation), tokenized with a byte-level BPE tokenizer (vocab 8000) trained on 50,000 stories. Stored as uint16 arrays in data/train.bin and data/val.bin.
Training: AdamW (lr 6e-4 6e-5, cosine decay, 200 warmup steps, weight decay 0.1), batch 64, context 256, fp16 mixed precision, gradient clipping 1.0, 5000 iterations. Checkpoints: last.pt (resume) and best.pt (lowest val loss)

## 6. Experiments and Results
To fill after the first training run.

## 7. Problems and Solutions
| Problem | Solution |
|---|---|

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
| Dec 14 | generate.py written (temprature and top-k sampling) | In progress |

| Dec 14 | generate.py done | Done |
| Dec 14 | All 5 code files pushed, ready for first Colab run | Done |

## 9. Future Improvements
- Stage 2: fine-tuning
- Stage 3: deployment and evaluation