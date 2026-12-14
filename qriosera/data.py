import os
import numpy as np
import torch 
from datasets import load_dataset
from tqdm import tqdm

from qriosera.tokenizer import train_tokenizer, load_tokenizer

DATA_DIR = "data"
TOK_DIR = "tokenizer"


def story_iterator(split, max_stories):
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= max_stories:
            break
        yield row["text"]


def prepare(max_train=200_000, max_val=5_000):
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(os.path.join(TOK_DIR, "vocab.jason")):
        train_tokenizer(story_iterator("train", 50_000), TOK_DIR)

    tok = load_tokenizer(TOK_DIR)
    eos_id = tok.token_to_id("<eos>")

    jobs = [("train", "train.bin", max_train),
            ("validation", "val.bin", max_val)]

    for split, name, limit in jobs:
        chunks = []
        for text in tqdm(story_iterator(split, limit), total=limit):
            ids = tok.encode(text).ids + [eos_id]
            chunks.append(np.array(ids, dtype=np.uint16))
        arr = np.concatenate(chunks)
        arr.tofile(os.path.join(DATA_DIR, name))
        print(name, len(arr), "tokens")


def get_batch(split, block_size, batch_size, device):
    path = os.path.join(DATA_DIR, f"{split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    prepare()