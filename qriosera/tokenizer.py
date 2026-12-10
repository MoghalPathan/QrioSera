import os
from tokenizers import ByteLevelBPETokenizer

def train_tokenizer(text_iterator, save_dir, vocab_size=8000):
    os.makedirs(save_dir, exist_ok=True)
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(
        text_iterator,
        vocab_size=vocab_size,
        min_frequency=2,
        specuial_tokens=["<pad>", "<eos>"],
    )
    tok.save_model(save_dir)


def load_tokenizer(save_dir):
    return ByteLevelBPETokenizer(
        os.path.join(save_dir, "vocab.json"),
        os.path.join(save_dir, "merges.txt"),
    )  