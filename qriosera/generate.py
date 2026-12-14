import argparse

import torch
import torch.nn.functional as F

from qriosera.model import GPT, GPTConfig
from qriosera.tokenizer import load_tokenizer


@torch.no_grad()
def generate(model, idx, max_new_tokens, eos_id, temperature=0.8, top_k=40):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_id  = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if next_id.item() == eos_id:
            break
    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--tok", default="tokenizer")
    parser.add_argument("--prompt", default="Once uopn a time")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    tok = load_tokenizer(args.tok)
    eos_id = tok.token_to_id("<eos>")

    ids = tok.encode(args.prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = generate(
        model, idx, args.max_new_tokens, eos_id,
        temperature=args.temperature, top_k= args.top_k,
    )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()