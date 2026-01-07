import torch
import torch.nn.functional as F

from tokenizer import BPETokenizer
from model import GPT

block_size = 128
d_model = 256
n_heads = 8
n_layers = 6
temperature = 1.0
top_k = 40
device = "cuda" if torch.cuda.is_available() else "cpu"

@torch.no_grad()
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]

        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)

    return idx

def main():
    tokenizer = BPETokenizer()
    vocab_size = tokenizer.vocab_size
    model = GPT(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=block_size
    ).to(device)
    model.load_state_dict(torch.load("model.pt", map_location=device))
    model.eval()
    prompt = "once upon a time "
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    out = generate(model, idx, max_new_tokens=30)
    text = tokenizer.decode(out[0].tolist())
    print("\n--- Generated Text ---\n")
    print(text)

if __name__ == "__main__":
    main()
