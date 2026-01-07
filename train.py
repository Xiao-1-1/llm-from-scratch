import torch
from torch.optim import AdamW
from tqdm import tqdm
#my custom imports which i made
from tokenizer import BPETokenizer
from dataset import create_dataloader
from model import GPT

batch_size = 16
block_size = 128
epochs = 5
lr = 3e-4
device = "cuda" if torch.cuda.is_available() else "cpu"
d_model = 256
n_heads = 8
n_layers = 6

def main():
    # loading text thats present in the folder...
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        text = f.read()

    #using tokenizer which is defined ofc..
    tokenizer = BPETokenizer()
    tokens = tokenizer.encode(text)
    vocab_size = tokenizer.vocab_size

    print("Total tokens:", len(tokens))
    print("Vocab size:", vocab_size)

    # dataloader to batch the dataa
    loader = create_dataloader(
        token_ids=tokens,
        block_size=block_size,
        batch_size=batch_size,
        shuffle=True
    )

    # instantiating our modellll
    model = GPT(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=block_size
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr)

    #boring part
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for x, y in loop:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1} avg loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "model.pt")
    print("Training complete. Model saved as model.pt")


if __name__ == "__main__":
    main()
