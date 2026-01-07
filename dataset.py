import torch
from torch.utils.data import Dataset, DataLoader

class TextDataset(Dataset):
    def __init__(self, token_ids, block_size):
        self.token_ids = token_ids
        self.block_size = block_size

    def __len__(self):
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx):
        x = torch.tensor(
            self.token_ids[idx : idx + self.block_size],
            dtype=torch.long
        )
        y = torch.tensor(
            self.token_ids[idx + 1 : idx + self.block_size + 1],
            dtype=torch.long
        )
        return x, y


def create_dataloader(token_ids, block_size, batch_size, shuffle=True):
    dataset = TextDataset(token_ids, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    from tokenizer import BPETokenizer

    tokenizer = BPETokenizer()
    text = open("data.txt", "r", encoding="utf-8").read()

    tokens = tokenizer.encode(text)

    loader = create_dataloader(
        token_ids=tokens,
        block_size=32,
        batch_size=4
    )

    for x, y in loader:
        print("X:", x.shape)
        print("Y:", y.shape)
        break
