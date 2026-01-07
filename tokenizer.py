import tiktoken

class BPETokenizer:
    def __init__(self, model_name="gpt2"):
        self.encoding = tiktoken.get_encoding(model_name)
        self.vocab_size = self.encoding.n_vocab

    def encode(self, text):
        return self.encoding.encode(text)

    def decode(self, token_ids):
        return self.encoding.decode(token_ids)

if __name__ == "__main__":
    tokenizer = BPETokenizer()
    text = "Hello, I am building an LLM from scratch!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    print("Text:", text)
    print("Tokens:", tokens)
    print("Decoded:", decoded)
