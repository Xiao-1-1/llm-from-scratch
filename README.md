# LLM from Scratch

This project implements a small GPT-style Large Language Model from scratch using PyTorch.

The goal is to understand how modern transformer-based language models work internally by manually implementing:
- tokenization
- causal self-attention
- transformer blocks
- autoregressive training
- text generation

## Files

- `tokenizer.py` – converts text to token IDs  
- `dataset.py` – prepares training batches  
- `attention.py` – self-attention and masking  
- `model.py` – GPT-style transformer model  
- `train.py` – training loop  
- `generate.py` – text generation  

## Training

```bash
python train.py
