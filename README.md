# Character Level GPT from Scratch

An annotated PyTorch implementation of a character level language model built from scratch, progressing from a bigram baseline with single head self attention (`bigram.py`) to a full multi-head Transformer (`gpt.py`).

## Project Structure

- `bigram.py` — Annotated character level tokenizer, data loader, single head causal self attention (`Head`), `BigramLanguageModel`, training loop, and text generation.
- `gpt.py` — Full multi-layer, multi-head Transformer (`GPTLanguageModel`) with `MultiHeadAttention`, `FeedFoward`, `Block` residual connections, `LayerNorm`, and dropout.
- `input.txt` — Tiny Shakespeare dataset (40,000 lines) used for training and validation (90% train / 10% validation split).

## What's Implemented

- **Character Level Tokenization**: Builds character-to-integer (`stoi`) and integer to character (`itos`) mappings directly from `input.txt`.
- **Token & Positional Embeddings**: Embeds token identities (`vocab_size × n_embd`) and sequence positions (`block_size × n_embd`).
- **Causal Self Attention (`Head`)**: Computes scaled dot-product attention with `query`, `key`, and `value` linear projections and a lower-triangular mask (`tril`) so tokens only attend to past and current positions.
- **Training and Evaluation**: Uses `AdamW` with cross-entropy loss and periodic `estimate_loss()` evaluation across both train and validation splits.
- **Autoregressive Generation**: Samples up to `2000` new characters from the trained model via `generate()`.

## Default Hyperparameters

| Parameter | Value | Description |
| --- | --- | --- |
| `batch_size` | `32` | Independent sequences processed in parallel |
| `block_size` | `8` | Maximum context length for predictions |
| `max_iters` | `5000` | Total training iterations |
| `eval_interval` | `300` | Steps between train/val loss evaluations |
| `learning_rate` | `1e-3` | Learning rate for `AdamW` |
| `eval_iters` | `200` | Batches averaged during `estimate_loss()` |
| `n_embd` | `32` | Embedding dimension |
| `device` | `cuda` / `cpu` | Automatically uses GPU if available |

## Getting Started

### Prerequisites

- Python 3.8+
- [PyTorch](https://pytorch.org/)

```bash
pip install torch
```

### Run Training & Generation

Make sure `input.txt` is in the same directory as `bigram.py`, then run:

```bash
python bigram.py
```

The script will log training and validation loss every `300` steps and print `2000` generated characters upon completion.

To train and generate with the full multi-head Transformer model instead:

```bash
python gpt.py
```
