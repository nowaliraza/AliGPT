# ALIGPT

Building a GPT-style Large Language Model from scratch — starting with a pure-Python Byte-Level BPE tokenizer.

## Project Structure

```text
.
├── AliGPT/
│   ├── tokenizer.py        # Byte-Level BPE tokenizer (train, encode, decode, save, load)
│   ├── tokenizer.json      # Pre-trained 4,096-token vocab on TinyStoriesV2-GPT4-valid
│   └── dataset/            # Ignored by git (place TinyStories dataset here)
├── LICENSE
└── README.md
```

## Byte-Level BPE Tokenizer

[`AliGPT/tokenizer.py`](AliGPT/tokenizer.py) implements a GPT-2-style Byte-Level BPE tokenizer using only the Python standard library (zero external dependencies):

- **Byte-level base (`0–255`):** encodes any UTF-8 text (including unseen words and emojis) with zero `<UNK>` tokens.
- **Regex pre-tokenization:** splits words, contractions, numbers, punctuation, and whitespace so merges never cross word boundaries.
- **Fast chunk-weighted training:** deduplicates unique chunks with `Counter` to train on the full 22.5 MB TinyStories validation split in seconds.
- **Special tokens:** supports reserved tokens like `<|endoftext|>` excluded from BPE merges.
- **JSON save/load:** persists `merges` and `special_tokens` and deterministically rebuilds `vocab`.

### Quick Usage (Pre-trained Tokenizer)

```python
from AliGPT.tokenizer import BPETokenizer

tok = BPETokenizer()
tok.load("AliGPT/tokenizer.json")

ids = tok.encode("Once upon a time, a sweet fruit.<|endoftext|>")
print(ids)
print(tok.decode(ids))
```

### Training From Scratch

1. Download `TinyStoriesV2-GPT4-valid.txt` from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and place it at:
   ```text
   AliGPT/dataset/TinyStoriesV2-GPT4-valid.txt
   ```
2. Run:
   ```bash
   python3 AliGPT/tokenizer.py
   ```

## License

MIT — see [LICENSE](LICENSE).
