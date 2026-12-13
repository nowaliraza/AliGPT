import json
import os
import re
import time
from collections import Counter

CHUNK_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def get_stats(word_freqs):
    counts = {}
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            counts[pair] = counts.get(pair, 0) + freq
    return counts


def merge(ids, pair, new_id):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return tuple(new_ids)


class BPETokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        self._build_vocab()

    def _build_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.inverse_special_tokens = {
            token_id: token for token, token_id in self.special_tokens.items()
        }

    def train(self, text, vocab_size, special_tokens=None, verbose=True):
        special_tokens = special_tokens or []
        num_merges = vocab_size - 256 - len(special_tokens)
        assert num_merges >= 0, "vocab_size must be at least 256 + len(special_tokens)"

        start_time = time.time()

        if special_tokens:
            special_pattern = "|".join(re.escape(t) for t in special_tokens)
            segments = re.split(special_pattern, text)
        else:
            segments = [text]

        chunk_counts = Counter()
        for segment in segments:
            chunk_counts.update(CHUNK_PATTERN.findall(segment))

        word_freqs = {
            tuple(chunk.encode("utf-8")): freq
            for chunk, freq in chunk_counts.items()
        }

        original_tokens = sum(len(word) * freq for word, freq in word_freqs.items())
        if verbose:
            print(f"Loaded {len(text):,} chars -> {len(word_freqs):,} unique chunks in {time.time() - start_time:.2f}s")

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        train_start = time.time()
        for i in range(num_merges):
            counts = get_stats(word_freqs)
            if not counts:
                break
            top_pair = max(counts, key=counts.get)
            if counts[top_pair] < 2:
                break

            new_id = 256 + i
            a, b = top_pair

            new_word_freqs = {}
            for word, freq in word_freqs.items():
                if len(word) >= 2 and a in word and b in word:
                    word = merge(word, top_pair, new_id)
                new_word_freqs[word] = freq
            word_freqs = new_word_freqs

            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            if verbose and (i < 10 or (i + 1) % 500 == 0 or i == num_merges - 1):
                print(f"merge {i + 1}/{num_merges}: {top_pair} -> {new_id} ({self.vocab[new_id]!r}) had {counts[top_pair]:,} occurrences")

        next_id = 256 + len(self.merges)
        self.special_tokens = {token: next_id + idx for idx, token in enumerate(special_tokens)}
        self._build_vocab()

        if verbose:
            compressed_tokens = sum(len(word) * freq for word, freq in word_freqs.items())
            print(f"\nTrained {len(self.merges)} merges in {time.time() - train_start:.2f}s (total {time.time() - start_time:.2f}s)")
            print(f"Original tokens:   {original_tokens:,}")
            print(f"Compressed tokens: {compressed_tokens:,}")
            print(f"Compression ratio: {original_tokens / compressed_tokens:.2f}x")
            print(f"Total vocab size:  {len(self.vocab) + len(self.special_tokens)}")

    def _encode_chunk(self, chunk_bytes):
        ids = tuple(chunk_bytes)
        while len(ids) >= 2:
            pairs = {(ids[i], ids[i + 1]) for i in range(len(ids) - 1)}
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = merge(ids, best_pair, self.merges[best_pair])
        return list(ids)

    def encode(self, text):
        if not text:
            return []

        if self.special_tokens:
            special_pattern = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
            parts = re.split(special_pattern, text)
        else:
            parts = [text]

        token_ids = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                token_ids.append(self.special_tokens[part])
            else:
                for chunk in CHUNK_PATTERN.findall(part):
                    token_ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return token_ids

    def decode(self, ids):
        byte_chunks = []
        for token_id in ids:
            if token_id in self.inverse_special_tokens:
                byte_chunks.append(self.inverse_special_tokens[token_id].encode("utf-8"))
            else:
                byte_chunks.append(self.vocab[token_id])
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def save(self, path):
        data = {
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.merges = {(a, b): new_id for a, b, new_id in data["merges"]}
        self.special_tokens = data["special_tokens"]
        self._build_vocab()


if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    dataset_path = os.path.join(base_dir, "dataset", "TinyStoriesV2-GPT4-valid.txt")
    model_path = os.path.join(base_dir, "tokenizer.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        text = f.read()

    tok = BPETokenizer()
    tok.train(text, vocab_size=4096, special_tokens=["<|endoftext|>"])
    tok.save(model_path)
    print(f"Saved tokenizer to {model_path}")

    loaded = BPETokenizer()
    loaded.load(model_path)

    test_samples = [
        "Once upon a time, there was a little boy named Tom.",
        "I ate a sweet fruit.",
        "AliGPT 2027 🚀 — unbelievable subwords!",
        "Story one.<|endoftext|>Story two.",
        "",
        "a",
        text[:2000],
    ]

    print("\n--- Encode / Decode Verification ---")
    for sample in test_samples:
        encoded = loaded.encode(sample)
        decoded = loaded.decode(encoded)
        assert decoded == sample, f"Mismatch!\nExpected: {sample!r}\nGot:      {decoded!r}"

    demo = "AliGPT 2027 🚀 — Once upon a time, a sweet fruit.<|endoftext|>"
    demo_ids = loaded.encode(demo)
    demo_pieces = [loaded.decode([i]) for i in demo_ids]
    print(f"Sample text:   {demo!r}")
    print(f"Token IDs:     {demo_ids}")
    print(f"Token pieces:  {demo_pieces}")
    print("All round-trip encode/decode checks passed!")



