"""Minimal byte-level BPE tokenizer with regex forced splits and special tokens.

Follows Karpathy's minbpe exercise progression:
  1. RegexTokenizer: train / encode / decode with a regex split pattern.
  2. Special tokens (e.g. <|endoftext|>) handled outside of BPE.
  3. GPT4Tokenizer: rebuild GPT-4's (cl100k_base) merges from tiktoken so we
     match its output exactly.
"""

from __future__ import annotations

import regex as re

GPT2_SPLIT_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
# Same string tiktoken ships for cl100k_base (GPT-4).
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)

Pair = tuple[int, int]


def get_stats(ids: list[int], counts: dict[Pair, int] | None = None) -> dict[Pair, int]:
    """Count consecutive pairs. Pass `counts` to accumulate over many chunks."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: Pair, idx: int) -> list[int]:
    """Replace every consecutive occurrence of `pair` in `ids` with `idx`."""
    newids: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


class RegexTokenizer:
    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN) -> None:
        self.pattern = pattern
        self.compiled_pattern = re.compile(pattern)
        self.merges: dict[Pair, int] = {}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self.vocab: dict[int, bytes] = self._build_vocab()

    # ---- vocab ---------------------------------------------------------
    def _build_vocab(self) -> dict[int, bytes]:
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}
        self.vocab = self._build_vocab()

    # ---- training ------------------------------------------------------
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # Split first: merges can never cross a chunk border.
        chunks = re.findall(self.compiled_pattern, text)
        ids = [list(ch.encode("utf-8")) for ch in chunks]

        merges: dict[Pair, int] = {}
        for i in range(num_merges):
            stats: dict[Pair, int] = {}
            for chunk_ids in ids:
                get_stats(chunk_ids, stats)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            merges[pair] = idx
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({stats[pair]} occurrences)")

        self.merges = merges
        self.vocab = self._build_vocab()

    # ---- hooks (GPT4Tokenizer overrides these) -------------------------
    def _to_base_ids(self, chunk_bytes: bytes) -> list[int]:
        return list(chunk_bytes)

    def _from_base_bytes(self, raw: bytes) -> bytes:
        return raw

    # ---- decode --------------------------------------------------------
    def decode(self, ids: list[int]) -> str:
        parts: list[bytes] = []
        for idx in ids:
            if idx in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
            elif idx in self.vocab:
                parts.append(self._from_base_bytes(self.vocab[idx]))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---- encode --------------------------------------------------------
    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = self._to_base_ids(chunk_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode ignoring special tokens (they are treated as plain text)."""
        ids: list[int] = []
        for chunk in re.findall(self.compiled_pattern, text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, allowed_special: str | set[str] = "none_raise") -> list[int]:
        """allowed_special: "all" | "none" | "none_raise" | set of token strings."""
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            assert all(tok not in text for tok in self.special_tokens), \
                "text contains a special token; pass allowed_special='all' or 'none'"
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special!r} not understood")

        if not special:
            return self.encode_ordinary(text)

        # Split on special tokens (capturing group keeps them), BPE only the rest.
        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        ids: list[int] = []
        for part in re.split(special_pattern, text):
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids


# ======================================================================
# GPT-4 exact replica, built from tiktoken's published ranks
# ======================================================================
def _bpe(mergeable_ranks: dict[bytes, int], token: bytes, max_rank: int) -> list[bytes]:
    """Run BPE on `token` using only merges with rank < max_rank."""
    parts = [bytes([b]) for b in token]
    while True:
        min_idx, min_rank = None, None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx, min_rank = i, rank
        if min_rank is None or min_rank >= max_rank:
            break
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts


def recover_merges(mergeable_ranks: dict[bytes, int]) -> dict[Pair, int]:
    """tiktoken stores only final tokens + ranks. Recover the (a, b) -> idx merge pairs.

    A token's merge is the two pieces you get by running BPE on it using only
    strictly lower-ranked merges.
    """
    merges: dict[Pair, int] = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        pair = tuple(_bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2
        merges[(mergeable_ranks[pair[0]], mergeable_ranks[pair[1]])] = rank
    return merges


class GPT4Tokenizer(RegexTokenizer):
    """Reproduces tiktoken's cl100k_base output using our own encode/decode code."""

    def __init__(self) -> None:
        import tiktoken  # local import: only this class needs it

        enc = tiktoken.get_encoding("cl100k_base")
        mergeable_ranks = enc._mergeable_ranks
        super().__init__(pattern=GPT4_SPLIT_PATTERN)
        self.merges = recover_merges(mergeable_ranks)
        # GPT-4 permutes the 256 raw byte values (single-byte tokens do not have ids 0..255).
        self.byte_shuffle = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}
        self.vocab = self._build_vocab()
        self.register_special_tokens(dict(enc._special_tokens))

    def _to_base_ids(self, chunk_bytes: bytes) -> list[int]:
        return [self.byte_shuffle[b] for b in chunk_bytes]

    def _from_base_bytes(self, raw: bytes) -> bytes:
        return bytes(self.inverse_byte_shuffle[b] for b in raw)
