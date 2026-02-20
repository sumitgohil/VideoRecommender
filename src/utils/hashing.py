"""Deterministic hashing helpers for stable feature indexing."""
import hashlib


def stable_index(key: str, size: int) -> int:
    """
    Map a string key to a deterministic index in [0, size).

    Python's built-in hash() is salted per process, which breaks reproducibility
    for embeddings/features that rely on hashed positions.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % size
