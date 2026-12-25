"""Fixed-shape offline byte patching and sequence packing."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np


VOCAB_SIZE = 259
BOS_ID = 256
EOS_ID = 257
PAD_ID = 258


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    size = len(data)
    return -sum((count / size) * np.log2(count / size) for count in counts.values())


def entropy_patch_bytes(
    data: bytes,
    max_bytes_per_patch: int,
    min_bytes_per_patch: int = 16,
) -> list[bytes]:
    """Split bytes near low-entropy boundaries while respecting a hard limit."""
    if max_bytes_per_patch < 1:
        raise ValueError("max_bytes_per_patch must be positive")
    if min_bytes_per_patch < 1 or min_bytes_per_patch > max_bytes_per_patch:
        raise ValueError("min_bytes_per_patch must be between 1 and max_bytes_per_patch")
    if not data:
        return [b""]

    patches = []
    start = 0
    total = len(data)
    while total - start > max_bytes_per_patch:
        lower = start + min(min_bytes_per_patch, max_bytes_per_patch)
        upper = start + max_bytes_per_patch
        window_start = max(start, upper - min_bytes_per_patch)
        candidates = list(range(lower, upper + 1))
        whitespace = [
            index
            for index in candidates
            if data[index - 1 : index] in (b"\n", b" ", b"\t", b",", b";", b"}")
        ]
        if whitespace:
            cut = min(whitespace, key=lambda index: abs(index - upper))
        else:
            cut = min(
                candidates,
                key=lambda index: (
                    _entropy(data[window_start:index])
                    + _entropy(data[index : min(total, index + min_bytes_per_patch)]),
                    abs(index - upper),
                ),
            )
        patches.append(data[start:cut])
        start = cut
    patches.append(data[start:])
    return patches


def _as_bytes(document: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(document, str):
        return document.encode("utf-8")
    if isinstance(document, (bytes, bytearray, memoryview)):
        return bytes(document)
    raise TypeError(f"documents must be str or bytes-like, got {type(document).__name__}")


def _pack_one(
    document: bytes,
    max_patches: int,
    max_bytes_per_patch: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    if max_patches < 1 or max_bytes_per_patch < 3:
        raise ValueError("max_patches must be positive and patch size must be at least 3")

    payload_capacity = max_bytes_per_patch - 2
    raw_patches = entropy_patch_bytes(document, payload_capacity, min(payload_capacity, 16))
    raw_patches = raw_patches[:max_patches]

    patches = np.full((max_patches, max_bytes_per_patch), PAD_ID, dtype=np.int32)
    decoder_inputs = np.full_like(patches, PAD_ID)
    decoder_targets = np.full_like(patches, PAD_ID)
    for patch_index, payload in enumerate(raw_patches):
        tokens = [BOS_ID, *payload]
        is_last_patch = patch_index == len(raw_patches) - 1
        if is_last_patch and len(tokens) < max_bytes_per_patch:
            tokens.append(EOS_ID)
        tokens = tokens[:max_bytes_per_patch]
        length = len(tokens)
        patches[patch_index, :length] = tokens
        decoder_targets[patch_index, :length] = tokens
        decoder_inputs[patch_index, 0] = BOS_ID
        if length > 1:
            decoder_inputs[patch_index, 1:length] = tokens[:-1]

    byte_mask = patches != PAD_ID
    patch_mask = byte_mask.any(axis=-1)
    decoder_mask = decoder_targets != PAD_ID
    return patches, patch_mask, byte_mask, decoder_inputs, decoder_targets, decoder_mask


def pack_documents(
    documents: Iterable[str | bytes | bytearray | memoryview],
    max_patches: int,
    max_bytes_per_patch: int,
) -> dict[str, np.ndarray]:
    """Encode documents as fixed-size byte patches and shifted decoder targets.

    Every returned tensor has a static shape determined only by the supplied
    limits, making batches directly suitable for JAX compilation.
    """
    items = [_as_bytes(document) for document in documents]
    if not items:
        raise ValueError("documents must contain at least one item")

    packed = [
        _pack_one(document, max_patches, max_bytes_per_patch)
        for document in items
    ]
    keys = (
        "patches",
        "patch_mask",
        "byte_mask",
        "decoder_inputs",
        "decoder_targets",
        "decoder_mask",
    )
    return {
        key: np.stack([item[index] for item in packed], axis=0)
        for index, key in enumerate(keys)
    }


def pack_code(
    document: str | bytes | bytearray | memoryview,
    max_patches: int,
    max_bytes_per_patch: int,
) -> dict[str, np.ndarray]:
    """Convenience wrapper for packing one code document."""
    return pack_documents([document], max_patches, max_bytes_per_patch)


__all__ = [
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "VOCAB_SIZE",
    "entropy_patch_bytes",
    "pack_code",
    "pack_documents",
]
