#!/usr/bin/env python3
"""Fetch public training data, isolate UI2App evaluation data, and pack TPU shards."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
VOCAB_SIZE = 259
LOG = logging.getLogger("fetch_hf_datasets")


def encode_to_fixed_bytes(text: str, seq_len: int) -> np.ndarray:
    """Encode UTF-8 bytes into BOS/bytes/EOS/PAD with a fixed uint16 width."""
    raw = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8).astype(np.uint16)
    raw = raw[: seq_len - 2]
    packed = np.full(seq_len, PAD_ID, dtype=np.uint16)
    packed[0] = BOS_ID
    packed[1 : 1 + raw.size] = raw
    packed[1 + raw.size] = EOS_ID
    return packed


def extract_text(row: dict[str, Any], key: str) -> str:
    if key == "flame_react":
        prompt = row.get("instruction") or row.get("prompt") or ""
        code = row.get("code") or row.get("output") or row.get("response") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"
    if key == "react_instructions":
        messages = row.get("messages")
        if isinstance(messages, list):
            return "\n".join(
                f"<{msg.get('role', 'user')}>\n{msg.get('content', '')}\n</{msg.get('role', 'user')}>"
                for msg in messages
                if isinstance(msg, dict)
            )
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("completion") or row.get("code") or row.get("output") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"
    if key == "stack_js":
        path = row.get("path") or "src/index.jsx"
        code = row.get("content") or row.get("code") or ""
        return f"<file path=\"{path}\">\n{code}\n</file>"
    if key == "html_tailwind_js":
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("code") or row.get("output") or row.get("response") or row.get("text") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"index.html\">\n{code}\n</file>"
    raise ValueError(f"Unknown dataset key: {key}")


def _write_shard(records: list[dict[str, str]], out_dir: Path, prefix: str, seq_len: int, shard_idx: int) -> None:
    if not records:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records, schema=pa.schema([("source", pa.string()), ("text", pa.string())]))
    pq.write_table(table, out_dir / f"{prefix}_shard_{shard_idx:05d}.parquet", compression="zstd")
    packed = np.stack([encode_to_fixed_bytes(record["text"], seq_len) for record in records])
    np.save(out_dir / f"{prefix}_shard_{shard_idx:05d}.npy", packed)


def fetch_hf_train(
    key: str,
    hf_id: str,
    out_dir: Path,
    limit: int,
    seq_len: int,
    shard_size: int = 2048,
    **load_kwargs: Any,
) -> int:
    """Stream one training dataset into resumable JSONL and fixed-width shards."""
    LOG.info("Streaming %s (%s), limit=%d", key, hf_id, limit)
    checkpoint = out_dir / "checkpoints" / f"{key}.jsonl"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    last_source_index = -1
    buffer: list[dict[str, str]] = []
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    saved_count += 1
                    last_source_index = max(last_source_index, int(item["source_index"]))
                    buffer.append(item["record"])
                    if len(buffer) > shard_size:
                        buffer.pop(0)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    LOG.warning("Ignoring malformed checkpoint line in %s", checkpoint)

    remainder = saved_count % shard_size
    buffer = buffer[-remainder:] if remainder else []
    if saved_count >= limit:
        LOG.info("Checkpoint already contains %d rows for %s", saved_count, key)
        return saved_count

    dataset = load_dataset(hf_id, split="train", streaming=True, **load_kwargs)
    shard_start = saved_count - len(buffer)
    shard_index = shard_start // shard_size
    with checkpoint.open("a", encoding="utf-8") as stream:
        for source_index, row in enumerate(dataset):
            if source_index <= last_source_index:
                continue
            text = extract_text(row, key)
            if len(text.strip()) < 50:
                continue
            record = {"source": key, "text": text}
            stream.write(json.dumps({"source_index": source_index, "record": record}, ensure_ascii=False) + "\n")
            stream.flush()
            buffer.append(record)
            saved_count += 1
            if len(buffer) == shard_size:
                _write_shard(buffer, out_dir / key, key, seq_len, shard_index)
                shard_index += 1
                buffer = []
            if saved_count >= limit:
                break
    if buffer:
        _write_shard(buffer, out_dir / key, key, seq_len, shard_index)
    LOG.info("Saved %d samples for %s", saved_count, key)
    return saved_count


def fetch_eval_ui2app(datasets_root: Path) -> None:
    """Save only the test split under eval/ui2app; the merger always excludes it."""
    eval_dir = datasets_root / "eval" / "ui2app"
    eval_dir.mkdir(parents=True, exist_ok=True)
    destination = eval_dir / "dataset"
    if destination.exists():
        LOG.info("UI2App evaluation data already exists at %s", destination)
        return
    LOG.info("Downloading UI2App/UI2App test split into %s", eval_dir)
    dataset = load_dataset("UI2App/UI2App", split="test")
    dataset.save_to_disk(str(destination))
    metadata = [{key: value for key, value in row.items() if key != "image"} for row in dataset]
    pq.write_table(pa.Table.from_pylist(metadata), eval_dir / "ui2app_test_meta.parquet", compression="zstd")


def normalize_array_width(array: np.ndarray, seq_len: int) -> np.ndarray:
    """Normalize a token matrix to fixed-width uint16 rows and valid vocabulary IDs."""
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"Training shard must be a 1D or 2D array, received shape {array.shape}")
    if array.size and (np.min(array) < 0 or np.max(array) >= VOCAB_SIZE):
        raise ValueError("Training shard contains token IDs outside the 0..258 vocabulary")
    array = array.astype(np.uint16, copy=False)
    if array.shape[1] > seq_len:
        return array[:, :seq_len]
    if array.shape[1] < seq_len:
        padding = np.full((array.shape[0], seq_len - array.shape[1]), PAD_ID, dtype=np.uint16)
        return np.concatenate((array, padding), axis=1)
    return array


def merge_all_datasets(datasets_root: Path, tpu_out_dir: Path, seq_len: int, shard_size: int = 8192) -> int:
    """Discover, normalize, shuffle, and emit training shards, excluding evaluation data."""
    npy_files = sorted(
        path for path in datasets_root.rglob("*.npy")
        if "eval" not in path.relative_to(datasets_root).parts
        and "tpu_ready" not in path.relative_to(datasets_root).parts
    )
    if not npy_files:
        raise FileNotFoundError(f"No training .npy shards found under {datasets_root}")
    arrays = [normalize_array_width(np.load(path, allow_pickle=False), seq_len) for path in npy_files]
    for path, array in zip(npy_files, arrays):
        LOG.info("Loaded %s: %s", path.relative_to(datasets_root), array.shape)
    merged = np.concatenate(arrays, axis=0)
    np.random.default_rng(42).shuffle(merged, axis=0)
    tpu_out_dir.mkdir(parents=True, exist_ok=True)
    for stale_shard in tpu_out_dir.glob("byte_jepa_train_*.npy"):
        stale_shard.unlink()
    for shard_index, start in enumerate(range(0, len(merged), shard_size)):
        np.save(tpu_out_dir / f"byte_jepa_train_{shard_index:05d}.npy", merged[start : start + shard_size])
    LOG.info("Merged %d training sequences into %s", len(merged), tpu_out_dir)
    return len(merged)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Hugging Face data and prepare Byte-JEPA TPU shards.")
    parser.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true", help="Limit each streamed dataset to 50 samples")
    parser.add_argument("--skip-fetch", action="store_true", help="Merge existing training shards only")
    parser.add_argument("--run-train", action="store_true", help="Launch the training script after merging")
    parser.add_argument("--train-script", type=Path, default=Path("train.py"))
    parser.add_argument("--shard-size", type=int, default=8192)
    args = parser.parse_args()
    if args.seq_len < 2 or args.shard_size < 1:
        parser.error("--seq-len must be >= 2 and --shard-size must be positive")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    root = args.datasets_root
    if not args.skip_fetch:
        cap = 50 if args.dry_run else None
        datasets: list[tuple[str, str, dict[str, Any]]] = [
            (
                "flame_react",
                "Flame-Code-VLM/Flame-Waterfall-React",
                {"data_files": "single-image/Flame-Waterfall-React-Single-Image.parquet"},
            ),
            ("react_instructions", "cfahlgren1/react-code-instructions", {}),
            ("stack_js", "Cyrile/dataset-the-stack-v2-dedup-sub", {"name": "JavaScript"}),
            ("html_tailwind_js", "Reubencf/frontend-html-tailwind-js", {}),
        ]
        for key, dataset_id, kwargs in datasets:
            fetch_hf_train(
                key,
                dataset_id,
                root / "hf_public",
                limit=cap if cap is not None else 50000,
                seq_len=args.seq_len,
                **kwargs,
            )
        fetch_eval_ui2app(root)

    merge_all_datasets(root, root / "tpu_ready", args.seq_len, args.shard_size)
    if args.run_train:
        if not args.train_script.exists():
            raise FileNotFoundError(f"Training script not found: {args.train_script}")
        subprocess.run(
            [sys.executable, str(args.train_script), "--data-dir", str(root / "tpu_ready")],
            check=True,
        )


if __name__ == "__main__":
    main()
