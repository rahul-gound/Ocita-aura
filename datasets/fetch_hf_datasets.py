i import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

# Byte-JEPA v2 Vocabulary (259 total: 0-255 raw UTF-8 + special tokens)
BOS_ID = 256
EOS_ID = 257
PAD_ID = 258


def encode_to_fixed_bytes(text: str, seq_len: int) -> np.ndarray:
    """Encodes UTF-8 text into a fixed-length uint16 array for static-shape TPU XLA."""
    raw = list(text.encode("utf-8", errors="ignore"))[: seq_len - 2]
    arr = [BOS_ID] + raw + [EOS_ID]
    if len(arr) < seq_len:
        arr.extend([PAD_ID] * (seq_len - len(arr)))
    return np.array(arr, dtype=np.uint16)


def save_shards(records: list[dict], out_dir: Path, prefix: str, seq_len: int, shard_size: int = 5000):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(records), shard_size):
        chunk = records[i : i + shard_size]
        shard_idx = i // shard_size
        pq.write_table(
            pa.Table.from_pylist(chunk),
            out_dir / f"{prefix}_shard_{shard_idx:04d}.parquet",
            compression="zstd",
        )
        packed = np.stack([encode_to_fixed_bytes(r["text"], seq_len) for r in chunk], axis=0)
        np.save(out_dir / f"{prefix}_shard_{shard_idx:04d}.npy", packed)
    print(f"[DONE] Saved {len(records)} samples -> {out_dir}")


def extract_text(row: dict, key: str) -> str:
    if key == "flame_react":
        prompt = row.get("instruction") or row.get("prompt") or ""
        code = row.get("code") or row.get("output") or row.get("response") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"

    if key == "react_instructions":
        if "messages" in row and isinstance(row["messages"], list):
            return "\n".join(
                f"<{m.get('role', 'user')}>\n{m.get('content', '')}\n</{m.get('role', 'user')}>"
                for m in row["messages"]
            )
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("completion") or row.get("code") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"

    if key == "stack_js":
        path = row.get("path") or "src/index.jsx"
        code = row.get("content") or row.get("code") or ""
        return f"<file path=\"{path}\">\n{code}\n</file>"

    if key == "html_tailwind_js":
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("code") or row.get("output") or row.get("response") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"index.html\">\n{code}\n</file>"

    return str(row)


def fetch_hf_train(key: str, hf_id: str, out_dir: Path, limit: int, seq_len: int, **load_kwargs):
    print(f"\n[FETCHING] {key} ({hf_id}) | limit={limit} ...")
    try:
        ds = load_dataset(hf_id, streaming=True, **load_kwargs)
        records = []
        for row in ds:
            text = extract_text(row, key)
            if len(text.strip()) < 50:
                continue
            records.append({"source": key, "text": text})
            if len(records) >= limit:
                break
        if records:
            save_shards(records, out_dir / key, key, seq_len=seq_len)
    except Exception as e:
        print(f"[WARN] Skipped {key} ({hf_id}): {e}")


def fetch_eval_ui2app(datasets_root: Path):
    """Keeps UI2App/UI2App strictly in datasets/eval/ so it never leaks into training."""
    print("\n[FETCHING EVAL] UI2App/UI2App (test split only)...")
    eval_dir = datasets_root / "eval" / "ui2app"
    eval_dir.mkdir(parents=True, exist_ok=True)
    try:
        ds = load_dataset("UI2App/UI2App", split="test")
        meta = [{k: v for k, v in row.items() if k != "image"} for row in ds]
        pq.write_table(pa.Table.from_pylist(meta), eval_dir / "ui2app_test_meta.parquet", compression="zstd")
        print(f"[DONE] Saved {len(meta)} eval rows -> {eval_dir}")
    except Exception as e:
        print(f"[WARN] Eval fetch failed: {e}")


def normalize_array_width(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Ensures every .npy shard (custom or HF) matches the exact static seq_len for TPU XLA."""
    if arr.ndim == 1:
        arr = arr[None, :]
    n, w = arr.shape
    if w == seq_len:
        return arr.astype(np.uint16, copy=False)
    if w > seq_len:
        return arr[:, :seq_len].astype(np.uint16, copy=False)
    pad = np.full((n, seq_len - w), PAD_ID, dtype=np.uint16)
    return np.concatenate([arr.astype(np.uint16, copy=False), pad], axis=1)


def merge_all_datasets(datasets_root: Path, tpu_out_dir: Path, seq_len: int, shard_size: int = 8192):
    """
    Auto-discovers ALL .npy training shards inside /datasets (your 3 custom datasets + 4 HF datasets),
    excludes /datasets/eval and /datasets/tpu_ready, shuffles them, and writes unified TPU shards.
    """
    print("\n[MERGING] Scanning /datasets for custom + Hugging Face .npy shards...")
    npy_files = [
        p for p in datasets_root.rglob("*.npy")
        if "eval" not in p.parts and "tpu_ready" not in p.parts
    ]

    if not npy_files:
        print("[ERROR] No .npy shards found in /datasets to merge!")
        return

    arrays = []
    for f in sorted(npy_files):
        arr = np.load(f)
        arr = normalize_array_width(arr, seq_len)
        arrays.append(arr)
        print(f"  + Loaded {f.relative_to(datasets_root)} -> shape {arr.shape}")

    merged = np.concatenate(arrays, axis=0)
    rng = np.random.default_rng(42)
    rng.shuffle(merged, axis=0)

    tpu_out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(merged), shard_size):
        shard = merged[i : i + shard_size]
        out_path = tpu_out_dir / f"byte_jepa_train_{i // shard_size:04d}.npy"
        np.save(out_path, shard)

    print(f"\n[READY FOR TPU v5e-8] Merged {len(merged):,} total sequences -> {tpu_out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fetch 5 HF datasets, merge with 3 custom datasets, and optionally train.")
    parser.add_argument("--datasets-root", type=str, default="datasets", help="Root datasets folder")
    parser.add_argument("--seq-len", type=int, default=4096, help="Fixed byte length for TPU XLA")
    parser.add_argument("--dry-run", action="store_true", help="Fetch 50 rows per HF dataset to test fast")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip HF download and only merge existing shards")
    parser.add_argument("--run-train", action="store_true", help="Automatically launch train.py after merging")
    parser.add_argument("--train-script", type=str, default="train.py", help="Path to your JAX/Flax train.py")
    args = parser.parse_args()

    root = Path(args.datasets_root)
    hf_dir = root / "hf_public"
    tpu_dir = root / "tpu_ready"

    if not args.skip_fetch:
        # 1. Flame-Waterfall-React (35% share)
        fetch_hf_train(
            "flame_react",
            "Flame-Code-VLM/Flame-Waterfall-React",
            hf_dir,
            limit=50 if args.dry_run else 35000,
            seq_len=args.seq_len,
            data_files="single-image/Flame-Waterfall-React-Single-Image.parquet",
            split="train",
        )
        # 2. cfahlgren1/react-code-instructions (25% share)
        fetch_hf_train(
            "react_instructions",
            "cfahlgren1/react-code-instructions",
            hf_dir,
            limit=50 if args.dry_run else 25000,
            seq_len=args.seq_len,
            split="train",
        )
        # 3. JavaScript code from The Stack v2 dedup subset (20% share, includes actual code)
        fetch_hf_train(
            "stack_js",
            "Cyrile/dataset-the-stack-v2-dedup-sub",
            hf_dir,
            limit=50 if args.dry_run else 20000,
            seq_len=args.seq_len,
            name="JavaScript",
            split="train",
        )
        # 4. Reubencf/frontend-html-tailwind-js (5% slice)
        fetch_hf_train(
            "html_tailwind_js",
            "Reubencf/frontend-html-tailwind-js",
            hf_dir,
            limit=50 if args.dry_run else 5000,
            seq_len=args.seq_len,
            split="train",
        )
        # 5. UI2App/UI2App (Eval benchmark ONLY)
        fetch_eval_ui2app(root)

    # Merge all 3 custom datasets + 4 HF datasets into unified TPU-ready shards
    merge_all_datasets(root, tpu_dir, seq_len=args.seq_len)

    # Optionally launch Byte-JEPA v2 training automatically
    if args.run_train:
        train_path = Path(args.train_script)
        if not train_path.exists():
            print(f"[ERROR] {train_path} not found. Point --train-script to your JAX/Flax train.py.")
            sys.exit(1)
        print(f"\n[LAUNCHING TRAINING] python {train_path} --data-dir {tpu_dir}")
        subprocess.run([sys.executable, str(train_path), "--data-dir", str(tpu_dir)], check=True)


if __name__ == "__main__":
    main()

    
