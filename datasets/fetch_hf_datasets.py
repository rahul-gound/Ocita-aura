import argparse
import os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

# Byte-JEPA v2 Vocabulary (259 total)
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
    """Saves both compressed Parquet and static-shape uint16 .npy byte shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(records), shard_size):
        chunk = records[i : i + shard_size]
        shard_idx = i // shard_size

        # 1. Save Parquet
        table = pa.Table.from_pylist(chunk)
        pq.write_table(table, out_dir / f"{prefix}_shard_{shard_idx:04d}.parquet", compression="zstd")

        # 2. Save Static-Shape .npy for Kaggle TPU v5e-8
        packed = np.stack([encode_to_fixed_bytes(r["text"], seq_len) for r in chunk], axis=0)
        np.save(out_dir / f"{prefix}_shard_{shard_idx:04d}.npy", packed)

    print(f"[DONE] Saved {len(records)} samples to {out_dir}")


def extract_text(row: dict, dataset_key: str) -> str:
    """Normalizes different Hugging Face column schemas into a single clean training string."""
    if dataset_key == "flame_react":
        # Flame-Waterfall-React stores structured prompt/code fields
        prompt = row.get("instruction") or row.get("prompt") or ""
        code = row.get("code") or row.get("output") or row.get("response") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"

    if dataset_key == "react_instructions":
        # cfahlgren1/react-code-instructions uses messages or prompt/completion
        if "messages" in row and isinstance(row["messages"], list):
            parts = [f"<{m.get('role', 'user')}>\n{m.get('content', '')}\n</{m.get('role', 'user')}>" for m in row["messages"]]
            return "\n".join(parts)
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("completion") or row.get("code") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"src/App.jsx\">\n{code}\n</file>"

    if dataset_key == "stack_v2":
        path = row.get("path") or "src/index.jsx"
        code = row.get("content") or ""
        return f"<file path=\"{path}\">\n{code}\n</file>"

    if dataset_key == "html_tailwind_js":
        prompt = row.get("prompt") or row.get("instruction") or ""
        code = row.get("code") or row.get("output") or row.get("response") or ""
        return f"<prompt>\n{prompt}\n</prompt>\n<file path=\"index.html\">\n{code}\n</file>"

    return str(row)


def fetch_train_dataset(name: str, hf_id: str, out_dir: Path, limit: int, seq_len: int, **load_kwargs):
    print(f"\n[FETCHING] {name} ({hf_id}) | limit={limit} ...")
    ds = load_dataset(hf_id, streaming=True, **load_kwargs)
    records = []
    for row in ds:
        text = extract_text(row, name)
        if len(text.strip()) < 50:
            continue
        records.append({"source": name, "text": text})
        if len(records) >= limit:
            break
    save_shards(records, out_dir / name, name, seq_len=seq_len)


def fetch_eval_ui2app(out_dir: Path):
    """Downloads UI2App/UI2App strictly into dataset/eval/ (never train on this)."""
    print("\n[FETCHING EVAL] UI2App/UI2App (test split only)...")
    eval_dir = out_dir / "eval" / "ui2app"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("UI2App/UI2App", split="test")
    # Drop raw PIL image objects when saving lightweight metadata parquet
    meta = [{k: v for k, v in row.items() if k != "image"} for row in ds]
    pq.write_table(pa.Table.from_pylist(meta), eval_dir / "ui2app_test_meta.parquet", compression="zstd")
    print(f"[DONE] Saved {len(meta)} eval rows to {eval_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fetch & pack the 5 Hugging Face datasets for Byte-JEPA v2")
    parser.add_argument("--out-dir", type=str, default="dataset/hf_public", help="Output folder")
    parser.add_argument("--seq-len", type=int, default=4096, help="Fixed byte length for TPU XLA")
    parser.add_argument("--dry-run", action="store_true", help="Fetch only 50 rows per dataset to test")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    scale = 50 if args.dry_run else 1

    # 1. Flame-Waterfall-React (35% target share)
    fetch_train_dataset(
        name="flame_react",
        hf_id="Flame-Code-VLM/Flame-Waterfall-React",
        out_dir=out_dir,
        limit=50 if args.dry_run else 35000,
        seq_len=args.seq_len,
        split="train",
    )

    # 2. cfahlgren1/react-code-instructions (25% target share)
    fetch_train_dataset(
        name="react_instructions",
        hf_id="cfahlgren1/react-code-instructions",
        out_dir=out_dir,
        limit=50 if args.dry_run else 25000,
        seq_len=args.seq_len,
        split="train",
    )

    # 3. bigcode/the-stack-v2-dedup (20% target share — JSX/JS only, requires HF_TOKEN)
    # Note: Accepts gated terms on Hugging Face first before running
    try:
        fetch_train_dataset(
            name="stack_v2",
            hf_id="bigcode/the-stack-v2-dedup",
            out_dir=out_dir,
            limit=50 if args.dry_run else 20000,
            seq_len=args.seq_len,
            name_config="JavaScript",
            split="train",
        )
    except Exception as e:
        print(f"[SKIP] stack_v2 failed (check HF_TOKEN / gated access): {e}")

    # 4. Reubencf/frontend-html-tailwind-js (5% slice)
    fetch_train_dataset(
        name="html_tailwind_js",
        hf_id="Reubencf/frontend-html-tailwind-js",
        out_dir=out_dir,
        limit=50 if args.dry_run else 5000,
        seq_len=args.seq_len,
        split="train",
    )

    # 5. UI2App/UI2App (Test benchmark ONLY — kept separate in dataset/eval/)
    fetch_eval_ui2app(Path("dataset"))


if __name__ == "__main__":
    main()
    
