#!/usr/bin/env python3
"""
React-Transition-JEPA Dataset Builder
Generates verified (State A, Action Prompt, State B) React + Tailwind triplets,
saves compressed Parquet shards, and packs fixed-shape uint16 UTF-8 byte arrays
for static-shape XLA training of Byte-JEPA v2 on Kaggle TPU v5e-8.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openai import AsyncOpenAI
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Byte-JEPA v2 Vocabulary Constants (Vocab Size = 259)
# ---------------------------------------------------------------------------
BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
VOCAB_SIZE = 259

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("react-transition-jepa")

SYSTEM_PROMPT = """You are a Senior Frontend Engineer creating high-signal UI state-transition training data.
Given a React + Tailwind JSX component (State A), invent ONE realistic, non-trivial engineering edit (action_prompt) and produce the complete, updated single-file React + Tailwind JSX component (state_b_code).

Good edit categories:
- Interactive state (useState/useReducer): tabs, accordions, monthly/yearly billing toggle, dark/light mode, sorting/filtering.
- Responsive UX: mobile slide-over drawer, collapsible sidebar, modal dialog with backdrop.
- Forms & feedback: client-side validation, inline error states, loading spinner, optimistic toast confirmation.
- Accessibility & polish: keyboard Escape handling, ARIA attributes, empty/skeleton states.

Rules:
1. Return ONLY a valid JSON object with exactly two string keys: "action_prompt" and "state_b_code".
2. "state_b_code" MUST be complete, self-contained, valid JSX (no markdown fences, no ellipsis, no "// ... rest of code").
3. Preserve existing imports/exports or add standard React hooks / lucide-react icons cleanly.
4. Keep styling strictly in Tailwind CSS utility classes."""


# ---------------------------------------------------------------------------
# 1. Seed Extraction from cfahlgren1/react-code-instructions
# ---------------------------------------------------------------------------
CODE_BLOCK_RE = re.compile(r"```(?:jsx|tsx|javascript|js|react)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_jsx_from_row(row: Dict[str, Any]) -> Optional[str]:
    """Robustly extract a React JSX component string from a dataset row."""
    raw_text = ""

    if "messages" in row and isinstance(row["messages"], list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
                raw_text = str(msg["content"])
                break
    else:
        for key in ("output", "code", "completion", "response", "text"):
            if key in row and row[key]:
                raw_text = str(row[key])
                break

    if not raw_text:
        return None

    match = CODE_BLOCK_RE.search(raw_text)
    code = match.group(1).strip() if match else raw_text.strip()

    # Basic sanity filter: must look like a React component with JSX tags
    if len(code) < 120 or "<" not in code or ">" not in code:
        return None
    if "return" not in code and "=>" not in code:
        return None
    return code


def load_seed_components(dataset_name: str, split: str, limit: Optional[int], seed: int) -> List[str]:
    """Load and filter seed React components from Hugging Face."""
    log.info("Loading seed dataset '%s' (split=%s)...", dataset_name, split)
    ds = load_dataset(dataset_name, split=split)
    ds = ds.shuffle(seed=seed)

    seeds: List[str] = []
    for row in ds:
        code = extract_jsx_from_row(row)
        if code:
            seeds.append(code)
        if limit is not None and len(seeds) >= limit:
            break

    log.info("Extracted %d valid seed components.", len(seeds))
    return seeds


# ---------------------------------------------------------------------------
# 2. Fast JSX Syntax Verification via esbuild
# ---------------------------------------------------------------------------
def resolve_esbuild_cmd() -> List[str]:
    """Locate esbuild binary (global, local node_modules, or npx fallback)."""
    global_bin = shutil.which("esbuild")
    if global_bin:
        return [global_bin]

    local_bin = Path("node_modules/.bin/esbuild")
    if local_bin.exists():
        return [str(local_bin)]

    npx_bin = shutil.which("npx")
    if npx_bin:
        return [npx_bin, "--yes", "esbuild"]

    raise RuntimeError(
        "esbuild not found. Install it via `npm install -g esbuild` or `npm install esbuild`."
    )


async def verify_jsx_syntax(code: str, esbuild_cmd: List[str], timeout: float = 10.0) -> Tuple[bool, str]:
    """Parse JSX with esbuild to verify syntax without emitting files."""
    if not code or not code.strip():
        return False, "Empty code"

    cmd = esbuild_cmd + ["--loader=jsx", "--jsx=automatic", "--log-level=error"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(input=code.encode("utf-8")), timeout=timeout)
        if proc.returncode == 0:
            return True, ""
        return False, stderr.decode("utf-8", errors="replace").strip()
    except asyncio.TimeoutError:
        return False, "esbuild syntax check timed out"
    except Exception as exc:
        return False, f"esbuild execution error: {exc}"


# ---------------------------------------------------------------------------
# 3. Async LLM Client (Gemini + OpenAI-Compatible) with Retry & Rate-Limit
# ---------------------------------------------------------------------------
def strip_fences(text: str) -> str:
    match = CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def parse_llm_json(raw_text: str) -> Optional[Tuple[str, str]]:
    """Parse JSON response into (action_prompt, state_b_code)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract outermost JSON object
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None

    action = data.get("action_prompt")
    state_b = data.get("state_b_code")
    if not isinstance(action, str) or not isinstance(state_b, str):
        return None

    action = action.strip()
    state_b = strip_fences(state_b)
    if len(action) < 10 or len(state_b) < 100:
        return None
    return action, state_b


class LLMTransitionGenerator:
    """Generate transitions through an OpenAI-compatible async chat API."""

    def __init__(self, client: AsyncOpenAI, model: str, max_retries: int = 5) -> None:
        self.client = client
        self.model = model
        self.max_retries = max_retries

    async def generate_transition(self, state_a_code: str) -> Optional[Tuple[str, str]]:
        user_prompt = (
            "Here is State A (a React + Tailwind JSX component). "
            "Generate a realistic frontend engineering edit and the complete updated State B component.\n\n"
            f"```jsx\n{state_a_code}\n```"
        )

        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.7,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                raw_text = response.choices[0].message.content or ""
                parsed = parse_llm_json(raw_text)
                if parsed is not None:
                    return parsed
                log.warning("Malformed JSON from LLM on attempt %d/%d.", attempt + 1, self.max_retries)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code not in (None, 429, 500, 502, 503, 504):
                    log.error("LLM request failed with HTTP %s: %s", status_code, exc)
                    return None
                if attempt + 1 == self.max_retries:
                    log.warning("LLM request failed after %d attempts: %s", self.max_retries, exc)
                    return None
                delay = min(60.0, (2**attempt) + random.uniform(0.2, 1.0))
                log.warning("LLM request failed (%s); retrying in %.1fs.", exc, delay)
                await asyncio.sleep(delay)

        return None


# ---------------------------------------------------------------------------
# 4. Parquet Shard Writer
# ---------------------------------------------------------------------------
PARQUET_SCHEMA = pa.schema(
    [
        ("state_a_code", pa.string()),
        ("action_prompt", pa.string()),
        ("state_b_code", pa.string()),
    ]
)


def write_parquet_shards(
    records: List[Dict[str, str]], output_dir: Path, shard_size: int
) -> List[Path]:
    """Save verified triplets to zstd-compressed Parquet shards."""
    parquet_dir = output_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    shard_paths: List[Path] = []
    for shard_idx in range(0, len(records), shard_size):
        chunk = records[shard_idx : shard_idx + shard_size]
        table = pa.Table.from_pylist(chunk, schema=PARQUET_SCHEMA)
        shard_path = parquet_dir / f"train-{shard_idx // shard_size:05d}.parquet"
        pq.write_table(table, shard_path, compression="zstd")
        shard_paths.append(shard_path)
        log.info("Wrote %d rows -> %s", len(chunk), shard_path)

    return shard_paths


# ---------------------------------------------------------------------------
# 5. Byte-JEPA v2 Static-Shape UTF-8 Packer (.parquet -> .npy)
# ---------------------------------------------------------------------------
def encode_utf8_fixed(text: str, max_len: int) -> Tuple[np.ndarray, int]:
    """
    Encode text into fixed-shape uint16 array:
    [BOS=256] + UTF-8 bytes (0..255) + [EOS=257] + [PAD=258]...
    """
    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
    max_payload = max_len - 2
    if raw.size > max_payload:
        raw = raw[:max_payload]

    arr = np.full(max_len, PAD_ID, dtype=np.uint16)
    arr[0] = BOS_ID
    arr[1 : 1 + raw.size] = raw
    arr[1 + raw.size] = EOS_ID
    actual_len = int(raw.size + 2)
    return arr, actual_len


def pack_parquet_to_npy(
    parquet_dir: Path,
    npy_dir: Path,
    seq_len: int = 4096,
) -> Dict[str, Any]:
    """
    Read all Parquet shards and pack into static-shape uint16 .npy arrays
    ready for zero-recompilation XLA sharding on Kaggle TPU v5e-8.
    """
    shard_files = sorted(parquet_dir.glob("*.parquet"))
    if not shard_files:
        raise FileNotFoundError(f"No .parquet shards found in {parquet_dir}")

    tables = [pq.read_table(p) for p in shard_files]
    full_table = pa.concat_tables(tables)
    n = full_table.num_rows

    col_a = full_table["state_a_code"].to_pylist()
    col_act = full_table["action_prompt"].to_pylist()
    col_b = full_table["state_b_code"].to_pylist()
    texts = [
        f"<state_a>\n{state_a}\n</state_a>\n<action>\n{action}\n</action>\n<state_b>\n{state_b}\n</state_b>"
        for state_a, action, state_b in zip(col_a, col_act, col_b)
    ]
    packed = np.stack([encode_utf8_fixed(text, seq_len)[0] for text in texts])

    npy_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy_dir / "react_transitions.npy", packed)

    meta = {
        "num_examples": n,
        "vocab_size": VOCAB_SIZE,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "pad_id": PAD_ID,
        "dtype": "uint16",
        "shapes": {
            "react_transitions.npy": list(packed.shape),
        },
    }
    (npy_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Packed %d examples into static-shape .npy arrays at %s", n, npy_dir)
    return meta


# ---------------------------------------------------------------------------
# 6. Async Pipeline Orchestrator
# ---------------------------------------------------------------------------
async def run_generation_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)

    if args.pack_only:
        pack_parquet_to_npy(output_dir / "parquet", output_dir / "npy", args.seq_len)
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        log.error("Missing OPENAI_API_KEY environment variable.")
        sys.exit(1)

    model = args.model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    esbuild_cmd = resolve_esbuild_cmd()
    log.info("Using esbuild command: %s", " ".join(esbuild_cmd))

    seeds = load_seed_components(args.dataset, args.split, args.limit, args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.jsonl"
    completed: Dict[int, Dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as checkpoint:
            for line in checkpoint:
                try:
                    item = json.loads(line)
                    if item.get("status") == "passed" and item.get("record"):
                        completed[int(item["index"])] = item
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    log.warning("Ignoring malformed checkpoint line.")
    records: List[Dict[str, str]] = [
        item["record"] for item in completed.values() if item.get("record")
    ]
    stats = {"total": len(seeds), "llm_failed": 0, "syntax_failed": 0, "passed": len(records)}
    sem = asyncio.Semaphore(args.concurrency)
    checkpoint_lock = asyncio.Lock()
    client = AsyncOpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))
    generator = LLMTransitionGenerator(client=client, model=model)

    async def process_one(idx: int, state_a: str) -> None:
        if idx in completed:
            return
        async with sem:
            if args.delay:
                await asyncio.sleep(args.delay)
            result = await generator.generate_transition(state_a)
            record = None
            status = "llm_failed"
            if result:
                action_prompt, state_b = result
                valid, error = await verify_jsx_syntax(state_b, esbuild_cmd)
                if valid:
                    status = "passed"
                    record = {
                        "state_a_code": state_a,
                        "action_prompt": action_prompt,
                        "state_b_code": state_b,
                    }
                else:
                    status = "syntax_failed"
                    log.debug("[%d] Invalid JSX: %s", idx, error.splitlines()[0] if error else "unknown")
            async with checkpoint_lock:
                with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
                    checkpoint.write(json.dumps({"index": idx, "status": status, "record": record}) + "\n")
                if record:
                    records.append(record)
                stats[status] += 1

    try:
        await asyncio.gather(*(process_one(i, code) for i, code in enumerate(seeds)))
    finally:
        await client.close()

    log.info("Generation complete: %s", stats)
    if not records:
        log.error("No valid triplets were generated. Exiting without writing shards.")
        sys.exit(1)

    write_parquet_shards(records, output_dir, args.shard_size)
    pack_parquet_to_npy(
        parquet_dir=output_dir / "parquet",
        npy_dir=output_dir / "npy",
        seq_len=args.seq_len,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build React-Transition-JEPA dataset for Byte-JEPA v2.")
    p.add_argument("--dataset", default="cfahlgren1/react-code-instructions", help="HF seed dataset")
    p.add_argument("--split", default="train", help="Dataset split")
    p.add_argument("--limit", type=int, default=None, help="Limit number of seed components (e.g. 20)")
    p.add_argument("--output-dir", default="datasets/react_transition_jepa", help="Output directory")
    p.add_argument("--model", default=None, help="OpenAI-compatible model name")
    p.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    p.add_argument("--concurrency", type=int, default=2, help="Concurrent LLM requests")
    p.add_argument("--delay", type=float, default=1.0, help="Delay in seconds before each LLM request")
    p.add_argument("--shard-size", type=int, default=1000, help="Examples per Parquet shard")
    p.add_argument("--seq-len", type=int, default=4096, help="Fixed TPU sequence length")
    p.add_argument("--pack-only", action="store_true", help="Pack existing Parquet shards to .npy")
    args = p.parse_args()
    if args.seq_len < 2 or args.concurrency < 1 or args.delay < 0 or args.shard_size < 1:
        p.error("--seq-len must be >= 2, --concurrency and --shard-size >= 1, and --delay >= 0")
    return args


if __name__ == "__main__":
    asyncio.run(run_generation_pipeline(parse_args()))
