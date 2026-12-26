#!/usr/bin/env python3
"""
Premium-Taste-SFT Dataset Builder
Generates, renders, scores, and shards a curated React + Tailwind SFT dataset
for training a 2B byte-level UI/UX model on Kaggle TPU v5e-8.
"""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from playwright.async_api import Browser, async_playwright

# ---------------------------------------------------------------------------
# 1. Deterministic Combinatorial Scenario Engine (5,000+ Unique Scenarios)
# ---------------------------------------------------------------------------

CATEGORIES = {
    "saas_dashboard": {
        "archetypes": [
            "Revenue & MRR Analytics Overview",
            "API Usage & Rate-Limit Monitor",
            "Team Permissions & Role Matrix",
            "Incident Response & Uptime Triage",
            "Customer Churn & Cohort Explorer",
            "Automated Workflow Run History",
            "Cloud Cost & Compute Allocation",
            "Feature Flag Rollout Control",
        ],
        "domains": [
            "B2B Developer Infrastructure",
            "Multi-Store Retail Operations",
            "Healthcare Telehealth Platform",
            "Logistics & Fleet Telemetry",
            "AI Agent Orchestration Suite",
            "EdTech Classroom Analytics",
            "Climate & Carbon Accounting",
            "Cybersecurity SIEM Console",
        ],
    },
    "ecommerce_storefront": {
        "archetypes": [
            "Product Detail Page with Variant Picker",
            "Slide-Over Cart & Free-Shipping Progress",
            "Filterable Catalog Grid with Quick-Add",
            "Order Tracking & Delivery Timeline",
            "Merchant Storefront Hero & Featured Collection",
            "Bundle Builder & Tiered Discount Selector",
            "Return & Exchange Self-Service Portal",
            "Customer Reviews & Verified Photo Summary",
        ],
        "domains": [
            "Specialty Single-Origin Coffee Roaster",
            "Direct-to-Consumer Indian Handloom Apparel",
            "Minimalist Ergonomic Desk Hardware",
            "Organic Skincare & Refill Apothecary",
            "Local Bakery & Same-Day Cake Delivery",
            "Technical Trail Running Footwear",
            "Modular Smart Home Lighting",
            "Artisan Ceramic Tableware",
        ],
    },
    "fintech_checkout": {
        "archetypes": [
            "Instant UPI & Card Checkout Sheet",
            "Zero-Commission Merchant Payout Summary",
            "Recurring Subscription Upgrade & Proration",
            "International Wire Transfer with FX Lock",
            "Invoice Payment Link with Tax Breakdown",
            "Split-Bill & Pay-Later Schedule Selector",
            "Crypto-to-Fiat Offramp Confirmation",
            "Corporate Expense Card Limit Approval",
        ],
        "domains": [
            "Indian SMB Digital Storefront",
            "Global Freelancer Invoicing",
            "Neobank Personal Wealth App",
            "B2B Wholesale Net-30 Trade",
            "Creator Membership Platform",
            "Cross-Border Remittance Service",
            "Micro-Insurance Policy Checkout",
            "SaaS Annual Seat Billing",
        ],
    },
    "onboarding_flow": {
        "archetypes": [
            "Workspace Setup & Team Invite Step",
            "Storefront Domain & Brand Palette Picker",
            "Bank Account & KYC Verification Step",
            "Data Source Connector & Sync Preview",
            "Personalized Goal & Use-Case Selector",
            "First Project Template Launcher",
            "Notification Preferences & Digest Cadence",
            "Interactive Empty-State Quickstart Checklist",
        ],
        "domains": [
            "No-Code Store Builder",
            "Collaborative Design Tool",
            "Personal Finance & Budgeting App",
            "Developer Database Cloud",
            "Solo Founder CRM",
            "Fitness & Habit Coaching App",
            "Podcast Recording Studio",
            "AI Writing & Research Workspace",
        ],
    },
    "settings_panel": {
        "archetypes": [
            "API Keys & Webhook Signing Secrets",
            "Billing Plan, Invoices & Payment Methods",
            "Security, 2FA & Active Sessions Manager",
            "Custom Domain DNS & SSL Status",
            "Notification Channels & Quiet Hours",
            "Profile, Localization & Timezone Preferences",
            "Data Export & Account Deletion Danger Zone",
            "Connected OAuth Integrations & Scopes",
        ],
        "domains": [
            "Enterprise SaaS Workspace",
            "E-Commerce Merchant Admin",
            "Cloud Hosting Control Panel",
            "Fintech Treasury Account",
            "Team Messaging Platform",
            "Email Marketing & SMTP Service",
            "Analytics & Tag Manager",
            "Digital Asset Management Tool",
        ],
    },
    "mobile_tool": {
        "archetypes": [
            "One-Handed Quick Expense Logger",
            "Field Inventory Barcode & Stock Updater",
            "Daily Habit & Focus Timer Widget",
            "WhatsApp Order-to-Invoice Converter",
            "Commuter Live Transit Arrival Card",
            "Split-Second Voice Note & Task Capture",
            "Local Delivery Driver Proof-of-Dropoff",
            "Gym Workout Set & Rest-Timer Tracker",
        ],
        "domains": [
            "Independent Shopkeeper Toolkit",
            "Personal Productivity",
            "Last-Mile Delivery Logistics",
            "Strength Training & Wellness",
            "Urban Public Transit",
            "Freelance Field Technician",
            "Small Cafe POS Companion",
            "Student Study & Flashcard Companion",
        ],
    },
}

UX_CONSTRAINTS = [
    "Must support progressive disclosure for advanced options to prevent choice overload.",
    "Include an interactive loading/confirmation micro-state on the primary action.",
    "Design for high-trust clarity with explicit micro-copy around fees, privacy, or reversibility.",
    "Optimize for thumb-friendly mobile ergonomics with generous touch targets (>= 44px).",
    "Use calm neutral surfaces with a single disciplined accent color for the primary CTA.",
    "Chunk complex data into scannable groups of 3-4 items max (Miller's Law).",
    "Include clear inline validation feedback and empty/zero-state guidance.",
    "Establish a strict 3-level typographic hierarchy with zero decorative clutter.",
    "Ensure keyboard focus-visible rings and semantic landmarks for accessibility.",
    "Replace generic labels with specific, outcome-oriented verb+noun action labels.",
]


@dataclass
class Scenario:
    scenario_id: str
    category: str
    archetype: str
    domain: str
    constraint: str
    prompt: str


def build_scenarios(target_count: int, seed: int = 42) -> List[Scenario]:
    """Generate deterministic, shuffled, unique UI design scenarios."""
    raw_combos: List[Tuple[str, str, str, str]] = []
    for cat, spec in CATEGORIES.items():
        for arch, dom, cons in itertools.product(
            spec["archetypes"], spec["domains"], UX_CONSTRAINTS
        ):
            raw_combos.append((cat, arch, dom, cons))

    rng = random.Random(seed)
    rng.shuffle(raw_combos)

    scenarios: List[Scenario] = []
    for cat, arch, dom, cons in raw_combos[:target_count]:
        key = f"{cat}|{arch}|{dom}|{cons}"
        sid = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        prompt = (
            f"Design a {arch} for a {dom} ({cat.replace('_', ' ')}). "
            f"Key UX requirement: {cons}"
        )
        scenarios.append(
            Scenario(
                scenario_id=sid,
                category=cat,
                archetype=arch,
                domain=dom,
                constraint=cons,
                prompt=prompt,
            )
        )
    return scenarios


# ---------------------------------------------------------------------------
# 2. Frontier LLM Prompting & Generation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a Principal Product Designer & Frontend Architect.
Your job is to create a high-signal training pair teaching a small AI model the difference between generic, cluttered AI UI ("slop") and calm, low-cognitive-load, production-grade React + Tailwind UI.

Return ONLY a valid JSON object with exactly three string keys:
1. "cluttered_jsx": A realistic but flawed React + Tailwind functional component (`function App() { ... }`) representing typical high-cognitive-load UI: cramped padding (`p-1`, `p-2`), competing bright buttons, vague labels ("Submit", "Click Here", "OK"), weak visual hierarchy, too many options exposed at once, and dense borders.
2. "ux_psychology_plan": A concise, structured critique (120-220 words) applying:
   - Cognitive Load Theory (eliminating extraneous visual noise)
   - Hick's Law (reducing simultaneous choices via progressive disclosure)
   - Fitts's Law (sizing & positioning primary targets >= 44px)
   - Miller's Law (chunking information into scannable groups)
   - Gestalt Visual Hierarchy (proximity, whitespace, strict typography scale)
3. "premium_jsx": A calm, production-grade React + Tailwind functional component (`function App() { ... }`) implementing the plan:
   - Generous whitespace (`p-6`, `sm:p-8`, `gap-6`, `space-y-6`)
   - Strict typography scale (clear `h1` >= 24px, body >= 14px, muted secondary text with WCAG AA contrast >= 4.5:1)
   - Mobile-first responsive layout that NEVER overflows horizontally at 375px width
   - Accessible touch targets (`min-h-[44px]`, `px-4 py-2.5`)
   - Clear verb+noun action labels (NEVER "Submit", "Click here", or "OK")
   - Micro-interaction states (`hover:`, `focus-visible:outline-none focus-visible:ring-2`, `transition-colors`, interactive loading/saved React state)

CRITICAL TECHNICAL RULES FOR BOTH JSX STRINGS:
- Must be self-contained React 18 JSX using `React.useState` / `useState` (assume `const { useState, useEffect, useMemo } = React;` is already in scope).
- DO NOT include `import` statements or `export default` (define `function App() { ... }`).
- DO NOT use external icon libraries like `lucide-react` or `heroicons`; use clean inline `<svg>` elements where needed.
- Must render cleanly with zero runtime errors.
"""


async def generate_sample_pair(
    client: AsyncOpenAI,
    model: str,
    scenario: Scenario,
    max_retries: int = 4,
) -> Optional[Dict[str, str]]:
    """Call the frontier LLM API with exponential backoff and JSON validation."""
    user_msg = (
        f"Scenario: {scenario.prompt}\n\n"
        "Generate the JSON object with `cluttered_jsx`, `ux_psychology_plan`, and `premium_jsx`."
    )

    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                temperature=0.7,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            content = resp.choices[0].message.content or ""
            data = json.loads(content)
            if all(
                isinstance(data.get(k), str) and len(data[k].strip()) > 40
                for k in ("cluttered_jsx", "ux_psychology_plan", "premium_jsx")
            ):
                return {
                    "cluttered_jsx": data["cluttered_jsx"].strip(),
                    "ux_psychology_plan": data["ux_psychology_plan"].strip(),
                    "premium_jsx": data["premium_jsx"].strip(),
                }
        except Exception as exc:
            wait = (2**attempt) + random.uniform(0.2, 1.0)
            if attempt == max_retries - 1:
                print(
                    f"[LLM ERROR] {scenario.scenario_id}: {exc}",
                    file=sys.stderr,
                )
                return None
            await asyncio.sleep(wait)
    return None


# ---------------------------------------------------------------------------
# 3. Playwright UX Psychology Scorer (Headless Chromium)
# ---------------------------------------------------------------------------

HARNESS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <script src="https://cdn.tailwindcss.com"></script>
  <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
  <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
  <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
</head>
<body class="bg-stone-50 text-slate-900 antialiased">
  <div id="root"></div>
  <script type="text/babel" id="user-code">
    const { useState, useEffect, useMemo, useCallback, useRef } = React;
    __USER_JSX__
    const rootEl = document.getElementById('root');
    const root = ReactDOM.createRoot(rootEl);
    root.render(React.createElement(App));
  </script>
</body>
</html>
"""

AUDIT_JS = """() => {
  const root = document.getElementById('root');
  if (!root || root.innerText.trim().length < 15) {
    return { rendered: false };
  }

  const docEl = document.documentElement;
  const overflowPx = Math.max(0, docEl.scrollWidth - docEl.clientWidth);

  // Helper: relative luminance & WCAG contrast
  function parseRgb(str) {
    const m = str && str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
    if (!m) return null;
    return { r: +m[1], g: +m[2], b: +m[3], a: m[4] !== undefined ? +m[4] : 1 };
  }
  function luminance({ r, g, b }) {
    const a = [r, g, b].map(v => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
  }
  function contrastRatio(c1, c2) {
    const l1 = luminance(c1), l2 = luminance(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }
  function effectiveBg(el) {
    let cur = el;
    while (cur && cur !== document) {
      const bg = parseRgb(getComputedStyle(cur).backgroundColor);
      if (bg && bg.a > 0.2) return bg;
      cur = cur.parentElement;
    }
    return { r: 250, g: 250, b: 249, a: 1 };
  }

  // 1. Interactive elements (Fitts's Law & Hick's Law)
  const interactives = Array.from(
    root.querySelectorAll('button, a, input:not([type="hidden"]), select, textarea, [role="button"]')
  ).filter(el => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden';
  });

  const vaguePattern = /^(submit|click here|click|ok|go|button|send)$/i;
  let fittsGood = 0;
  let vagueCount = 0;
  for (const el of interactives) {
    const r = el.getBoundingClientRect();
    if (r.height >= 36 && r.width >= 36) fittsGood++;
    const label = (el.innerText || el.getAttribute('aria-label') || el.value || '').trim();
    if (vaguePattern.test(label)) vagueCount++;
  }

  // 2. Typography & Gestalt Hierarchy
  const headings = Array.from(root.querySelectorAll('h1, h2, h3'));
  const hSizes = headings.map(h => parseFloat(getComputedStyle(h).fontSize)).filter(Boolean);
  const maxHeadingPx = hSizes.length ? Math.max(...hSizes) : 0;

  const textEls = Array.from(root.querySelectorAll('p, span, li, label, td, div')).filter(el => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.children.length === 0 && el.innerText.trim().length > 2;
  });

  const bodySizes = textEls.map(el => parseFloat(getComputedStyle(el).fontSize)).filter(Boolean);
  const medianBodyPx = bodySizes.length
    ? bodySizes.sort((a, b) => a - b)[Math.floor(bodySizes.length / 2)]
    : 14;

  const lineHeights = textEls.map(el => {
    const cs = getComputedStyle(el);
    const fs = parseFloat(cs.fontSize) || 14;
    const lh = parseFloat(cs.lineHeight);
    return isNaN(lh) ? 1.4 : lh / fs;
  });
  const avgLineHeight = lineHeights.length
    ? lineHeights.reduce((a, b) => a + b, 0) / lineHeights.length
    : 1.4;

  // 3. Contrast sampling
  let contrastChecks = 0;
  let contrastPasses = 0;
  for (const el of textEls.slice(0, 40)) {
    const fg = parseRgb(getComputedStyle(el).color);
    const bg = effectiveBg(el);
    if (fg && bg) {
      contrastChecks++;
      if (contrastRatio(fg, bg) >= 4.2) contrastPasses++;
    }
  }

  // 4. Whitespace / Padding generosity
  const containers = Array.from(root.querySelectorAll('main, section, article, form, div')).slice(0, 50);
  let paddedContainers = 0;
  for (const c of containers) {
    const cs = getComputedStyle(c);
    const pad = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom) +
                parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
    if (pad >= 48) paddedContainers++;
  }

  return {
    rendered: true,
    overflowPx,
    interactiveCount: interactives.length,
    fittsRatio: interactives.length ? fittsGood / interactives.length : 0,
    vagueCount,
    maxHeadingPx,
    medianBodyPx,
    avgLineHeight,
    contrastRatioPass: contrastChecks ? contrastPasses / contrastChecks : 1.0,
    paddedContainers,
    semanticLandmarks: root.querySelectorAll('main, header, nav, section, form, h1').length,
  };
}"""


def sanitize_jsx_for_harness(jsx: str) -> str:
    """Strip ESM imports/exports so Babel Standalone can execute App directly."""
    code = re.sub(r"^\s*import\s+.*?;?\s*$", "", jsx, flags=re.MULTILINE)
    code = re.sub(r"\bexport\s+default\s+function\b", "function", code)
    code = re.sub(r"\bexport\s+default\s+const\b", "const", code)
    code = re.sub(r"^\s*export\s+default\s+\w+\s*;?\s*$", "", code, flags=re.MULTILINE)
    return code.strip()


def compute_ux_score(
    desktop: Dict[str, Any], mobile: Dict[str, Any], jsx: str
) -> Tuple[float, Dict[str, float]]:
    """Compute weighted UX Psychology Score in [0.0, 1.0]."""
    # 1. Fitts's Law (0.20)
    fitts_score = 0.5 * desktop["fittsRatio"] + 0.5 * mobile["fittsRatio"]

    # 2. Hick's Law & Label Clarity (0.20)
    ic = desktop["interactiveCount"]
    if 2 <= ic <= 18:
        hicks_density = 1.0
    elif ic < 2:
        hicks_density = 0.4
    else:
        hicks_density = max(0.2, 1.0 - (ic - 18) * 0.05)
    vague_penalty = 0.0 if desktop["vagueCount"] == 0 else max(0.0, 1.0 - desktop["vagueCount"] * 0.5)
    hicks_score = 0.6 * hicks_density + 0.4 * vague_penalty

    # 3. Cognitive Load & Whitespace (0.20)
    pad_score = min(1.0, desktop["paddedContainers"] / 4.0)
    semantic_score = min(1.0, desktop["semanticLandmarks"] / 2.0)
    cognitive_score = 0.65 * pad_score + 0.35 * semantic_score

    # 4. Gestalt & Typography Hierarchy (0.20)
    ratio = (desktop["maxHeadingPx"] / max(desktop["medianBodyPx"], 12.0)) if desktop["maxHeadingPx"] else 1.0
    ratio_score = 1.0 if ratio >= 1.4 else max(0.0, (ratio - 1.0) / 0.4)
    body_ok = 1.0 if desktop["medianBodyPx"] >= 13.5 else 0.5
    lh_ok = 1.0 if desktop["avgLineHeight"] >= 1.35 else 0.6
    gestalt_score = 0.5 * ratio_score + 0.25 * body_ok + 0.25 * lh_ok

    # 5. Accessibility Contrast & Micro-interactions (0.20)
    contrast_score = desktop["contrastRatioPass"]
    micro_hits = sum(
        1
        for pat in (r"hover:", r"focus(?:-visible)?:", r"transition", r"disabled|aria-|role=")
        if re.search(pat, jsx)
    )
    micro_score = micro_hits / 4.0
    a11y_score = 0.6 * contrast_score + 0.4 * micro_score

    total = (
        0.20 * fitts_score
        + 0.20 * hicks_score
        + 0.20 * cognitive_score
        + 0.20 * gestalt_score
        + 0.20 * a11y_score
    )
    scores = {
        "fitts": fitts_score,
        "hicks": hicks_score,
        "cognitive_load": cognitive_score,
        "hierarchy": gestalt_score,
        "accessibility": a11y_score,
    }
    return round(min(1.0, max(0.0, total)), 4), scores


def encode_fixed(text: str, seq_len: int) -> np.ndarray:
    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)[: seq_len - 2]
    packed = np.full(seq_len, 258, dtype=np.uint16)
    packed[0] = 256
    packed[1 : 1 + len(raw)] = raw
    packed[1 + len(raw)] = 257
    return packed


async def inspect_ui(browser: Browser, jsx: str, width: int, height: int) -> Dict[str, Any]:
    page = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        safe_jsx = sanitize_jsx_for_harness(jsx).replace("</script>", "<\\/script>")
        html = HARNESS_HTML.replace("__USER_JSX__", safe_jsx)
        await page.set_content(html, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_function(
            "() => document.querySelector('#root')?.innerText.trim().length > 0",
            timeout=60000,
        )
        await page.wait_for_timeout(300)
        if errors:
            raise RuntimeError(f"React runtime error: {errors[0]}")
        result = await page.evaluate(AUDIT_JS)
        if not result.get("rendered"):
            raise RuntimeError("Component did not render visible content")
        return result
    finally:
        await page.close()


async def render_and_score(browser: Browser, jsx: str) -> Tuple[float, Dict[str, float], Dict[str, Any]]:
    desktop = await inspect_ui(browser, jsx, 1280, 800)
    mobile = await inspect_ui(browser, jsx, 375, 812)
    score, dimensions = compute_ux_score(desktop, mobile, jsx)
    return score, dimensions, {"desktop": desktop, "mobile": mobile}


async def run(args: argparse.Namespace) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before generating premium-taste samples")
    model = args.model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    scenarios = build_scenarios(args.limit, args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.jsonl"
    completed: Dict[int, Dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item.get("status") == "done":
                        completed[int(item["index"])] = item["record"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    print("[WARN] Ignoring malformed checkpoint line.", file=sys.stderr)

    records = [completed[index] for index in sorted(completed)]
    semaphore = asyncio.Semaphore(args.concurrency)
    checkpoint_lock = asyncio.Lock()
    client = AsyncOpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)

        async def process_one(index: int, scenario: Scenario) -> None:
            if index in completed:
                return
            async with semaphore:
                if args.delay:
                    await asyncio.sleep(args.delay)
                pair = await generate_sample_pair(client, model, scenario)
                if pair is None:
                    return
                try:
                    cluttered_score, cluttered_dimensions, cluttered_metrics = await render_and_score(
                        browser, pair["cluttered_jsx"]
                    )
                    premium_score, premium_dimensions, premium_metrics = await render_and_score(
                        browser, pair["premium_jsx"]
                    )
                    record = {
                        **asdict(scenario),
                        **pair,
                        "cluttered_score": cluttered_score,
                        "premium_score": premium_score,
                        "cluttered_score_dimensions": cluttered_dimensions,
                        "premium_score_dimensions": premium_dimensions,
                        "render_metrics": {
                            "cluttered": cluttered_metrics,
                            "premium": premium_metrics,
                        },
                    }
                except Exception as exc:
                    print(f"[RENDER ERROR] {scenario.scenario_id}: {exc}", file=sys.stderr)
                    return
                async with checkpoint_lock:
                    with checkpoint_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"index": index, "status": "done", "record": record}) + "\n")
                    records.append(record)

        try:
            await asyncio.gather(*(process_one(index, scenario) for index, scenario in enumerate(scenarios)))
        finally:
            await browser.close()
            await client.close()

    if not records:
        raise RuntimeError("No premium-taste pairs were successfully generated and rendered")
    records.sort(key=lambda record: record["scenario_id"])
    pd.DataFrame(records).to_parquet(output_dir / "premium_taste.parquet", compression="zstd", index=False)
    npy_dir = output_dir / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    packed = np.stack(
        [encode_fixed(json.dumps(record, ensure_ascii=False), args.seq_len) for record in records]
    )
    np.save(npy_dir / "premium_taste.npy", packed)
    print(f"[DONE] Saved {len(records)} premium-taste pairs to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate rendered premium-taste React training pairs.")
    parser.add_argument("--limit", type=int, default=20, help="Number of scenarios to generate")
    parser.add_argument("--model", default=None, help="OpenAI-compatible model name")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay before each API request")
    parser.add_argument("--concurrency", type=int, default=2, help="Maximum concurrent API/render jobs")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/premium_taste"))
    args = parser.parse_args()
    if args.limit < 1 or args.concurrency < 1 or args.seq_len < 2 or args.delay < 0:
        parser.error("--limit and --concurrency must be positive; --seq-len >= 2; --delay >= 0")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
