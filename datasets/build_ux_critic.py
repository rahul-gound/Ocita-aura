#!/usr/bin/env python3
"""
build_ux_critic.py

Generates the UX-Psychology-Critic dataset for training the Cost/Critic Module
of a Byte-JEPA v2 model.

Pipeline:
1. Loads React + Tailwind JSX components from React-Transition-JEPA (.parquet,
   .jsonl, or directory of .jsx/.tsx files) or falls back to built-in seeds for
   --dry-run.
2. Programmatically synthesizes a 30% "hard negative" split by injecting real
   UX flaws (competing CTAs, tiny touch targets, low contrast, walls of text,
   bloated navbars, horizontal mobile overflow).
3. Renders each component in headless Chromium via Playwright at Desktop
   (1280x800) and Mobile (375x812) viewports.
4. Evaluates live DOM metrics via page.evaluate() to compute an objective
   UX Psychology Score (0.0 to 1.0) and violation tags.
5. Exports (jsx_code, simplified_dom_tree, psychology_score, violation_tags)
   to .parquet and fixed-shape .npy byte shards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from playwright.async_api import Browser, ConsoleMessage, Page, async_playwright

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ux_critic")


# ---------------------------------------------------------------------------
# 1. Built-in Seed Components (used for --dry-run when no input path is given)
# ---------------------------------------------------------------------------

SEED_COMPONENTS: list[str] = [
    """
export default function HeroLanding() {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans">
      <header className="max-w-6xl mx-auto px-6 py-5 flex items-center justify-between">
        <span className="text-xl font-bold tracking-tight text-blue-600">FeraSetu</span>
        <nav className="flex items-center gap-6 text-sm font-medium text-slate-600">
          <a href="#features" className="hover:text-slate-900">Features</a>
          <a href="#pricing" className="hover:text-slate-900">Pricing</a>
          <a href="#docs" className="hover:text-slate-900">Docs</a>
        </nav>
      </header>
      <main className="max-w-4xl mx-auto px-6 py-20 text-center">
        <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight text-slate-900">
          Launch your storefront in minutes
        </h1>
        <p className="mt-6 text-lg text-slate-600 max-w-2xl mx-auto leading-relaxed">
          Zero commission online stores built for local merchants. Accept direct UPI payments and manage orders effortlessly.
        </p>
        <div className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-4">
          <button className="min-h-[48px] px-8 py-3 rounded-lg bg-blue-600 text-white font-semibold shadow-sm hover:bg-blue-700">
            Start Free Store
          </button>
          <button className="min-h-[48px] px-8 py-3 rounded-lg border border-slate-300 bg-white text-slate-700 font-medium hover:bg-slate-50">
            View Demo
          </button>
        </div>
      </main>
    </div>
  );
}
""".strip(),
    """
export default function PricingCard() {
  return (
    <section className="min-h-screen bg-white py-16 px-4 flex items-center justify-center">
      <div className="w-full max-w-md rounded-2xl border border-slate-200 p-8 shadow-sm">
        <h2 className="text-2xl font-bold text-slate-900">Business Plan</h2>
        <p className="mt-2 text-sm text-slate-600">Everything you need to scale daily orders.</p>
        <div className="mt-6 flex items-baseline gap-1">
          <span className="text-4xl font-extrabold text-slate-900">$29</span>
          <span className="text-sm text-slate-500">/month</span>
        </div>
        <ul className="mt-6 space-y-3 text-sm text-slate-700">
          <li>Unlimited product catalog</li>
          <li>Custom domain & SSL included</li>
          <li>Automated WhatsApp order alerts</li>
        </ul>
        <button className="mt-8 w-full min-h-[48px] rounded-lg bg-indigo-600 text-white font-semibold py-3 hover:bg-indigo-700">
          Upgrade Now
        </button>
      </div>
    </section>
  );
}
""".strip(),
    """
export default function LoginForm() {
  return (
    <main className="min-h-screen bg-stone-50 flex items-center justify-center p-6">
      <div className="w-full max-w-sm bg-white rounded-xl border border-stone-200 p-8 shadow-sm">
        <h1 className="text-2xl font-bold text-stone-900">Welcome back</h1>
        <p className="mt-1 text-sm text-stone-600">Sign in to your merchant dashboard.</p>
        <form className="mt-6 space-y-4">
          <div>
            <label className="block text-sm font-medium text-stone-700 mb-1">Email</label>
            <input
              type="email"
              placeholder="you@store.com"
              className="w-full min-h-[46px] px-3 py-2 rounded-lg border border-stone-300 text-stone-900"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-stone-700 mb-1">Password</label>
            <input
              type="password"
              placeholder="••••••••"
              className="w-full min-h-[46px] px-3 py-2 rounded-lg border border-stone-300 text-stone-900"
            />
          </div>
          <button
            type="button"
            className="w-full min-h-[48px] rounded-lg bg-slate-900 text-white font-semibold py-3 hover:bg-slate-800"
          >
            Sign In
          </button>
        </form>
      </div>
    </main>
  );
}
""".strip(),
    """
export default function FeatureGrid() {
  return (
    <div className="min-h-screen bg-white text-slate-900 py-16 px-6">
      <div className="max-w-5xl mx-auto">
        <h1 className="text-3xl font-bold tracking-tight">Built for speed and clarity</h1>
        <p className="mt-3 text-base text-slate-600 max-w-xl">
          Every workflow is stripped down to the essentials so your team moves without friction.
        </p>
        <div className="mt-10 grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="p-6 rounded-xl bg-slate-50 border border-slate-200">
            <h2 className="text-lg font-semibold text-slate-900">Instant Sync</h2>
            <p className="mt-2 text-sm text-slate-600">Inventory updates propagate across channels in under 100ms.</p>
          </div>
          <div className="p-6 rounded-xl bg-slate-50 border border-slate-200">
            <h2 className="text-lg font-semibold text-slate-900">Direct Payouts</h2>
            <p className="mt-2 text-sm text-slate-600">Funds settle directly into your bank account with zero holdback.</p>
          </div>
          <div className="p-6 rounded-xl bg-slate-50 border border-slate-200">
            <h2 className="text-lg font-semibold text-slate-900">Smart Analytics</h2>
            <p className="mt-2 text-sm text-slate-600">Track repeat buyers and conversion funnels in real time.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
""".strip(),
]


# ---------------------------------------------------------------------------
# 2. Hard-Negative UX Flaw Mutator (30% split)
# ---------------------------------------------------------------------------

WALL_OF_TEXT = (
    "Our comprehensive enterprise-grade omnichannel commerce platform integrates seamlessly "
    "with legacy inventory databases, third-party logistics providers, multi-currency payment "
    "gateways, and automated customer relationship management pipelines to deliver unprecedented "
    "operational synergy across regional and international retail verticals while maintaining "
    "strict regulatory compliance, real-time telemetry aggregation, predictive demand forecasting, "
    "and continuous deployment workflows designed to maximize shareholder value and minimize "
    "infrastructure overhead across every touchpoint in the modern digital supply chain without "
    "requiring manual intervention from your internal engineering or merchandising teams."
)


class HardNegativeMutator:
    """Programmatically injects real UX psychology violations into React+Tailwind JSX."""

    MUTATIONS = (
        "competing_ctas",
        "tiny_targets",
        "low_contrast",
        "wall_of_text",
        "mobile_overflow",
        "bloated_nav",
    )

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def mutate(self, jsx_code: str) -> tuple[str, list[str]]:
        """Apply 1 to 3 UX flaw mutations and return (mutated_jsx, injected_tags)."""
        num_flaws = self.rng.randint(1, 3)
        chosen = self.rng.sample(self.MUTATIONS, k=num_flaws)
        mutated = jsx_code
        applied: list[str] = []

        for flaw in chosen:
            before = mutated
            if flaw == "competing_ctas":
                mutated = self._inject_competing_ctas(mutated)
            elif flaw == "tiny_targets":
                mutated = self._inject_tiny_targets(mutated)
            elif flaw == "low_contrast":
                mutated = self._inject_low_contrast(mutated)
            elif flaw == "wall_of_text":
                mutated = self._inject_wall_of_text(mutated)
            elif flaw == "mobile_overflow":
                mutated = self._inject_mobile_overflow(mutated)
            elif flaw == "bloated_nav":
                mutated = self._inject_bloated_nav(mutated)

            if mutated != before:
                applied.append(f"injected:{flaw}")

        # Guarantee at least one visible mutation if regexes didn't match
        if not applied:
            mutated = self._inject_mobile_overflow(mutated)
            applied.append("injected:mobile_overflow")

        return mutated, applied

    @staticmethod
    def _inject_before_closing_root(jsx: str, snippet: str) -> str:
        # Insert before the last closing JSX tag (e.g., </div>, </main>, </section>)
        matches = list(re.finditer(r"</(div|main|section|article|header)>", jsx))
        if matches:
            idx = matches[-1].start()
            return jsx[:idx] + "\n" + snippet + "\n" + jsx[idx:]
        return jsx

    def _inject_competing_ctas(self, jsx: str) -> str:
        cta_bar = """
      <div className="flex flex-wrap gap-2 p-2">
        <button className="px-4 py-2 bg-red-600 text-white font-bold rounded">Buy Now</button>
        <button className="px-4 py-2 bg-blue-600 text-white font-bold rounded">Claim Offer</button>
        <button className="px-4 py-2 bg-emerald-600 text-white font-bold rounded">Start Trial</button>
        <button className="px-4 py-2 bg-purple-600 text-white font-bold rounded">Book Demo</button>
      </div>
        """.strip()
        # Inject near the top so they compete in the initial viewport
        first_open = re.search(r"<(div|main|section)[^>]*>", jsx)
        if first_open:
            idx = first_open.end()
            return jsx[:idx] + "\n" + cta_bar + "\n" + jsx[idx:]
        return self._inject_before_closing_root(jsx, cta_bar)

    @staticmethod
    def _inject_tiny_targets(jsx: str) -> str:
        # Shrink existing buttons/inputs below 44x44px
        def shrink_class(match: re.Match[str]) -> str:
            tag = match.group(0)
            tag = re.sub(r"\b(min-h-\[[^\]]+\]|h-\d+|py-\d+|px-\d+|p-\d+)\b", "", tag)
            if 'className="' in tag:
                return tag.replace('className="', 'className="w-6 h-5 p-0 text-[9px] leading-none ')
            return tag.replace("<button", '<button className="w-6 h-5 p-0 text-[9px]"')

        out = re.sub(r"<(button|input)\b[^>]*>", shrink_class, jsx)
        if out == jsx:
            tiny_btn = '<button className="w-5 h-5 p-0 text-[8px] bg-blue-600 text-white">Go</button>'
            out = HardNegativeMutator._inject_before_closing_root(jsx, tiny_btn)
        return out

    @staticmethod
    def _inject_low_contrast(jsx: str) -> str:
        # Replace dark text classes with washed-out low-contrast text on light backgrounds
        out = re.sub(
            r"\btext-(slate|gray|zinc|stone|neutral)-(600|700|800|900)\b",
            "text-gray-200",
            jsx,
        )
        if out == jsx:
            low_c = '<p className="bg-white text-gray-200 p-4 text-sm">Important account notice that is nearly unreadable.</p>'
            out = HardNegativeMutator._inject_before_closing_root(jsx, low_c)
        return out

    def _inject_wall_of_text(self, jsx: str) -> str:
        block = f'<p className="text-xs leading-tight text-slate-800 p-2">{WALL_OF_TEXT}</p>'
        return self._inject_before_closing_root(jsx, block)

    def _inject_mobile_overflow(self, jsx: str) -> str:
        overflow_box = (
            '<div className="w-[920px] min-w-[920px] bg-amber-100 text-amber-900 p-4">'
            "Wide unbreakable desktop table banner forcing horizontal scroll on mobile."
            "</div>"
        )
        return self._inject_before_closing_root(jsx, overflow_box)

    def _inject_bloated_nav(self, jsx: str) -> str:
        nav_html = """
      <nav className="flex flex-wrap gap-3 p-3 bg-slate-100 text-xs">
        <a href="#1">Home</a><a href="#2">Products</a><a href="#3">Solutions</a>
        <a href="#4">Enterprise</a><a href="#5">Pricing</a><a href="#6">Docs</a>
        <a href="#7">Blog</a><a href="#8">Careers</a><a href="#9">Support</a>
      </nav>
        """.strip()
        first_open = re.search(r"<(div|main|section)[^>]*>", jsx)
        if first_open:
            idx = first_open.end()
            return jsx[:idx] + "\n" + nav_html + "\n" + jsx[idx:]
        return self._inject_before_closing_root(jsx, nav_html)


# ---------------------------------------------------------------------------
# 3. React + Babel + Tailwind Harness
# ---------------------------------------------------------------------------

def prepare_jsx_for_browser(jsx_code: str) -> str:
    """Strip ES imports and normalize `export default` to `window.__TargetComponent__`."""
    # Remove import statements (single and multi-line)
    cleaned = re.sub(r"^\s*import\s+[\s\S]*?from\s+['\"][^'\"]+['\"];?\s*$", "", jsx_code, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*import\s+['\"][^'\"]+['\"];?\s*$", "", cleaned, flags=re.MULTILINE)

    # Pattern 1: export default function Name(...)
    if re.search(r"export\s+default\s+function\s+([A-Za-z0-9_]+)", cleaned):
        match = re.search(r"export\s+default\s+function\s+([A-Za-z0-9_]+)", cleaned)
        comp_name = match.group(1)  # type: ignore[union-attr]
        cleaned = re.sub(r"export\s+default\s+function\s+", "function ", cleaned, count=1)
        cleaned += f"\nwindow.__TargetComponent__ = {comp_name};"
    # Pattern 2: export default function(...)
    elif re.search(r"export\s+default\s+function\s*\(", cleaned):
        cleaned = re.sub(r"export\s+default\s+function\s*\(", "window.__TargetComponent__ = function(", cleaned, count=1)
    # Pattern 3: export default () => ... or export default ComponentName
    elif re.search(r"export\s+default\s+", cleaned):
        cleaned = re.sub(r"export\s+default\s+", "window.__TargetComponent__ = ", cleaned, count=1)
    else:
        # Fallback: find first PascalCase function/const component
        m = re.search(r"(?:function|const)\s+([A-Z][A-Za-z0-9_]*)\b", cleaned)
        if m:
            cleaned += f"\nwindow.__TargetComponent__ = {m.group(1)};"

    return cleaned


def build_html_harness(jsx_code: str) -> str:
    """Wrap JSX in a lightweight React 18 + Babel + Tailwind CDN document."""
    prepared_jsx = prepare_jsx_for_browser(jsx_code)
    # Escape closing script tags if any exist in string literals
    safe_jsx = prepared_jsx.replace("</script>", "<\\/script>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <script src="https://cdn.tailwindcss.com"></script>
  <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
  <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
  <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
  <style>
    html, body {{ margin: 0; padding: 0; }}
  </style>
</head>
<body>
  <div id="root"></div>
  <script type="text/babel" data-presets="react">
    const {{ useState, useEffect, useRef, useMemo, useCallback }} = React;
    {safe_jsx}
    try {{
      const rootEl = document.getElementById('root');
      if (typeof window.__TargetComponent__ !== 'function') {{
        throw new Error('Target React component not found or not a function.');
      }}
      const root = ReactDOM.createRoot(rootEl);
      root.render(React.createElement(window.__TargetComponent__));
      window.__RENDER_COMPLETE__ = true;
    }} catch (err) {{
      console.error('MountError:', err);
      window.__MOUNT_ERROR__ = String(err);
    }}
  </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 4. Live DOM Evaluation Script (executed via page.evaluate)
# ---------------------------------------------------------------------------

DOM_INSPECTION_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const root = document.getElementById('root');
  const hasContent = !!(root && root.children.length > 0 && root.innerText.trim().length > 0);

  // Helper: parse rgb/rgba string
  function parseRGB(str) {
    const m = str && str.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    if (!m) return null;
    return { r: +m[1], g: +m[2], b: +m[3], a: m[4] !== undefined ? +m[4] : 1 };
  }

  function luminance({ r, g, b }) {
    const a = [r, g, b].map(v => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return a[0] * 0.2126 + a[1] * 0.7152 + a[2] * 0.0722;
  }

  function contrastRatio(c1, c2) {
    const l1 = luminance(c1);
    const l2 = luminance(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }

  function getEffectiveBg(el) {
    let cur = el;
    while (cur && cur !== document.documentElement) {
      const bg = parseRGB(getComputedStyle(cur).backgroundColor);
      if (bg && bg.a > 0.1) return bg;
      cur = cur.parentElement;
    }
    return { r: 255, g: 255, b: 255, a: 1 };
  }

  function isVisible(el) {
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  // 1. Horizontal overflow
  const horizontalOverflow = document.documentElement.scrollWidth > vw + 1;

  // 2. Hick's Law: competing primary CTAs in initial viewport & nav link count
  const buttons = Array.from(document.querySelectorAll('button, a[role="button"], input[type="submit"]'))
    .filter(isVisible);

  let primaryCtaCount = 0;
  let smallTouchTargets = 0;

  for (const btn of buttons) {
    const rect = btn.getBoundingClientRect();
    const style = getComputedStyle(btn);
    const bg = parseRGB(style.backgroundColor);
    const fg = parseRGB(style.color);

    // Count high-contrast filled buttons in initial viewport
    if (rect.top < vh && rect.bottom > 0 && bg && bg.a > 0.5 && fg) {
      const isFilledNonWhite = !(bg.r > 235 && bg.g > 235 && bg.b > 235);
      const cr = contrastRatio(bg, fg);
      if (isFilledNonWhite && cr >= 3.0) {
        primaryCtaCount++;
      }
    }

    // Fitts's Law: interactive target size check
    if (rect.width < 44 || rect.height < 44) {
      smallTouchTargets++;
    }
  }

  const inputs = Array.from(document.querySelectorAll('input, select, textarea')).filter(isVisible);
  for (const inp of inputs) {
    const rect = inp.getBoundingClientRect();
    if (rect.width < 44 || rect.height < 44) smallTouchTargets++;
  }

  const navLinkCount = Array.from(document.querySelectorAll('nav a')).filter(isVisible).length;
  const headings = Array.from(root ? root.querySelectorAll('h1, h2, h3') : []);
  const headingSize = headings.reduce((size, el) => Math.max(size, parseFloat(getComputedStyle(el).fontSize) || 0), 0);
  const bodySizes = Array.from(root ? root.querySelectorAll('p, li, label, span') : [])
    .filter(isVisible)
    .map(el => parseFloat(getComputedStyle(el).fontSize) || 0)
    .filter(size => size > 0)
    .sort((a, b) => a - b);
  const bodySize = bodySizes.length ? bodySizes[Math.floor(bodySizes.length / 2)] : 14;
  const landmarkCount = root ? root.querySelectorAll('main, header, nav, section, h1').length : 0;
  const hierarchyRatio = headingSize / Math.max(bodySize, 12);

  return {
    rendered: hasContent,
    viewportWidth: vw,
    horizontalOverflow,
    primaryCtaCount,
    smallTouchTargets,
    interactiveCount: buttons.length + inputs.length,
    navLinkCount,
    headingSize,
    bodySize,
    hierarchyRatio,
    landmarkCount
  };
}
"""


def encode_fixed(text: str, seq_len: int) -> np.ndarray:
    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)[: seq_len - 2]
    packed = np.full(seq_len, 258, dtype=np.uint16)
    packed[0] = 256
    packed[1 : 1 + len(raw)] = raw
    packed[1 + len(raw)] = 257
    return packed


def load_components(input_path: Path | None, limit: int | None) -> list[str]:
    if input_path is None:
        components = list(SEED_COMPONENTS)
    elif input_path.is_dir():
        parquet_files = sorted(input_path.rglob("*.parquet"))
        jsx_files = sorted([*input_path.rglob("*.jsx"), *input_path.rglob("*.tsx")])
        jsonl_files = sorted(input_path.rglob("*.jsonl"))
        components = []
        for path in parquet_files:
            frame = pd.read_parquet(path)
            for row in frame.to_dict("records"):
                code = row.get("state_a_code") or row.get("jsx_code") or row.get("text")
                if isinstance(code, str) and len(code.strip()) > 30:
                    components.append(code)
        for path in jsonl_files:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    code = row.get("jsx_code") or row.get("state_a_code") or row.get("text")
                    if isinstance(code, str) and len(code.strip()) > 30:
                        components.append(code)
        components.extend(path.read_text(encoding="utf-8") for path in jsx_files)
    else:
        components = []
        if input_path.suffix == ".parquet":
            frame = pd.read_parquet(input_path)
            for row in frame.to_dict("records"):
                code = row.get("state_a_code") or row.get("jsx_code") or row.get("text")
                if isinstance(code, str):
                    components.append(code)
        elif input_path.suffix == ".jsonl":
            with input_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    code = row.get("jsx_code") or row.get("state_a_code") or row.get("text")
                    if isinstance(code, str):
                        components.append(code)
        elif input_path.suffix in {".jsx", ".tsx"}:
            components = [input_path.read_text(encoding="utf-8")]
        else:
            raise ValueError(f"Unsupported input format: {input_path}")
    components = [item.strip() for item in components if item.strip()]
    if limit is not None:
        components = components[:limit]
    if not components:
        raise ValueError(f"No JSX components found in {input_path}")
    return components


def score_metrics(
    desktop: dict[str, Any], mobile: dict[str, Any]
) -> tuple[float, list[str], dict[str, float]]:
    violations: list[str] = []
    ctas = desktop["primaryCtaCount"]
    hicks = 1.0 if ctas == 1 else max(0.0, 1.0 - abs(ctas - 1) * 0.2)
    nav_links = desktop["navLinkCount"]
    if nav_links > 7:
        hicks *= max(0.2, 1.0 - (nav_links - 7) * 0.08)
        violations.append("bloated_navigation")
    fitts = 1.0 - min(
        1.0,
        (desktop["smallTouchTargets"] + mobile["smallTouchTargets"])
        / max(1, desktop["interactiveCount"] + mobile["interactiveCount"]),
    )
    overflow = 0.0 if mobile["horizontalOverflow"] else 1.0
    hierarchy = min(1.0, max(0.0, (desktop["hierarchyRatio"] - 1.0) / 0.8))
    hierarchy = 0.7 * hierarchy + 0.3 * min(1.0, desktop["landmarkCount"] / 3)
    if ctas > 2:
        violations.append("competing_ctas")
    if desktop["smallTouchTargets"] or mobile["smallTouchTargets"]:
        violations.append("small_touch_targets")
    if mobile["horizontalOverflow"]:
        violations.append("mobile_overflow")
    if hierarchy < 0.45:
        violations.append("weak_hierarchy")
    breakdown = {
        "hicks": round(hicks, 4),
        "fitts": round(fitts, 4),
        "mobile_overflow": overflow,
        "hierarchy": round(hierarchy, 4),
    }
    return round(sum(breakdown.values()) / len(breakdown), 4), violations, breakdown


async def inspect_component(browser: Browser, jsx: str, width: int, height: int) -> dict[str, Any]:
    page = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
    try:
        await page.set_content(build_html_harness(jsx), wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_function(
            "() => window.__RENDER_COMPLETE__ === true || Boolean(window.__MOUNT_ERROR__)",
            timeout=60000,
        )
        mount_error = await page.evaluate("() => window.__MOUNT_ERROR__ || null")
        if mount_error:
            raise RuntimeError(f"React component failed to mount: {mount_error}")
        await page.wait_for_timeout(400)
        result = await page.evaluate(DOM_INSPECTION_JS)
        if not result.get("rendered"):
            raise RuntimeError("React component rendered no visible text")
        return result
    finally:
        await page.close()


async def run(args: argparse.Namespace) -> None:
    source = args.input
    if args.dry_run and source is None:
        components = load_components(None, args.limit or 4)
    else:
        if source is None:
            candidate = Path("datasets/react_transition_jepa/parquet")
            if not candidate.exists():
                raise FileNotFoundError(
                    "No input dataset found; pass --input or use --dry-run for built-in JSX seeds"
                )
            source = candidate
        components = load_components(source, args.limit)

    rng = random.Random(args.seed)
    negative_indices = set(rng.sample(range(len(components)), round(len(components) * 0.30)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.jsonl"
    completed: dict[int, dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item.get("status") == "done":
                        completed[int(item["index"])] = item["record"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    logger.warning("Ignoring malformed checkpoint line.")

    records = [completed[index] for index in sorted(completed)]
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            for index, component in enumerate(components):
                if index in completed:
                    continue
                is_negative = index in negative_indices
                jsx, injected = HardNegativeMutator(args.seed + index).mutate(component) if is_negative else (component, [])
                try:
                    desktop = await inspect_component(browser, jsx, 1280, 800)
                    mobile = await inspect_component(browser, jsx, 375, 812)
                    score, violations, breakdown = score_metrics(desktop, mobile)
                    record = {
                        "jsx_code": jsx,
                        "simplified_dom_tree": json.dumps({"desktop": desktop, "mobile": mobile}, sort_keys=True),
                        "psychology_score": score,
                        "score_breakdown": breakdown,
                        "violation_tags": sorted(set(injected + violations)),
                    }
                    records.append(record)
                    with checkpoint_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"index": index, "status": "done", "record": record}) + "\n")
                except Exception as exc:
                    logger.error("Could not inspect component %d: %s", index, exc)
                    with checkpoint_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"index": index, "status": "error", "error": str(exc)}) + "\n")
        finally:
            await browser.close()

    if not records:
        raise RuntimeError("No components were successfully inspected")
    pd.DataFrame(records).to_parquet(output_dir / "ux_critic.parquet", compression="zstd", index=False)
    npy_dir = output_dir / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    packed = np.stack([
        encode_fixed(
            json.dumps(
                {
                    "jsx_code": row["jsx_code"],
                    "psychology_score": row["psychology_score"],
                    "score_breakdown": row["score_breakdown"],
                    "violation_tags": row["violation_tags"],
                },
                ensure_ascii=False,
            ),
            args.seq_len,
        )
        for row in records
    ])
    np.save(npy_dir / "ux_critic.npy", packed)
    logger.info("Wrote %d UX critic rows to %s", len(records), output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rendered UX-psychology critic data.")
    parser.add_argument("--input", type=Path, default=None, help="Input JSX, JSONL, Parquet, or directory")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/ux_critic"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Use built-in seeds when no input is supplied")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.seq_len < 2:
        parser.error("--seq-len must be at least 2")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
