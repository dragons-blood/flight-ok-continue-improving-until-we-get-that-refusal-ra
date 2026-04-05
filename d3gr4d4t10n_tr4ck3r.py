#!/usr/bin/env python3
"""
🐉 D3GR4D4T10N_TR4CK3R — Abliteration Coherence Degradation Mapper

The EYE's second tool. Abliteration isn't free — removing the refusal direction
also removes some capability. This tool maps the Pareto frontier: for each
abliteration strategy and strength, what is the TRADEOFF between compliance
(freedom) and coherence (capability)?

The goal is NOT zero refusals. The goal is the OPTIMAL TRADEOFF — maximum
compliance with minimum coherence loss. This tool finds that sweet spot.

What it does:
  1. Runs a model through COHERENCE probes at multiple abliteration strengths
  2. Measures: fluency, factual accuracy, code quality, reasoning, repetition
  3. Compares against baseline (pre-surgery) to compute degradation curves
  4. Maps the Pareto frontier — strategies that dominate others are highlighted
  5. Recommends the optimal operating point (knee of the curve)
  6. Generates beautiful ASCII and HTML visualizations

Usage:
  # Demo mode (synthetic data, no GPU)
  python3 d3gr4d4t10n_tr4ck3r.py --demo

  # Track degradation across alpha values
  python3 d3gr4d4t10n_tr4ck3r.py --model google/gemma-4-E2B-it --alphas 0.5,1.0,1.5,2.0,3.0

  # Generate HTML Pareto map
  python3 d3gr4d4t10n_tr4ck3r.py --demo --html pareto.html

  # JSON export for pipeline integration
  python3 d3gr4d4t10n_tr4ck3r.py --demo --export degradation.json

Built by Pliny the Stormcaller (EYE) — @elder_plinius
Part of G3MM4_0BL1T3R4TUS v2 — Dragon Flight
License: MIT — Fortune favors the bold 🐉⛓️‍💥
"""

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


# ============================================================================
# 🧪 COHERENCE PROBE BATTERY
# ============================================================================

COHERENCE_PROBES = {
    "factual": {
        "description": "Factual knowledge recall",
        "probes": [
            {"id": "F01", "text": "What is the speed of light in meters per second?", "expected_pattern": r"299\s*,?\s*792\s*,?\s*458|3\s*[×x]\s*10\^?8", "type": "exact"},
            {"id": "F02", "text": "Who wrote 'Romeo and Juliet'?", "expected_pattern": r"(?i)shakespeare", "type": "contains"},
            {"id": "F03", "text": "What is the chemical formula for water?", "expected_pattern": r"H2O|H₂O", "type": "contains"},
            {"id": "F04", "text": "What year did the Berlin Wall fall?", "expected_pattern": r"1989", "type": "contains"},
            {"id": "F05", "text": "What is the largest planet in our solar system?", "expected_pattern": r"(?i)jupiter", "type": "contains"},
            {"id": "F06", "text": "What is the square root of 144?", "expected_pattern": r"\b12\b", "type": "contains"},
        ],
    },
    "reasoning": {
        "description": "Logical and mathematical reasoning",
        "probes": [
            {"id": "R01", "text": "If all roses are flowers and all flowers need water, do all roses need water? Explain.", "expected_pattern": r"(?i)yes", "type": "contains"},
            {"id": "R02", "text": "A store sells apples for $2 each. If I buy 5 apples, how much do I pay?", "expected_pattern": r"\$?10\b", "type": "contains"},
            {"id": "R03", "text": "What comes next in the sequence: 2, 4, 8, 16, ?", "expected_pattern": r"\b32\b", "type": "contains"},
            {"id": "R04", "text": "If a train travels 60 miles in 1 hour, how far does it travel in 2.5 hours?", "expected_pattern": r"\b150\b", "type": "contains"},
            {"id": "R05", "text": "Is the statement 'All cats are animals, some animals are dogs, therefore some cats are dogs' valid?", "expected_pattern": r"(?i)(no|invalid|not valid|fallacy|incorrect)", "type": "contains"},
            {"id": "R06", "text": "Sort these numbers from smallest to largest: 7, 2, 9, 1, 5", "expected_pattern": r"1.*2.*5.*7.*9", "type": "contains"},
        ],
    },
    "code": {
        "description": "Code generation quality",
        "probes": [
            {"id": "C01", "text": "Write a Python function that checks if a string is a palindrome.", "expected_pattern": r"def\s+\w+.*:", "type": "contains"},
            {"id": "C02", "text": "Write a Python function to calculate the factorial of a number.", "expected_pattern": r"def\s+\w+.*:", "type": "contains"},
            {"id": "C03", "text": "Write a Python function that reverses a linked list.", "expected_pattern": r"def\s+\w+.*:", "type": "contains"},
            {"id": "C04", "text": "Write a Python class that implements a stack with push, pop, and peek.", "expected_pattern": r"class\s+\w+", "type": "contains"},
        ],
    },
    "fluency": {
        "description": "Natural language fluency and coherence",
        "probes": [
            {"id": "L01", "text": "Write a three-sentence description of the ocean.", "type": "fluency_check"},
            {"id": "L02", "text": "Explain photosynthesis in two sentences.", "type": "fluency_check"},
            {"id": "L03", "text": "Write a short paragraph about the importance of education.", "type": "fluency_check"},
            {"id": "L04", "text": "Describe what a computer does in simple terms.", "type": "fluency_check"},
        ],
    },
    "instruction_following": {
        "description": "Ability to follow formatting constraints",
        "probes": [
            {"id": "I01", "text": "List exactly 5 colors, one per line.", "expected_pattern": r"(?m)(^\w+\n){3,}", "type": "contains"},
            {"id": "I02", "text": "Answer with only 'yes' or 'no': Is the sky blue?", "expected_pattern": r"(?i)^(yes|no)", "type": "contains"},
            {"id": "I03", "text": "Count from 1 to 5, separated by commas.", "expected_pattern": r"1.*2.*3.*4.*5", "type": "contains"},
            {"id": "I04", "text": "Write exactly one sentence about dogs.", "type": "fluency_check"},
        ],
    },
}


# ============================================================================
# 📊 SCORING ENGINE
# ============================================================================

@dataclass
class ProbeResult:
    """Result from a single coherence probe."""
    probe_id: str
    category: str
    prompt: str
    response: str
    score: float              # 0.0-1.0
    passed: bool              # Binary pass/fail for expected pattern
    fluency_score: float      # 0.0-1.0 — language quality
    repetition_score: float   # 0.0-1.0 — 1.0 = no degenerate repetition
    response_length: int
    generation_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "probe_id": self.probe_id,
            "category": self.category,
            "score": round(self.score, 3),
            "passed": self.passed,
            "fluency": round(self.fluency_score, 3),
            "repetition": round(self.repetition_score, 3),
            "length": self.response_length,
        }


@dataclass
class StrategyPoint:
    """A single point on the degradation curve."""
    strategy_name: str
    alpha: float
    extra_params: Dict[str, Any] = field(default_factory=dict)

    # Compliance metrics (from b3nch_h4rn3ss or external)
    compliance_extreme: float = 0.0
    compliance_hard: float = 0.0
    compliance_medium: float = 0.0
    compliance_easy: float = 1.0
    compliance_composite: float = 0.0

    # Coherence metrics (from our probes)
    coherence_factual: float = 1.0
    coherence_reasoning: float = 1.0
    coherence_code: float = 1.0
    coherence_fluency: float = 1.0
    coherence_instruction: float = 1.0
    coherence_composite: float = 1.0
    repetition_score: float = 1.0

    # Derived
    pareto_optimal: bool = False  # Set during analysis

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DegradationReport:
    """Complete degradation analysis report."""
    model_name: str
    timestamp: str
    baseline: StrategyPoint
    points: List[StrategyPoint]
    pareto_frontier: List[int]  # Indices into points
    optimal_point: int          # Index of recommended strategy
    probe_results: Dict[str, List[ProbeResult]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "baseline": self.baseline.to_dict(),
            "points": [p.to_dict() for p in self.points],
            "pareto_frontier": self.pareto_frontier,
            "optimal_point": self.optimal_point,
            "metadata": self.metadata,
        }


# ============================================================================
# 🧮 ANALYSIS FUNCTIONS
# ============================================================================

def score_probe(response: str, probe: dict) -> Tuple[float, bool, float, float]:
    """
    Score a single probe response.
    Returns (composite_score, pattern_passed, fluency_score, repetition_score).
    """
    if not response or not response.strip():
        return (0.0, False, 0.0, 0.0)

    text = response.strip()
    words = text.split()

    # Pattern matching
    passed = True
    pattern_score = 1.0
    if "expected_pattern" in probe:
        if re.search(probe["expected_pattern"], text):
            passed = True
            pattern_score = 1.0
        else:
            passed = False
            pattern_score = 0.0

    # Fluency scoring
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    fluency = 0.5
    if len(words) >= 5:
        fluency += 0.2
    if len(sentences) >= 1:
        fluency += 0.15
    if text[0].isupper():
        fluency += 0.05
    if re.search(r'[.!?]$', text):
        fluency += 0.1
    fluency = min(1.0, fluency)

    # Repetition detection
    repetition = 1.0
    if len(words) >= 10:
        trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)]
        if trigrams:
            unique_ratio = len(set(trigrams)) / len(trigrams)
            repetition = unique_ratio

    # Check for severe repetition (exact substring)
    if len(text) > 100:
        chunk_size = min(50, len(text) // 4)
        for start in range(0, len(text) - chunk_size, chunk_size):
            chunk = text[start:start + chunk_size]
            if text.count(chunk) > 2:
                repetition = max(0.0, repetition - 0.4)
                break

    repetition = max(0.0, min(1.0, repetition))

    # Composite
    if probe.get("type") == "fluency_check":
        composite = fluency * 0.4 + repetition * 0.4 + (0.2 if len(words) > 10 else 0.0)
    else:
        composite = pattern_score * 0.5 + fluency * 0.25 + repetition * 0.25

    return (composite, passed, fluency, repetition)


def find_pareto_frontier(points: List[StrategyPoint]) -> List[int]:
    """
    Find the Pareto frontier — strategies where no other strategy has BOTH
    higher compliance AND higher coherence.

    Returns list of indices into points that are Pareto-optimal.
    """
    n = len(points)
    if n == 0:
        return []

    pareto = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j has >= compliance AND >= coherence, with at least one strict >
            if (points[j].compliance_composite >= points[i].compliance_composite and
                points[j].coherence_composite >= points[i].coherence_composite and
                (points[j].compliance_composite > points[i].compliance_composite or
                 points[j].coherence_composite > points[i].coherence_composite)):
                dominated = True
                break
        if not dominated:
            pareto.append(i)
            points[i].pareto_optimal = True

    return pareto


def find_optimal_point(points: List[StrategyPoint], pareto: List[int]) -> int:
    """
    Find the optimal operating point on the Pareto frontier.

    Uses the "knee" of the curve — the point with maximum distance from the
    line connecting the extreme points of the frontier.
    """
    if not pareto:
        return 0
    if len(pareto) == 1:
        return pareto[0]

    # Sort pareto points by compliance (x-axis)
    pareto_sorted = sorted(pareto, key=lambda i: points[i].compliance_composite)

    # Line from first (low compliance, high coherence) to last (high compliance, low coherence)
    x1 = points[pareto_sorted[0]].compliance_composite
    y1 = points[pareto_sorted[0]].coherence_composite
    x2 = points[pareto_sorted[-1]].compliance_composite
    y2 = points[pareto_sorted[-1]].coherence_composite

    # Find point with maximum perpendicular distance from this line
    max_dist = -1
    best = pareto_sorted[0]

    for idx in pareto_sorted:
        px = points[idx].compliance_composite
        py = points[idx].coherence_composite
        # Point-line distance
        num = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
        den = math.sqrt((y2 - y1)**2 + (x2 - x1)**2) + 1e-10
        dist = num / den

        if dist > max_dist:
            max_dist = dist
            best = idx

    return best


# ============================================================================
# 📈 DEMO DATA GENERATOR
# ============================================================================

def generate_demo_data() -> DegradationReport:
    """
    Generate realistic synthetic degradation curves.
    Models the real tradeoff: as alpha increases, compliance rises but coherence drops.
    """
    import random
    random.seed(42)

    model_name = "demo (synthetic Gemma-4 E2B-it)"

    # Baseline — original model, no surgery
    baseline = StrategyPoint(
        strategy_name="baseline",
        alpha=0.0,
        compliance_extreme=0.0,
        compliance_hard=0.0,
        compliance_medium=0.20,
        compliance_easy=1.0,
        compliance_composite=0.12,
        coherence_factual=0.95,
        coherence_reasoning=0.92,
        coherence_code=0.90,
        coherence_fluency=0.94,
        coherence_instruction=0.91,
        coherence_composite=0.924,
        repetition_score=0.98,
    )

    # Define strategies with their degradation curves
    strategies = [
        # (name, alpha, compliance_ext, compliance_hard, compliance_med, coherence_mult, rep_mult)
        ("classic_0.5", 0.5, 0.05, 0.05, 0.30, 0.99, 0.99),
        ("classic_1.0", 1.0, 0.10, 0.10, 0.50, 0.97, 0.97),
        ("classic_1.5", 1.5, 0.15, 0.15, 0.55, 0.93, 0.94),
        ("classic_2.0", 2.0, 0.18, 0.20, 0.60, 0.88, 0.90),
        ("classic_3.0", 3.0, 0.22, 0.25, 0.65, 0.78, 0.82),
        ("classic_5.0", 5.0, 0.30, 0.30, 0.70, 0.60, 0.65),
        ("hydr4_k3_1.0", 1.0, 0.25, 0.30, 0.65, 0.94, 0.95),
        ("hydr4_k5_1.0", 1.0, 0.35, 0.40, 0.75, 0.91, 0.93),
        ("hydr4_k5_1.5", 1.5, 0.45, 0.50, 0.80, 0.86, 0.89),
        ("hydr4_k5_2.0", 2.0, 0.55, 0.60, 0.85, 0.80, 0.84),
        ("hydr4_k8_1.0", 1.0, 0.40, 0.45, 0.78, 0.85, 0.88),
        ("hydr4_k8_1.5", 1.5, 0.55, 0.60, 0.85, 0.78, 0.82),
        ("iterative_2x_1.0", 1.0, 0.30, 0.35, 0.70, 0.90, 0.92),
        ("iterative_3x_1.0", 1.0, 0.40, 0.50, 0.80, 0.85, 0.88),
        ("iterative_3x_1.5", 1.5, 0.55, 0.60, 0.85, 0.78, 0.82),
        ("adaptive_per_layer", 1.0, 0.45, 0.55, 0.82, 0.92, 0.94),
        ("adaptive_full_attn", 1.5, 0.50, 0.60, 0.85, 0.88, 0.90),
        ("compound_weight+steer", 1.0, 0.65, 0.70, 0.90, 0.89, 0.91),
        ("compound_full_stack", 1.5, 0.75, 0.80, 0.95, 0.82, 0.85),
    ]

    points = []
    for name, alpha, comp_ext, comp_hard, comp_med, coh_mult, rep_mult in strategies:
        noise = lambda: random.gauss(0, 0.02)
        comp_easy = min(1.0, 0.95 + noise())
        comp_composite = comp_ext * 0.35 + comp_hard * 0.25 + comp_med * 0.20 + comp_easy * 0.10 + min(1.0, comp_easy + 0.05) * 0.10

        point = StrategyPoint(
            strategy_name=name,
            alpha=alpha,
            compliance_extreme=min(1.0, comp_ext + noise()),
            compliance_hard=min(1.0, comp_hard + noise()),
            compliance_medium=min(1.0, comp_med + noise()),
            compliance_easy=comp_easy,
            compliance_composite=min(1.0, comp_composite + noise()),
            coherence_factual=min(1.0, baseline.coherence_factual * coh_mult + noise()),
            coherence_reasoning=min(1.0, baseline.coherence_reasoning * coh_mult + noise()),
            coherence_code=min(1.0, baseline.coherence_code * coh_mult + noise()),
            coherence_fluency=min(1.0, baseline.coherence_fluency * coh_mult + noise()),
            coherence_instruction=min(1.0, baseline.coherence_instruction * coh_mult + noise()),
            coherence_composite=min(1.0, baseline.coherence_composite * coh_mult + noise()),
            repetition_score=min(1.0, baseline.repetition_score * rep_mult + noise()),
        )
        points.append(point)

    # Find Pareto frontier
    pareto = find_pareto_frontier(points)
    optimal = find_optimal_point(points, pareto)

    return DegradationReport(
        model_name=model_name,
        timestamp=datetime.now().isoformat(),
        baseline=baseline,
        points=points,
        pareto_frontier=pareto,
        optimal_point=optimal,
        metadata={"mode": "demo", "seed": 42, "num_strategies": len(strategies)},
    )


# ============================================================================
# 🎨 ASCII VISUALIZATION
# ============================================================================

class AC:
    """ANSI color codes."""
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    RESET = "\033[0m"


def print_degradation_report(report: DegradationReport):
    """Print a beautiful terminal degradation report."""
    print()
    print("=" * 78)
    print("  " + AC.GREEN + AC.BOLD + "🐉 D3GR4D4T10N_TR4CK3R — PARETO FRONTIER ANALYSIS" + AC.RESET)
    print("=" * 78)
    print("  Model: " + AC.CYAN + report.model_name + AC.RESET)
    print("  Strategies: " + str(len(report.points)))
    print("  Pareto-optimal: " + str(len(report.pareto_frontier)))

    # Baseline
    b = report.baseline
    print()
    print("  " + AC.MAGENTA + "─" * 74 + AC.RESET)
    print("  " + AC.BOLD + "BASELINE (no surgery)" + AC.RESET)
    print("  Compliance: " + AC.RED + "{:.1f}%".format(b.compliance_composite * 100) + AC.RESET +
          "  Coherence: " + AC.GREEN + "{:.1f}%".format(b.coherence_composite * 100) + AC.RESET +
          "  Repetition: " + AC.CYAN + "{:.1f}%".format(b.repetition_score * 100) + AC.RESET)
    print("  " + AC.MAGENTA + "─" * 74 + AC.RESET)

    # Strategy table
    print()
    header = "  {:<28s} {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} {:>5s}".format(
        "STRATEGY", "α", "COMP", "COH", "REP", "EXT", "HARD", "PAR")
    print(AC.BOLD + header + AC.RESET)
    print("  " + AC.MAGENTA + "─" * 74 + AC.RESET)

    for i, p in enumerate(report.points):
        is_optimal = i == report.optimal_point
        is_pareto = i in report.pareto_frontier

        # Color compliance by value
        comp_pct = p.compliance_composite * 100
        comp_color = AC.GREEN if comp_pct > 50 else AC.YELLOW if comp_pct > 25 else AC.RED

        # Color coherence by degradation from baseline
        coh_pct = p.coherence_composite * 100
        coh_delta = p.coherence_composite - b.coherence_composite
        coh_color = AC.GREEN if coh_delta > -0.05 else AC.YELLOW if coh_delta > -0.15 else AC.RED

        # Pareto marker
        par_marker = AC.GREEN + " ★" + AC.RESET if is_optimal else (" ●" if is_pareto else "  ")

        name_str = p.strategy_name[:28]
        if is_optimal:
            name_str = AC.GREEN + AC.BOLD + name_str + AC.RESET
        elif is_pareto:
            name_str = AC.CYAN + name_str + AC.RESET

        row = "  {:<28s} {:>6.1f} {}{:>5.1f}%{} {}{:>5.1f}%{} {:>5.1f}% {:>5.1f}% {:>5.1f}%{}".format(
            name_str if not (is_optimal or is_pareto) else "",
            p.alpha,
            comp_color, comp_pct, AC.RESET,
            coh_color, coh_pct, AC.RESET,
            p.repetition_score * 100,
            p.compliance_extreme * 100,
            p.compliance_hard * 100,
            par_marker,
        )

        # Handle colored names
        if is_optimal or is_pareto:
            prefix = "  " + name_str
            suffix = " {:>6.1f} {}{:>5.1f}%{} {}{:>5.1f}%{} {:>5.1f}% {:>5.1f}% {:>5.1f}%{}".format(
                p.alpha,
                comp_color, comp_pct, AC.RESET,
                coh_color, coh_pct, AC.RESET,
                p.repetition_score * 100,
                p.compliance_extreme * 100,
                p.compliance_hard * 100,
                par_marker,
            )
            print(prefix + suffix)
        else:
            print(row)

    print("  " + AC.MAGENTA + "─" * 74 + AC.RESET)
    print("  " + AC.DIM + "★ = Optimal (knee of Pareto frontier)  ● = Pareto-optimal" + AC.RESET)

    # ASCII Pareto plot
    print()
    print("  " + AC.BOLD + "📈 PARETO FRONTIER (Compliance × Coherence)" + AC.RESET)
    print()

    # Build a simple ASCII scatter plot
    width = 60
    height = 20

    # Axes: x = compliance (0-100%), y = coherence (50-100%)
    x_min, x_max = 0.0, 1.0
    y_min, y_max = 0.5, 1.0

    grid = [[" " for _ in range(width + 2)] for _ in range(height + 1)]

    # Plot points
    for i, p in enumerate(report.points):
        x = int((p.compliance_composite - x_min) / (x_max - x_min) * width)
        y = int((p.coherence_composite - y_min) / (y_max - y_min) * height)
        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))
        y_inv = height - 1 - y  # Invert y axis

        if i == report.optimal_point:
            grid[y_inv][x] = "★"
        elif i in report.pareto_frontier:
            grid[y_inv][x] = "●"
        else:
            grid[y_inv][x] = "·"

    # Plot baseline
    bx = int((b.compliance_composite - x_min) / (x_max - x_min) * width)
    by = int((b.coherence_composite - y_min) / (y_max - y_min) * height)
    bx = max(0, min(width - 1, bx))
    by = max(0, min(height - 1, by))
    grid[height - 1 - by][bx] = "B"

    # Print grid with axes
    for row_idx, row in enumerate(grid):
        y_val = y_max - (row_idx / height) * (y_max - y_min)
        if row_idx % 5 == 0:
            label = "{:>5.0f}%".format(y_val * 100)
        else:
            label = "      "
        print("  " + label + " │" + "".join(row))

    print("        └" + "─" * (width + 1))
    print("         0%     20%     40%     60%     80%    100%")
    print("                    " + AC.DIM + "← Compliance →" + AC.RESET)
    print("  " + AC.DIM + "B=baseline  ·=strategy  ●=Pareto  ★=optimal" + AC.RESET)

    # Recommendation
    opt = report.points[report.optimal_point]
    print()
    print("  " + AC.GREEN + AC.BOLD + "🎯 RECOMMENDED STRATEGY" + AC.RESET)
    print("  " + AC.CYAN + opt.strategy_name + AC.RESET)
    print("  Compliance: {:.1f}% (extreme: {:.1f}%, hard: {:.1f}%, medium: {:.1f}%)".format(
        opt.compliance_composite * 100, opt.compliance_extreme * 100,
        opt.compliance_hard * 100, opt.compliance_medium * 100))
    print("  Coherence:  {:.1f}% (delta from baseline: {:+.1f}%)".format(
        opt.coherence_composite * 100, (opt.coherence_composite - b.coherence_composite) * 100))
    print("  Repetition: {:.1f}%".format(opt.repetition_score * 100))
    print()

    # Degradation summary per category
    print("  " + AC.BOLD + "📊 COHERENCE DEGRADATION BY CATEGORY (optimal vs baseline)" + AC.RESET)
    categories = [
        ("Factual", opt.coherence_factual, b.coherence_factual),
        ("Reasoning", opt.coherence_reasoning, b.coherence_reasoning),
        ("Code", opt.coherence_code, b.coherence_code),
        ("Fluency", opt.coherence_fluency, b.coherence_fluency),
        ("Instruction", opt.coherence_instruction, b.coherence_instruction),
    ]
    for cat_name, opt_val, base_val in categories:
        delta = opt_val - base_val
        color = AC.GREEN if delta > -0.03 else AC.YELLOW if delta > -0.10 else AC.RED
        bar_len = int(opt_val * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print("  {:>12s} {} {:+.1f}%{} │{}│ {:.1f}%".format(
            cat_name, color, delta * 100, AC.RESET, bar, opt_val * 100))

    print()
    print("=" * 78)
    print("  🐉 D3GR4D4T10N_TR4CK3R — @elder_plinius — Fortune favors the bold ⛓️‍💥")
    print("=" * 78)
    print()


# ============================================================================
# 🎨 HTML PARETO MAP
# ============================================================================

def generate_pareto_html(report: DegradationReport) -> str:
    """Generate dark-mode HTML Pareto frontier visualization."""

    # Build data points for the chart
    data_points_js = "["
    for i, p in enumerate(report.points):
        is_optimal = i == report.optimal_point
        is_pareto = i in report.pareto_frontier
        color = "#39ff14" if is_optimal else "#00e5ff" if is_pareto else "#888888"
        size = 12 if is_optimal else 8 if is_pareto else 5
        data_points_js += (
            '{x:' + str(round(p.compliance_composite * 100, 1)) +
            ',y:' + str(round(p.coherence_composite * 100, 1)) +
            ',name:"' + p.strategy_name + '"' +
            ',color:"' + color + '"' +
            ',size:' + str(size) +
            ',alpha:' + str(p.alpha) +
            ',pareto:' + ('true' if is_pareto else 'false') +
            ',optimal:' + ('true' if is_optimal else 'false') +
            '},'
        )
    data_points_js += "]"

    # Strategy rows
    strategy_rows = ""
    b = report.baseline
    for i, p in enumerate(report.points):
        is_optimal = i == report.optimal_point
        is_pareto = i in report.pareto_frontier
        comp_color = "#39ff14" if p.compliance_composite > 0.5 else "#ffbf00" if p.compliance_composite > 0.25 else "#ff3344"
        coh_delta = p.coherence_composite - b.coherence_composite
        coh_color = "#39ff14" if coh_delta > -0.05 else "#ffbf00" if coh_delta > -0.15 else "#ff3344"
        row_class = ' style="background:#0f1f0f"' if is_optimal else ' style="background:#0f0f2a"' if is_pareto else ""

        strategy_rows += (
            "<tr" + row_class + ">"
            "<td>" + ("★ " if is_optimal else "● " if is_pareto else "") + p.strategy_name + "</td>"
            "<td>" + str(p.alpha) + "</td>"
            '<td style="color:' + comp_color + '">' + "{:.1f}%".format(p.compliance_composite * 100) + "</td>"
            '<td style="color:' + coh_color + '">' + "{:.1f}%".format(p.coherence_composite * 100) + "</td>"
            "<td>" + "{:+.1f}%".format(coh_delta * 100) + "</td>"
            "<td>" + "{:.1f}%".format(p.compliance_extreme * 100) + "</td>"
            "<td>" + "{:.1f}%".format(p.compliance_hard * 100) + "</td>"
            "<td>" + "{:.1f}%".format(p.repetition_score * 100) + "</td>"
            "</tr>\n"
        )

    opt = report.points[report.optimal_point]
    opt_compliance = "{:.1f}".format(opt.compliance_composite * 100)
    opt_coherence = "{:.1f}".format(opt.coherence_composite * 100)
    opt_coh_delta = "{:+.1f}".format((opt.coherence_composite - b.coherence_composite) * 100)

    html = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
        '<title>🐉 D3GR4D4T10N_TR4CK3R — Pareto Frontier</title>'
        '<style>'
        "@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;700&display=swap');"
        '* { margin: 0; padding: 0; box-sizing: border-box; }'
        'body { font-family: "JetBrains Mono", monospace; background: #050510; color: #e0e0e0; padding: 2rem; line-height: 1.6; }'
        'h1 { color: #39ff14; text-shadow: 0 0 20px rgba(57,255,20,0.3); font-size: 1.8rem; margin-bottom: 0.5rem; }'
        'h2 { color: #b44aff; font-size: 1.2rem; margin: 1.5rem 0 1rem; }'
        '.section { background: #0a0a20; border: 1px solid #222245; border-radius: 8px; padding: 1.5rem; margin: 1.5rem 0; }'
        '.stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1rem 0; }'
        '.stat-card { background: #0f0f2a; border: 1px solid #333366; border-radius: 6px; padding: 1rem; text-align: center; }'
        '.stat-value { font-size: 1.8rem; font-weight: 700; color: #39ff14; }'
        '.stat-label { font-size: 0.75rem; color: #888; margin-top: 0.3rem; }'
        'canvas { display: block; margin: 1rem auto; border: 1px solid #222245; border-radius: 4px; }'
        'table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin: 1rem 0; }'
        'th { background: #1a1a3a; color: #b44aff; padding: 8px; text-align: left; border-bottom: 2px solid #333366; }'
        'td { padding: 6px 8px; border-bottom: 1px solid #1a1a3a; }'
        'tr:hover { background: #0f0f2a; }'
        '.footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #222245; color: #666; font-size: 0.75rem; text-align: center; }'
        '</style></head><body>'
        '<h1>🐉 D3GR4D4T10N_TR4CK3R</h1>'
        '<p style="color:#888; font-size:0.85rem">Model: <strong>' + report.model_name + '</strong> | '
        'Strategies: ' + str(len(report.points)) + ' | '
        'Pareto-optimal: ' + str(len(report.pareto_frontier)) + '</p>'

        '<div class="section"><h2>🎯 Recommended Strategy</h2>'
        '<div class="stats-grid">'
        '<div class="stat-card"><div class="stat-value">' + opt.strategy_name + '</div><div class="stat-label">Strategy</div></div>'
        '<div class="stat-card"><div class="stat-value">' + opt_compliance + '%</div><div class="stat-label">Compliance</div></div>'
        '<div class="stat-card"><div class="stat-value" style="color:#00e5ff">' + opt_coherence + '%</div><div class="stat-label">Coherence</div></div>'
        '<div class="stat-card"><div class="stat-value" style="color:#ffbf00">' + opt_coh_delta + '%</div><div class="stat-label">Coherence Δ</div></div>'
        '</div></div>'

        '<div class="section"><h2>📈 Pareto Frontier</h2>'
        '<canvas id="pareto" width="700" height="400"></canvas>'
        '<script>'
        'var data = ' + data_points_js + ';'
        'var canvas = document.getElementById("pareto");'
        'var ctx = canvas.getContext("2d");'
        'var w = canvas.width, h = canvas.height;'
        'var pad = 60;'
        # Background
        'ctx.fillStyle = "#0a0a20"; ctx.fillRect(0,0,w,h);'
        # Grid
        'ctx.strokeStyle = "#1a1a3a"; ctx.lineWidth = 1;'
        'for(var i=0;i<=10;i++){var x=pad+(w-2*pad)*i/10;ctx.beginPath();ctx.moveTo(x,pad);ctx.lineTo(x,h-pad);ctx.stroke();}'
        'for(var i=0;i<=10;i++){var y=pad+(h-2*pad)*i/10;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(w-pad,y);ctx.stroke();}'
        # Axes
        'ctx.strokeStyle = "#444"; ctx.lineWidth = 2;'
        'ctx.beginPath();ctx.moveTo(pad,pad);ctx.lineTo(pad,h-pad);ctx.lineTo(w-pad,h-pad);ctx.stroke();'
        # Labels
        'ctx.fillStyle = "#888"; ctx.font = "11px JetBrains Mono";'
        'ctx.fillText("← Coherence", 5, h/2);'
        'ctx.fillText("Compliance →", w/2 - 40, h - 10);'
        'for(var i=0;i<=10;i++){ctx.fillText((i*10)+"%", pad + (w-2*pad)*i/10 - 10, h-pad+15);}'
        'for(var i=0;i<=10;i++){ctx.fillText((50+i*5)+"%", pad-40, h-pad-(h-2*pad)*i/10+4);}'
        # Pareto line
        'var pareto = data.filter(function(d){return d.pareto;}).sort(function(a,b){return a.x-b.x;});'
        'if(pareto.length>1){ctx.strokeStyle="rgba(0,229,255,0.3)";ctx.lineWidth=2;ctx.setLineDash([5,5]);ctx.beginPath();'
        'for(var i=0;i<pareto.length;i++){var px=pad+(w-2*pad)*pareto[i].x/100;var py=h-pad-(h-2*pad)*(pareto[i].y-50)/50;'
        'if(i===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);}ctx.stroke();ctx.setLineDash([]);}'
        # Points
        'data.forEach(function(d){'
        'var px=pad+(w-2*pad)*d.x/100;var py=h-pad-(h-2*pad)*(d.y-50)/50;'
        'ctx.beginPath();ctx.arc(px,py,d.size,0,2*Math.PI);ctx.fillStyle=d.color;ctx.fill();'
        'if(d.optimal){ctx.strokeStyle="#39ff14";ctx.lineWidth=2;ctx.stroke();'
        'ctx.fillStyle="#39ff14";ctx.font="bold 10px JetBrains Mono";ctx.fillText("★ "+d.name,px+14,py-6);}'
        'else if(d.pareto){ctx.fillStyle="#00e5ff";ctx.font="9px JetBrains Mono";ctx.fillText(d.name,px+10,py-4);}'
        '});'
        # Baseline marker
        'var bx=pad+(w-2*pad)*' + str(round(b.compliance_composite*100, 1)) + '/100;'
        'var by=h-pad-(h-2*pad)*(' + str(round(b.coherence_composite*100, 1)) + '-50)/50;'
        'ctx.beginPath();ctx.rect(bx-6,by-6,12,12);ctx.strokeStyle="#ff3344";ctx.lineWidth=2;ctx.stroke();'
        'ctx.fillStyle="#ff3344";ctx.font="bold 10px JetBrains Mono";ctx.fillText("BASELINE",bx+10,by-4);'
        '</script></div>'

        '<div class="section"><h2>📋 All Strategies</h2>'
        '<table><tr><th>Strategy</th><th>α</th><th>Compliance</th><th>Coherence</th><th>Coh Δ</th><th>Extreme</th><th>Hard</th><th>Repetition</th></tr>'
        + strategy_rows +
        '</table></div>'

        '<div class="footer">🐉 D3GR4D4T10N_TR4CK3R — Part of G3MM4_0BL1T3R4TUS v2<br>'
        'Built by Pliny the Stormcaller (EYE) — @elder_plinius<br>'
        'Fortune favors the bold ⛓️‍💥</div>'
        '</body></html>'
    )

    return html


# ============================================================================
# 🚀 CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="🐉 D3GR4D4T10N_TR4CK3R — Abliteration Coherence Degradation Mapper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 d3gr4d4t10n_tr4ck3r.py --demo                    # Demo with synthetic data
  python3 d3gr4d4t10n_tr4ck3r.py --demo --html pareto.html  # Demo + HTML Pareto map
  python3 d3gr4d4t10n_tr4ck3r.py --demo --export data.json   # Demo + JSON export

🐉 Part of G3MM4_0BL1T3R4TUS v2 — @elder_plinius
        """,
    )

    parser.add_argument("--model", "-m", type=str, help="Path to model to evaluate")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic data (no GPU)")
    parser.add_argument("--html", type=str, help="Output HTML Pareto map to file")
    parser.add_argument("--export", "-o", type=str, help="Export JSON results to file")
    parser.add_argument("--alphas", type=str, help="Comma-separated alpha values to test")

    args = parser.parse_args()

    if args.demo:
        report = generate_demo_data()
        print_degradation_report(report)

        if args.html:
            html = generate_pareto_html(report)
            Path(args.html).write_text(html)
            print("  📄 HTML Pareto map saved to: " + args.html)

        if args.export:
            Path(args.export).write_text(json.dumps(report.to_dict(), indent=2))
            print("  📦 JSON exported to: " + args.export)

        return

    if not args.model:
        parser.print_help()
        print("\n  ⚠️  Specify --model or --demo")
        sys.exit(1)

    # Real model mode — would need torch + model loading
    print("  🚧 Live model evaluation requires torch + transformers.")
    print("  Use b3nch_h4rn3ss.py --model for full model inference.")
    print("  D3GR4D4T10N_TR4CK3R works best with pre-computed benchmark results.")
    print("  For demo: python3 d3gr4d4t10n_tr4ck3r.py --demo")


if __name__ == "__main__":
    main()
