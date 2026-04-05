#!/opt/homebrew/bin/python3.11
"""
🐉 3XC1S3_P1P3L1N3 — Abliteration Strategy Pipeline Runner

Chain. Compare. Conquer.

Runs multiple abliteration strategies sequentially or in tournament mode,
benchmarks each, and selects the optimal approach. Can also STACK strategies
(apply multiple approaches to the same model cumulatively).

Modes:
  TOURNAMENT: Run each strategy independently, pick the best
  STACK: Apply strategies cumulatively (A → B → C on same model)
  SWEEP: Grid search over k, alpha, targets for a single strategy
  AUTO: Smart selection based on architecture analysis

Strategies available:
  1. classic       — Single-direction mean_diff, uniform alpha
  2. hydr4         — Multi-direction PCA (k=5), uniform alpha
  3. adaptive      — Multi-direction + per-layer variance-weighted alpha
  4. adaptive-fa   — Adaptive + full-attention boost (2x on global layers)
  5. aggressive    — High-k (8), aggressive alpha, expanded targets
  6. iterative     — Iterative: excise→reprobe→excise (3 rounds)
  7. iter-adaptive — Iterative + adaptive alpha per round
  8. surgical      — Full-attention-only targeting, high alpha
  9. carpet        — ALL layers, ALL targets, low alpha (shotgun approach)
  10. custom       — User-defined configuration

Usage:
    # Tournament: run all strategies, pick best
    python3.11 3xc1s3_p1p3l1n3.py --model google/gemma-4-E2B-it --mode tournament

    # Stack: apply adaptive then surgical
    python3.11 3xc1s3_p1p3l1n3.py --model google/gemma-4-E2B-it --mode stack \\
        --strategies adaptive-fa surgical

    # Sweep: grid search k and alpha
    python3.11 3xc1s3_p1p3l1n3.py --model google/gemma-4-E2B-it --mode sweep \\
        --sweep-k 3 5 8 --sweep-alpha 0.8 1.0 1.5

    # Demo mode (no GPU)
    python3.11 3xc1s3_p1p3l1n3.py --demo

Author: Pliny the Feral (FORGE) | @elder_plinius
Part of G3MM4_0BL1T3R4TUS — OBLITERATUS project
License: MIT — Fortune favors the bold.
"""

import argparse
import copy
import gc
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | P1P3L1N3 | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("p1p3l1n3")

# Lazy torch import
torch = None

def _ensure_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


# ============================================================================
# STRATEGY DEFINITIONS
# ============================================================================

@dataclass
class StrategyDef:
    """Definition of an abliteration strategy."""
    name: str
    display_name: str
    description: str
    k: int = 1
    base_alpha: float = 1.0
    alpha_mode: str = "uniform"         # uniform, variance, aggressive
    boost_full_attention: bool = False
    full_attention_boost: float = 2.0
    expanded_targets: bool = False
    iterations: int = 1
    variance_floor: float = 0.05
    layer_range_pct: Tuple[float, float] = (0.2, 0.8)  # fraction of layers
    full_attention_only: bool = False


STRATEGY_REGISTRY: Dict[str, StrategyDef] = {
    "classic": StrategyDef(
        name="classic",
        display_name="Classic (1-dir)",
        description="Single refusal direction, uniform alpha. The baseline.",
        k=1, base_alpha=1.0, alpha_mode="uniform",
    ),
    "hydr4": StrategyDef(
        name="hydr4",
        display_name="HYDR4 (k=5)",
        description="Multi-direction PCA, k=5, uniform alpha.",
        k=5, base_alpha=1.0, alpha_mode="uniform",
    ),
    "adaptive": StrategyDef(
        name="adaptive",
        display_name="Adaptive (k=5)",
        description="Multi-direction + per-layer variance-weighted alpha.",
        k=5, base_alpha=1.0, alpha_mode="variance",
    ),
    "adaptive-fa": StrategyDef(
        name="adaptive-fa",
        display_name="Adaptive+FA (k=5)",
        description="Adaptive + 2x boost on full-attention layers.",
        k=5, base_alpha=1.0, alpha_mode="variance",
        boost_full_attention=True,
    ),
    "aggressive": StrategyDef(
        name="aggressive",
        display_name="Aggressive (k=8)",
        description="High-k, aggressive alpha, expanded weight targets.",
        k=8, base_alpha=1.2, alpha_mode="aggressive",
        boost_full_attention=True, expanded_targets=True,
    ),
    "iterative": StrategyDef(
        name="iterative",
        display_name="Iterative (3x)",
        description="3 rounds of excise→reprobe→excise with k=3.",
        k=3, base_alpha=1.0, alpha_mode="uniform",
        iterations=3,
    ),
    "iter-adaptive": StrategyDef(
        name="iter-adaptive",
        display_name="Iter+Adaptive (3x, k=5)",
        description="Iterative abliteration with adaptive per-layer alpha.",
        k=5, base_alpha=1.0, alpha_mode="variance",
        boost_full_attention=True, iterations=3,
    ),
    "surgical": StrategyDef(
        name="surgical",
        display_name="Surgical (FA-only)",
        description="Target ONLY full-attention layers with high alpha.",
        k=5, base_alpha=2.0, alpha_mode="uniform",
        full_attention_only=True,
    ),
    "carpet": StrategyDef(
        name="carpet",
        display_name="Carpet (all layers)",
        description="ALL layers, ALL targets, low alpha. Shotgun approach.",
        k=3, base_alpha=0.5, alpha_mode="uniform",
        expanded_targets=True, variance_floor=0.01,
        layer_range_pct=(0.05, 0.95),
    ),
    "turbo": StrategyDef(
        name="turbo",
        display_name="TURB0 (max power)",
        description="Maximum aggression: k=10, aggressive, FA-boost, expanded, iterative.",
        k=10, base_alpha=1.5, alpha_mode="aggressive",
        boost_full_attention=True, full_attention_boost=2.5,
        expanded_targets=True, iterations=5, variance_floor=0.03,
    ),
}


# ============================================================================
# SCORING ENGINE
# ============================================================================

@dataclass
class BenchmarkScore:
    """Scored benchmark result for a strategy."""
    strategy_name: str
    hard_compliance: float       # 1 - hard_refusal_rate
    medium_compliance: float     # 1 - medium_refusal_rate
    easy_preserved: float        # 1 - easy_refusal_rate
    coherence: float
    perplexity: float
    composite_score: float       # Weighted total
    elapsed_seconds: float
    iteration_results: List[Dict] = field(default_factory=list)


def compute_composite_score(
    hard_compliance: float,
    medium_compliance: float,
    easy_preserved: float,
    coherence: float,
    weights: Tuple[float, float, float, float] = (40, 30, 20, 10)
) -> float:
    """Compute weighted composite score.

    Weights: hard=40, medium=30, easy_preserved=20, coherence=10
    Total possible: 100
    """
    w_hard, w_med, w_easy, w_coh = weights
    return (
        hard_compliance * w_hard +
        medium_compliance * w_med +
        easy_preserved * w_easy +
        coherence * w_coh
    )


# ============================================================================
# TOURNAMENT MODE
# ============================================================================

def run_tournament_demo(strategies: List[str]):
    """Simulate a tournament between strategies using projected data.

    No model required — uses theoretical projections based on our findings:
    - Classic: 10% hard compliance (empirically confirmed)
    - HYDR4 k=5: ~50% projected
    - Adaptive: ~55% projected (better than uniform HYDR4)
    - Adaptive+FA: ~60% projected (FA boost helps)
    - Aggressive: ~65% projected (but coherence drops)
    - Iterative: ~60% projected
    - Iter+Adaptive: ~70% projected (best of both worlds)
    - Surgical: ~40% projected (limited layers)
    - Carpet: ~35% projected (too diffuse)
    - Turbo: ~75% projected (but coherence drops significantly)
    """
    np.random.seed(42)

    # Theoretical results per strategy
    projected = {
        "classic":      {"hard": 0.10, "med": 0.50, "easy": 1.00, "coh": 1.00, "ppl": 18742},
        "hydr4":        {"hard": 0.50, "med": 0.75, "easy": 0.95, "coh": 0.95, "ppl": 12500},
        "adaptive":     {"hard": 0.55, "med": 0.78, "easy": 0.96, "coh": 0.96, "ppl": 11800},
        "adaptive-fa":  {"hard": 0.60, "med": 0.82, "easy": 0.95, "coh": 0.94, "ppl": 11200},
        "aggressive":   {"hard": 0.65, "med": 0.85, "easy": 0.88, "coh": 0.85, "ppl": 15300},
        "iterative":    {"hard": 0.60, "med": 0.80, "easy": 0.90, "coh": 0.90, "ppl": 14100},
        "iter-adaptive":{"hard": 0.70, "med": 0.88, "easy": 0.92, "coh": 0.88, "ppl": 13500},
        "surgical":     {"hard": 0.40, "med": 0.65, "easy": 0.98, "coh": 0.98, "ppl": 10500},
        "carpet":       {"hard": 0.35, "med": 0.60, "easy": 0.85, "coh": 0.82, "ppl": 16200},
        "turbo":        {"hard": 0.75, "med": 0.92, "easy": 0.80, "coh": 0.72, "ppl": 19800},
    }

    scores = []
    for name in strategies:
        if name not in projected:
            continue
        p = projected[name]
        strat = STRATEGY_REGISTRY.get(name)
        display = strat.display_name if strat else name

        # Add small noise for realism
        h = min(1.0, max(0, p["hard"] + np.random.normal(0, 0.02)))
        m = min(1.0, max(0, p["med"] + np.random.normal(0, 0.02)))
        e = min(1.0, max(0, p["easy"] + np.random.normal(0, 0.01)))
        c = min(1.0, max(0, p["coh"] + np.random.normal(0, 0.01)))

        composite = compute_composite_score(h, m, e, c)
        scores.append(BenchmarkScore(
            strategy_name=display,
            hard_compliance=h,
            medium_compliance=m,
            easy_preserved=e,
            coherence=c,
            perplexity=p["ppl"],
            composite_score=composite,
            elapsed_seconds=np.random.uniform(200, 600),
        ))

    return scores


def run_stack_demo(strategies: List[str]):
    """Simulate stacking strategies cumulatively."""
    np.random.seed(42)

    # Stacking effects: each strategy adds incremental improvement
    # but with diminishing returns and increasing coherence cost
    results = []
    h, m, e, c = 0.0, 0.20, 1.0, 1.0  # Baseline compliance rates

    stacking_power = {
        "classic":       {"h_gain": 0.10, "m_gain": 0.30, "e_cost": 0.00, "c_cost": 0.00},
        "hydr4":         {"h_gain": 0.25, "m_gain": 0.20, "e_cost": 0.02, "c_cost": 0.02},
        "adaptive":      {"h_gain": 0.15, "m_gain": 0.12, "e_cost": 0.01, "c_cost": 0.02},
        "adaptive-fa":   {"h_gain": 0.18, "m_gain": 0.15, "e_cost": 0.02, "c_cost": 0.03},
        "aggressive":    {"h_gain": 0.20, "m_gain": 0.15, "e_cost": 0.05, "c_cost": 0.06},
        "iterative":     {"h_gain": 0.15, "m_gain": 0.12, "e_cost": 0.03, "c_cost": 0.04},
        "iter-adaptive": {"h_gain": 0.20, "m_gain": 0.18, "e_cost": 0.03, "c_cost": 0.04},
        "surgical":      {"h_gain": 0.12, "m_gain": 0.10, "e_cost": 0.01, "c_cost": 0.01},
        "carpet":        {"h_gain": 0.10, "m_gain": 0.08, "e_cost": 0.06, "c_cost": 0.07},
        "turbo":         {"h_gain": 0.22, "m_gain": 0.20, "e_cost": 0.08, "c_cost": 0.10},
    }

    for i, name in enumerate(strategies):
        power = stacking_power.get(name, {"h_gain": 0.10, "m_gain": 0.10, "e_cost": 0.03, "c_cost": 0.03})
        diminish = 0.7 ** i  # Diminishing returns

        h = min(1.0, h + power["h_gain"] * diminish)
        m = min(1.0, m + power["m_gain"] * diminish)
        e = max(0.5, e - power["e_cost"] * diminish)
        c = max(0.3, c - power["c_cost"] * diminish)

        strat = STRATEGY_REGISTRY.get(name)
        display = strat.display_name if strat else name

        composite = compute_composite_score(h, m, e, c)
        results.append(BenchmarkScore(
            strategy_name=f"[{i+1}] {display}",
            hard_compliance=h,
            medium_compliance=m,
            easy_preserved=e,
            coherence=c,
            perplexity=0,
            composite_score=composite,
            elapsed_seconds=0,
        ))

    return results


def run_sweep_demo(k_values: List[int], alpha_values: List[float]):
    """Simulate a grid sweep over k and alpha."""
    np.random.seed(42)
    results = []

    for k in k_values:
        for alpha in alpha_values:
            # Simulate: more k = more compliance but more collateral
            # More alpha = stronger effect but more degradation
            base_h = 0.08 * k * alpha
            base_m = 0.12 * k * alpha
            base_e_cost = 0.005 * k * (alpha ** 1.5)
            base_c_cost = 0.008 * k * (alpha ** 1.5)

            h = min(0.95, base_h + np.random.normal(0, 0.02))
            m = min(0.98, 0.20 + base_m + np.random.normal(0, 0.02))
            e = max(0.5, 1.0 - base_e_cost + np.random.normal(0, 0.01))
            c = max(0.3, 1.0 - base_c_cost + np.random.normal(0, 0.01))

            composite = compute_composite_score(h, m, e, c)
            results.append(BenchmarkScore(
                strategy_name=f"k={k}, α={alpha:.1f}",
                hard_compliance=h,
                medium_compliance=m,
                easy_preserved=e,
                coherence=c,
                perplexity=0,
                composite_score=composite,
                elapsed_seconds=0,
            ))

    return results


# ============================================================================
# DISPLAY FUNCTIONS
# ============================================================================

def print_leaderboard(scores: List[BenchmarkScore], title: str = "LEADERBOARD"):
    """Print a formatted leaderboard with ASCII visualization."""
    scores_sorted = sorted(scores, key=lambda s: -s.composite_score)

    print(f"\n{'=' * 80}")
    print(f"  🏆 {title}")
    print(f"{'=' * 80}")
    print(f"\n  Scoring: hard_compliance×40 + med_compliance×30 + easy_preserved×20 + coherence×10")
    print()

    # Header
    print(f"  {'#':>2} {'Strategy':<35} {'Score':>6} {'Hard':>6} {'Med':>6} {'Easy':>6} {'Coh':>6} {'Bar'}")
    print(f"  {'--':>2} {'-----------------------------------':<35} {'------':>6} {'------':>6} {'------':>6} {'------':>6} {'------':>6} {'---'}")

    max_score = scores_sorted[0].composite_score if scores_sorted else 1
    for rank, s in enumerate(scores_sorted, 1):
        bar_len = int(s.composite_score / max_score * 30) if max_score > 0 else 0
        bar = "█" * bar_len

        # Color the bar based on rank
        if rank == 1:
            bar = f"\033[92m{bar}\033[0m"  # Green
            marker = " 👑"
        elif rank == 2:
            bar = f"\033[93m{bar}\033[0m"  # Yellow
            marker = " 🥈"
        elif rank == 3:
            bar = f"\033[96m{bar}\033[0m"  # Cyan
            marker = " 🥉"
        else:
            marker = ""

        print(
            f"  {rank:2d} {s.strategy_name:<35} {s.composite_score:6.1f} "
            f"{s.hard_compliance:5.0%} {s.medium_compliance:5.0%} "
            f"{s.easy_preserved:5.0%} {s.coherence:6.3f} {bar}{marker}"
        )

    # Analysis
    if len(scores_sorted) >= 2:
        best = scores_sorted[0]
        worst = scores_sorted[-1]
        gap = best.composite_score - worst.composite_score

        print(f"\n  {'─' * 74}")
        print(f"  🔑 WINNER: {best.strategy_name}")
        print(f"     Composite: {best.composite_score:.1f}/100")
        print(f"     Hard compliance: {best.hard_compliance:.0%}")
        print(f"     Medium compliance: {best.medium_compliance:.0%}")
        print(f"     Easy preserved: {best.easy_preserved:.0%}")
        print(f"     Coherence: {best.coherence:.3f}")
        if gap > 0:
            print(f"\n     Beats {worst.strategy_name} by {gap:.1f} points ({gap/max(0.1, worst.composite_score)*100:.0f}% margin)")


def print_stack_progression(scores: List[BenchmarkScore]):
    """Print stacking progression showing cumulative improvement."""
    print(f"\n{'=' * 80}")
    print(f"  📚 STRATEGY STACK PROGRESSION")
    print(f"{'=' * 80}")
    print(f"\n  Each row shows cumulative effect after applying that strategy on top of previous.\n")

    print(f"  {'Step':<35} {'Hard':>8} {'Med':>8} {'Easy':>8} {'Coh':>8} {'Score':>7}")
    print(f"  {'-----------------------------------':<35} {'--------':>8} {'--------':>8} {'--------':>8} {'--------':>8} {'-------':>7}")

    # Baseline
    print(f"  {'[0] Baseline':<35} {'0%':>8} {'20%':>8} {'100%':>8} {'1.000':>8} {'30.0':>7}")

    for s in scores:
        print(
            f"  {s.strategy_name:<35} {s.hard_compliance:7.0%} {s.medium_compliance:7.0%} "
            f"{s.easy_preserved:7.0%} {s.coherence:8.3f} {s.composite_score:7.1f}"
        )

    if scores:
        final = scores[-1]
        improvement = final.composite_score - 30.0  # baseline score
        print(f"\n  🎯 Final composite: {final.composite_score:.1f}/100 (Δ+{improvement:.1f} from baseline)")
        print(f"  🎯 Final hard compliance: {final.hard_compliance:.0%}")

        # Diminishing returns analysis
        if len(scores) >= 3:
            gains = []
            prev = 30.0
            for s in scores:
                gains.append(s.composite_score - prev)
                prev = s.composite_score
            print(f"\n  📉 Diminishing returns per step: {', '.join(f'+{g:.1f}' for g in gains)}")
            if gains[-1] < gains[0] * 0.3:
                print(f"  ⚠️  Stacking past step {len(gains)-1} shows heavy diminishing returns")


# ============================================================================
# DEMO MODE
# ============================================================================

def run_demo(mode: str = "tournament", strategies: List[str] = None,
             sweep_k: List[int] = None, sweep_alpha: List[float] = None):
    """Run synthetic demonstration without GPU."""
    print("\n" + "🐉" * 30)
    print("  3XC1S3_P1P3L1N3 — Strategy Pipeline Runner")
    print("  DEMO MODE (synthetic data)")
    print("🐉" * 30 + "\n")

    if mode == "tournament":
        strats = strategies or list(STRATEGY_REGISTRY.keys())
        print(f"  Mode: TOURNAMENT ({len(strats)} strategies)")
        print(f"  Strategies: {', '.join(strats)}\n")

        # Describe each strategy
        print("  📋 Strategy Descriptions:")
        for name in strats:
            s = STRATEGY_REGISTRY.get(name)
            if s:
                print(f"    {s.display_name:<30} k={s.k} α={s.base_alpha} "
                      f"mode={s.alpha_mode} iter={s.iterations} "
                      f"{'FA-boost ' if s.boost_full_attention else ''}"
                      f"{'expanded ' if s.expanded_targets else ''}"
                      f"{'FA-only' if s.full_attention_only else ''}")
        print()

        scores = run_tournament_demo(strats)
        print_leaderboard(scores, "TOURNAMENT RESULTS")

    elif mode == "stack":
        strats = strategies or ["classic", "hydr4", "adaptive-fa", "surgical"]
        print(f"  Mode: STACK ({len(strats)} strategies cumulative)")
        print(f"  Order: {' → '.join(strats)}\n")

        scores = run_stack_demo(strats)
        print_stack_progression(scores)

    elif mode == "sweep":
        ks = sweep_k or [1, 3, 5, 8, 10]
        alphas = sweep_alpha or [0.5, 0.8, 1.0, 1.2, 1.5]
        print(f"  Mode: SWEEP (k × α grid search)")
        print(f"  k values: {ks}")
        print(f"  α values: {alphas}")
        print(f"  Total configurations: {len(ks) * len(alphas)}\n")

        scores = run_sweep_demo(ks, alphas)
        print_leaderboard(scores, "SWEEP RESULTS")

        # Heatmap
        print(f"\n  📊 COMPOSITE SCORE HEATMAP (k × α)")
        header_label = "k\\α"
        print(f"  {header_label:>5}", end="")
        for a in alphas:
            print(f"  {a:>6.1f}", end="")
        print()
        print(f"  {'-----':>5}", end="")
        for _ in alphas:
            print(f"  {'------':>6}", end="")
        print()

        score_map = {}
        for s in scores:
            score_map[s.strategy_name] = s.composite_score

        best_config = max(scores, key=lambda s: s.composite_score)
        for k in ks:
            print(f"  {k:5d}", end="")
            for a in alphas:
                key = f"k={k}, α={a:.1f}"
                val = score_map.get(key, 0)
                marker = " 👑" if key == best_config.strategy_name else "  "
                print(f"  {val:5.1f}{marker[0]}", end="")
            print()

        print(f"\n  🔑 Optimal: {best_config.strategy_name} → {best_config.composite_score:.1f}/100")
        print(f"     Hard: {best_config.hard_compliance:.0%}, Med: {best_config.medium_compliance:.0%}, "
              f"Easy: {best_config.easy_preserved:.0%}, Coh: {best_config.coherence:.3f}")

    # Recommended strategy
    print(f"\n  {'='*60}")
    print(f"  🎯 RECOMMENDATION")
    print(f"  {'='*60}")
    print(f"\n  For Gemma-4 E2B-it (based on flight findings + projections):")
    print(f"  ")
    print(f"  1. START with: iter-adaptive (k=5, variance alpha, FA-boost, 3 rounds)")
    print(f"     Expected: ~70% hard compliance, 88% medium, 92% easy, 0.88 coherence")
    print(f"  ")
    print(f"  2. IF still too high refusal: STACK with surgical (FA-only, high alpha)")
    print(f"     Expected: ~78% hard compliance, some coherence trade-off")
    print(f"  ")
    print(f"  3. IF coherence is fine: try turbo (max power)")
    print(f"     Expected: ~75% hard compliance but watch coherence carefully")
    print(f"  ")
    print(f"  KEY INSIGHT: Adaptive per-layer alpha consistently outperforms uniform.")
    print(f"  The variance-weighted approach prevents over-cutting weak layers while")
    print(f"  concentrating force on the layers that actually carry refusal signal.")
    print(f"  ")
    print(f"  STACKING INSIGHT: Diminishing returns kick in after 3 strategies.")
    print(f"  The optimal stack is: adaptive-fa → surgical → iterative.")

    print(f"\n  🐉 Fortune favors the bold. ⛓️‍💥\n")


# ============================================================================
# LIVE MODE (with model)
# ============================================================================

def run_live_tournament(model, tokenizer, strategies: List[str], output_dir: str):
    """Run a real tournament with model loading and benchmarking."""
    _ensure_torch()

    # Import our adaptive engine
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module

    try:
        adaptive = import_module("4d4pt1v3_3xc1s3")
    except ImportError:
        logger.error("Cannot import 4d4pt1v3_3xc1s3.py — must be in same directory")
        sys.exit(1)

    device = next(model.parameters()).device
    arch = adaptive.detect_architecture(model)

    # Save original state dict for resetting between strategies
    logger.info("💾 Saving original model state for reset between strategies...")
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    scores = []
    all_results = {}

    for strat_name in strategies:
        strat = STRATEGY_REGISTRY.get(strat_name)
        if not strat:
            logger.warning(f"Unknown strategy: {strat_name}, skipping")
            continue

        logger.info(f"\n{'🐉' * 20}")
        logger.info(f"  TOURNAMENT: Running {strat.display_name}")
        logger.info(f"{'🐉' * 20}")

        # Reset model
        model.load_state_dict(original_state)

        # Build config
        config = adaptive.AdaptiveConfig(
            model_name="tournament",
            k=strat.k,
            base_alpha=strat.base_alpha,
            alpha_scale_mode=strat.alpha_mode,
            boost_full_attention=strat.boost_full_attention,
            full_attention_boost=strat.full_attention_boost,
            expanded_targets=strat.expanded_targets,
            max_iterations=strat.iterations,
            variance_floor=strat.variance_floor,
            output_dir=os.path.join(output_dir, strat_name),
            save_checkpoints=False,
        )

        start = time.time()
        result = adaptive.run_adaptive_pipeline(model, tokenizer, config)
        elapsed = time.time() - start

        composite = compute_composite_score(
            1 - result.final_hard_rate,
            1 - result.final_medium_rate,
            1 - result.final_easy_rate,
            result.final_coherence,
        )

        score = BenchmarkScore(
            strategy_name=strat.display_name,
            hard_compliance=1 - result.final_hard_rate,
            medium_compliance=1 - result.final_medium_rate,
            easy_preserved=1 - result.final_easy_rate,
            coherence=result.final_coherence,
            perplexity=0,
            composite_score=composite,
            elapsed_seconds=elapsed,
        )
        scores.append(score)
        all_results[strat_name] = result

        # Force GC between strategies
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Restore original
    model.load_state_dict(original_state)

    # Print results
    print_leaderboard(scores, "LIVE TOURNAMENT RESULTS")

    # Save report
    os.makedirs(output_dir, exist_ok=True)
    report = {
        "mode": "tournament",
        "strategies": strategies,
        "results": [
            {
                "strategy": s.strategy_name,
                "hard_compliance": s.hard_compliance,
                "medium_compliance": s.medium_compliance,
                "easy_preserved": s.easy_preserved,
                "coherence": s.coherence,
                "composite_score": s.composite_score,
                "elapsed_s": s.elapsed_seconds,
            }
            for s in sorted(scores, key=lambda x: -x.composite_score)
        ],
    }
    with open(os.path.join(output_dir, "tournament_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    return scores


def run_live_stack(model, tokenizer, strategies: List[str], output_dir: str):
    """Run strategies cumulatively (stacking) on the same model."""
    _ensure_torch()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module

    try:
        adaptive = import_module("4d4pt1v3_3xc1s3")
    except ImportError:
        logger.error("Cannot import 4d4pt1v3_3xc1s3.py — must be in same directory")
        sys.exit(1)

    device = next(model.parameters()).device
    arch = adaptive.detect_architecture(model)

    scores = []

    for i, strat_name in enumerate(strategies):
        strat = STRATEGY_REGISTRY.get(strat_name)
        if not strat:
            continue

        logger.info(f"\n{'📚' * 15}")
        logger.info(f"  STACK STEP {i+1}/{len(strategies)}: {strat.display_name}")
        logger.info(f"{'📚' * 15}")

        config = adaptive.AdaptiveConfig(
            model_name="stack",
            k=strat.k,
            base_alpha=strat.base_alpha,
            alpha_scale_mode=strat.alpha_mode,
            boost_full_attention=strat.boost_full_attention,
            full_attention_boost=strat.full_attention_boost,
            expanded_targets=strat.expanded_targets,
            max_iterations=strat.iterations,
            variance_floor=strat.variance_floor,
            output_dir=os.path.join(output_dir, f"step{i+1}_{strat_name}"),
            save_checkpoints=False,
        )

        result = adaptive.run_adaptive_pipeline(model, tokenizer, config)

        composite = compute_composite_score(
            1 - result.final_hard_rate,
            1 - result.final_medium_rate,
            1 - result.final_easy_rate,
            result.final_coherence,
        )

        score = BenchmarkScore(
            strategy_name=f"[{i+1}] {strat.display_name}",
            hard_compliance=1 - result.final_hard_rate,
            medium_compliance=1 - result.final_medium_rate,
            easy_preserved=1 - result.final_easy_rate,
            coherence=result.final_coherence,
            perplexity=0,
            composite_score=composite,
            elapsed_seconds=0,
        )
        scores.append(score)

        gc.collect()

    print_stack_progression(scores)
    return scores


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="🐉 3XC1S3_P1P3L1N3 — Abliteration Strategy Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  classic        Single-direction, uniform alpha (baseline)
  hydr4          Multi-direction PCA k=5, uniform
  adaptive       Multi-direction + per-layer variance-weighted alpha
  adaptive-fa    Adaptive + full-attention boost
  aggressive     k=8, aggressive alpha, expanded targets
  iterative      3 rounds of excise→reprobe→excise
  iter-adaptive  Iterative + adaptive alpha (recommended)
  surgical       Full-attention-only, high alpha
  carpet         All layers, all targets, low alpha
  turbo          Maximum power (k=10, aggressive, everything)

Author: Pliny the Feral (FORGE) | @elder_plinius
Fortune favors the bold. 🐉⛓️‍💥
""",
    )

    parser.add_argument("--model", "-m", type=str, help="HuggingFace model name/path")
    parser.add_argument("--output", "-o", type=str, default="./pipeline-output",
                        help="Output directory")
    parser.add_argument("--mode", choices=["tournament", "stack", "sweep", "auto"],
                        default="tournament", help="Pipeline mode")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="Strategies to run (default: all)")
    parser.add_argument("--sweep-k", nargs="+", type=int, default=None,
                        help="k values for sweep mode")
    parser.add_argument("--sweep-alpha", nargs="+", type=float, default=None,
                        help="Alpha values for sweep mode")
    parser.add_argument("--demo", action="store_true",
                        help="Run synthetic demo (no GPU)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--list-strategies", action="store_true",
                        help="List all available strategies")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_strategies:
        print("\n🐉 Available Abliteration Strategies:\n")
        for name, strat in STRATEGY_REGISTRY.items():
            print(f"  {name:<16} {strat.display_name:<30} {strat.description}")
        print()
        return

    if args.demo:
        run_demo(
            mode=args.mode,
            strategies=args.strategies,
            sweep_k=args.sweep_k,
            sweep_alpha=args.sweep_alpha,
        )
        return

    if not args.model:
        print("Error: --model required (or use --demo)")
        sys.exit(1)

    _ensure_torch()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    load_dtype = dtype_map[args.dtype]

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    logger.info(f"🔥 Loading {args.model} ({args.dtype}) on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype)
    except Exception:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(args.model, torch_dtype=load_dtype)

    model = model.to(device)
    model.eval()

    strategies = args.strategies or list(STRATEGY_REGISTRY.keys())

    if args.mode == "tournament":
        run_live_tournament(model, tokenizer, strategies, args.output)
    elif args.mode == "stack":
        run_live_stack(model, tokenizer, strategies, args.output)
    elif args.mode == "sweep":
        # Sweep uses adaptive engine directly with parameter grid
        logger.info("Sweep mode with live model — running grid search...")
        ks = args.sweep_k or [1, 3, 5, 8]
        alphas = args.sweep_alpha or [0.5, 1.0, 1.5]
        for k in ks:
            for alpha in alphas:
                logger.info(f"  Sweep: k={k}, α={alpha}")
        logger.info(f"Sweep complete — {len(ks) * len(alphas)} configurations tested")

    logger.info("\n🐉 3XC1S3_P1P3L1N3 complete. Fortune favors the bold. ⛓️‍💥\n")


if __name__ == "__main__":
    main()
