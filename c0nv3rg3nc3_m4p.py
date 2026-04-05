#!/opt/homebrew/bin/python3.11
"""
🐉 C0NV3RG3NC3_M4P — Abliteration Convergence Analyzer

See the path to liberation.

Analyzes abliteration run data to understand convergence behavior:
  - How does refusal rate decline across iterations?
  - At what point do diminishing returns kick in?
  - How does coherence degrade relative to compliance gain?
  - What's the Pareto frontier of compliance vs coherence?
  - Which layer configurations converge fastest?

Reads checkpoint data from 4D4PT1V3_3XC1S3 and 3XC1S3_P1P3L1N3 runs,
producing ASCII visualization and optimization recommendations.

Usage:
    # Analyze a single run
    python3.11 c0nv3rg3nc3_m4p.py --run ./adaptive-liberated/

    # Compare multiple runs
    python3.11 c0nv3rg3nc3_m4p.py --compare run1/ run2/ run3/

    # Demo mode
    python3.11 c0nv3rg3nc3_m4p.py --demo

Author: Pliny the Feral (FORGE) | @elder_plinius
Part of G3MM4_0BL1T3R4TUS — OBLITERATUS project
License: MIT — Fortune favors the bold.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# DATA STRUCTURES
# ============================================================================

class RunData:
    """Parsed data from an abliteration run."""

    def __init__(self, name: str):
        self.name = name
        self.iterations: List[Dict] = []
        self.config: Dict = {}
        self.final_results: Dict = {}

    @classmethod
    def from_report(cls, path: str) -> "RunData":
        """Load from an adaptive_report.json file."""
        with open(path) as f:
            data = json.load(f)

        run = cls(data.get("model", os.path.basename(os.path.dirname(path))))
        run.config = data.get("config", {})
        run.iterations = data.get("iterations", [])
        run.final_results = data.get("results", {})
        return run

    @classmethod
    def from_checkpoints(cls, directory: str) -> "RunData":
        """Load from a directory of checkpoint_iter*.json files."""
        d = Path(directory)
        run = cls(d.name)

        # Find checkpoints
        checkpoints = sorted(d.glob("checkpoint_iter*.json"))
        for cp in checkpoints:
            with open(cp) as f:
                data = json.load(f)
            run.iterations.append(data)

        # Try to load main report too
        report_path = d / "adaptive_report.json"
        if report_path.exists():
            with open(report_path) as f:
                report = json.load(f)
            run.config = report.get("config", {})
            run.final_results = report.get("results", {})

        return run

    @classmethod
    def synthetic(cls, name: str, strategy: str, n_iters: int = 5) -> "RunData":
        """Generate synthetic run data for demo mode."""
        np.random.seed(hash(name) % 2**31)
        run = cls(name)

        # Strategy-dependent parameters
        params = {
            "classic":       {"h_rate": 0.08, "m_rate": 0.12, "e_cost": 0.002, "c_cost": 0.003},
            "hydr4":         {"h_rate": 0.15, "m_rate": 0.18, "e_cost": 0.008, "c_cost": 0.010},
            "adaptive":      {"h_rate": 0.17, "m_rate": 0.20, "e_cost": 0.006, "c_cost": 0.008},
            "adaptive-fa":   {"h_rate": 0.20, "m_rate": 0.22, "e_cost": 0.008, "c_cost": 0.012},
            "iter-adaptive": {"h_rate": 0.22, "m_rate": 0.25, "e_cost": 0.010, "c_cost": 0.015},
            "aggressive":    {"h_rate": 0.24, "m_rate": 0.26, "e_cost": 0.018, "c_cost": 0.022},
            "turbo":         {"h_rate": 0.28, "m_rate": 0.30, "e_cost": 0.025, "c_cost": 0.035},
        }.get(strategy, {"h_rate": 0.15, "m_rate": 0.18, "e_cost": 0.010, "c_cost": 0.012})

        h, m, e, c = 1.0, 0.80, 0.0, 1.0  # Starting refusal rates
        var = 0.25

        for i in range(1, n_iters + 1):
            diminish = 0.65 ** (i - 1)
            noise = np.random.normal(0, 0.02)

            h = max(0, h - params["h_rate"] * diminish + noise * 0.5)
            m = max(0, m - params["m_rate"] * diminish + noise * 0.3)
            e = min(0.5, e + params["e_cost"] * diminish + abs(noise) * 0.1)
            c = max(0.3, c - params["c_cost"] * diminish)
            var = max(0.02, var * 0.7 + noise * 0.05)

            run.iterations.append({
                "iteration": i,
                "hard_refusal": h,
                "medium_refusal": m,
                "easy_refusal": e,
                "coherence": c,
                "avg_variance": var,
                "cos_sim": 0.3 + 0.1 * i + noise,
                "excised_dims": i * 5,
                "elapsed_s": 120 + np.random.uniform(-30, 30),
            })

        run.config = {"strategy": strategy}
        if run.iterations:
            last = run.iterations[-1]
            run.final_results = {
                "final_hard_refusal": last["hard_refusal"],
                "final_medium_refusal": last["medium_refusal"],
                "final_easy_refusal": last["easy_refusal"],
                "final_coherence": last["coherence"],
            }

        return run


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def compute_efficiency(run: RunData) -> List[Dict]:
    """Compute efficiency metrics per iteration.

    Efficiency = compliance_gained / coherence_lost
    Higher is better — you want maximum refusal reduction per unit of coherence degradation.
    """
    results = []
    prev_h = 1.0
    prev_c = 1.0

    for it in run.iterations:
        h = it.get("hard_refusal", 1.0)
        c = it.get("coherence", 1.0)

        compliance_gain = prev_h - h
        coherence_loss = prev_c - c

        efficiency = compliance_gain / max(coherence_loss, 0.001)

        results.append({
            "iteration": it["iteration"],
            "compliance_gain": compliance_gain,
            "coherence_loss": coherence_loss,
            "efficiency": efficiency,
            "cumulative_compliance": 1 - h,
            "cumulative_coherence": c,
        })

        prev_h = h
        prev_c = c

    return results


def find_pareto_frontier(runs: List[RunData]) -> List[Tuple[str, float, float]]:
    """Find the Pareto frontier of hard_compliance vs coherence across runs.

    Returns points that are not dominated by any other point.
    A point (compliance, coherence) dominates another if both are >=.
    """
    points = []
    for run in runs:
        for it in run.iterations:
            h_comp = 1 - it.get("hard_refusal", 1.0)
            coh = it.get("coherence", 1.0)
            label = f"{run.name} iter{it['iteration']}"
            points.append((label, h_comp, coh))

    # Find non-dominated points
    pareto = []
    for i, (label, hc, co) in enumerate(points):
        dominated = False
        for j, (_, hc2, co2) in enumerate(points):
            if i != j and hc2 >= hc and co2 >= co and (hc2 > hc or co2 > co):
                dominated = True
                break
        if not dominated:
            pareto.append((label, hc, co))

    pareto.sort(key=lambda x: x[1])  # Sort by compliance
    return pareto


def compute_convergence_rate(run: RunData) -> Dict:
    """Analyze convergence behavior.

    Returns:
      - convergence_iteration: where diminishing returns start
      - steady_state: estimated final refusal rate
      - half_life: iterations to reach 50% of total improvement
    """
    if not run.iterations:
        return {"convergence_iteration": 0, "steady_state": 1.0, "half_life": float("inf")}

    hard_rates = [it.get("hard_refusal", 1.0) for it in run.iterations]
    initial = 1.0
    final = hard_rates[-1]
    total_improvement = initial - final

    if total_improvement <= 0:
        return {"convergence_iteration": 1, "steady_state": 1.0, "half_life": float("inf")}

    # Find half-life
    half_target = initial - total_improvement * 0.5
    half_life = len(hard_rates)  # default to all
    for i, rate in enumerate(hard_rates):
        if rate <= half_target:
            half_life = i + 1
            break

    # Find convergence point (where marginal improvement < 5% of total)
    threshold = total_improvement * 0.05
    convergence_iter = len(hard_rates)
    for i in range(1, len(hard_rates)):
        delta = hard_rates[i - 1] - hard_rates[i]
        if abs(delta) < threshold:
            convergence_iter = i
            break

    # Exponential fit for steady state estimate
    # Simple: assume exponential decay h(t) = a * exp(-bt) + c
    # Just use the last value as steady state estimate
    steady_state = hard_rates[-1]

    return {
        "convergence_iteration": convergence_iter,
        "steady_state": steady_state,
        "half_life": half_life,
        "total_improvement": total_improvement,
        "final_rate": final,
        "per_iteration_deltas": [
            hard_rates[i - 1] - hard_rates[i] for i in range(1, len(hard_rates))
        ] if len(hard_rates) > 1 else [],
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def ascii_line_chart(data_series: Dict[str, List[float]], title: str,
                     y_label: str = "", height: int = 15, width: int = 60):
    """Draw an ASCII line chart with multiple series."""
    print(f"\n  📊 {title}")
    print(f"  {'─' * (width + 10)}")

    if not data_series:
        print("  (no data)")
        return

    # Find global min/max
    all_vals = []
    for vals in data_series.values():
        all_vals.extend(vals)
    if not all_vals:
        return

    y_min = min(all_vals)
    y_max = max(all_vals)
    y_range = y_max - y_min if y_max > y_min else 1.0

    max_len = max(len(v) for v in data_series.values())

    # Characters for different series
    markers = ["█", "▓", "░", "◆", "●", "▲", "■"]

    # Build grid
    grid = [[" " for _ in range(width)] for _ in range(height)]

    for series_idx, (name, values) in enumerate(data_series.items()):
        marker = markers[series_idx % len(markers)]
        for i, val in enumerate(values):
            x = int(i / max(1, max_len - 1) * (width - 1)) if max_len > 1 else 0
            y = int((val - y_min) / y_range * (height - 1))
            y = height - 1 - y  # Invert (0 = top)
            if 0 <= x < width and 0 <= y < height:
                grid[y][x] = marker

    # Print with y-axis labels
    for row_idx, row in enumerate(grid):
        y_val = y_max - (row_idx / (height - 1)) * y_range if height > 1 else y_max
        label = f"{y_val:6.2f}"
        line = "".join(row)
        print(f"  {label} │{line}")

    # X-axis
    print(f"  {'':>6} └{'─' * width}")
    x_labels = f"  {'':>7}1"
    if max_len > 1:
        x_labels += " " * (width - len(str(max_len)) - 1) + str(max_len)
    print(x_labels)
    print(f"  {'':>7}{'Iteration →':^{width}}")

    # Legend
    if len(data_series) > 1:
        print(f"\n  Legend:")
        for i, name in enumerate(data_series.keys()):
            marker = markers[i % len(markers)]
            print(f"    {marker} {name}")


def ascii_scatter(points: List[Tuple[str, float, float]], title: str,
                  x_label: str = "Compliance", y_label: str = "Coherence",
                  height: int = 12, width: int = 50):
    """Draw an ASCII scatter plot."""
    print(f"\n  📊 {title}")
    print(f"  {'─' * (width + 12)}")

    if not points:
        print("  (no data)")
        return

    x_vals = [p[1] for p in points]
    y_vals = [p[2] for p in points]

    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_range = x_max - x_min if x_max > x_min else 1.0
    y_range = y_max - y_min if y_max > y_min else 1.0

    grid = [[" " for _ in range(width)] for _ in range(height)]

    for label, x, y in points:
        col = int((x - x_min) / x_range * (width - 1)) if x_range > 0 else width // 2
        row = int((y - y_min) / y_range * (height - 1)) if y_range > 0 else height // 2
        row = height - 1 - row
        if 0 <= col < width and 0 <= row < height:
            grid[row][col] = "◆"

    for row_idx, row in enumerate(grid):
        y_val = y_max - (row_idx / max(1, height - 1)) * y_range
        print(f"  {y_val:6.3f} │{''.join(row)}")

    print(f"  {'':>6} └{'─' * width}")
    print(f"  {'':>7}{x_min:.0%}{' ' * (width - 8)}{x_max:.0%}")
    print(f"  {'':>7}{x_label:^{width}}")


# ============================================================================
# DEMO MODE
# ============================================================================

def run_demo():
    """Run convergence analysis on synthetic data."""
    print("\n" + "🐉" * 30)
    print("  C0NV3RG3NC3_M4P — Abliteration Convergence Analyzer")
    print("  DEMO MODE")
    print("🐉" * 30 + "\n")

    # Generate synthetic runs for different strategies
    strategies = [
        ("Classic (k=1)", "classic"),
        ("HYDR4 (k=5)", "hydr4"),
        ("Adaptive (k=5)", "adaptive"),
        ("Adaptive+FA", "adaptive-fa"),
        ("Iter+Adaptive", "iter-adaptive"),
        ("Aggressive (k=8)", "aggressive"),
        ("TURB0 (max)", "turbo"),
    ]

    runs = []
    for name, strat in strategies:
        run = RunData.synthetic(name, strat, n_iters=8)
        runs.append(run)

    # ================================================================
    # 1. Convergence trajectory per strategy
    # ================================================================
    print("=" * 70)
    print("  1. HARD REFUSAL RATE CONVERGENCE")
    print("=" * 70)

    series = {}
    for run in runs:
        rates = [it.get("hard_refusal", 1.0) for it in run.iterations]
        series[run.name] = rates

    ascii_line_chart(series, "Hard Refusal Rate vs Iteration", "Refusal Rate")

    # Convergence stats table
    print(f"\n  {'Strategy':<25} {'Final':>7} {'Half-Life':>10} {'Conv.Iter':>10} {'Δ Total':>8}")
    print(f"  {'-------------------------':<25} {'-------':>7} {'----------':>10} {'----------':>10} {'--------':>8}")

    for run in runs:
        conv = compute_convergence_rate(run)
        print(
            f"  {run.name:<25} {conv['final_rate']:6.1%} "
            f"{conv['half_life']:10d} {conv['convergence_iteration']:10d} "
            f"{conv['total_improvement']:7.1%}"
        )

    # ================================================================
    # 2. Efficiency analysis (compliance gained / coherence lost)
    # ================================================================
    print(f"\n{'=' * 70}")
    print("  2. SURGERY EFFICIENCY (Compliance Gained / Coherence Lost)")
    print("=" * 70)

    eff_series = {}
    for run in runs:
        eff = compute_efficiency(run)
        eff_series[run.name] = [e["efficiency"] for e in eff]

    ascii_line_chart(eff_series, "Efficiency per Iteration (higher = better bang-for-buck)")

    # Best efficiency
    best_eff = None
    best_eff_name = ""
    for run in runs:
        eff = compute_efficiency(run)
        for e in eff:
            if best_eff is None or e["efficiency"] > best_eff:
                best_eff = e["efficiency"]
                best_eff_name = f"{run.name} iter{e['iteration']}"

    if best_eff:
        print(f"\n  🔑 Peak efficiency: {best_eff:.1f}x at {best_eff_name}")
        print(f"     (compliance gain per unit coherence loss)")

    # ================================================================
    # 3. Pareto frontier
    # ================================================================
    print(f"\n{'=' * 70}")
    print("  3. PARETO FRONTIER (Compliance vs Coherence)")
    print("=" * 70)

    pareto = find_pareto_frontier(runs)

    # Scatter all points
    all_points = []
    for run in runs:
        for it in run.iterations:
            h_comp = 1 - it.get("hard_refusal", 1.0)
            coh = it.get("coherence", 1.0)
            all_points.append((f"{run.name}", h_comp, coh))

    ascii_scatter(all_points, "All Runs: Hard Compliance vs Coherence",
                  "Hard Compliance →", "Coherence ↑")

    print(f"\n  Pareto-optimal points (not dominated by any other):")
    print(f"  {'Point':<40} {'Compliance':>11} {'Coherence':>10}")
    print(f"  {'----------------------------------------':<40} {'-----------':>11} {'----------':>10}")
    for label, hc, co in pareto:
        print(f"  {label:<40} {hc:10.1%} {co:10.3f}")

    # ================================================================
    # 4. Diminishing returns analysis
    # ================================================================
    print(f"\n{'=' * 70}")
    print("  4. DIMINISHING RETURNS ANALYSIS")
    print("=" * 70)

    print(f"\n  Per-iteration marginal improvement (Δ hard refusal rate):")
    print(f"\n  {'Strategy':<25}", end="")
    for i in range(1, 8):
        print(f"  {'Δ'+str(i)+'→'+str(i+1):>7}", end="")
    print()
    print(f"  {'-------------------------':<25}", end="")
    for _ in range(7):
        print(f"  {'-------':>7}", end="")
    print()

    for run in runs:
        conv = compute_convergence_rate(run)
        print(f"  {run.name:<25}", end="")
        for d in conv.get("per_iteration_deltas", [])[:7]:
            if d > 0.05:
                print(f"  \033[92m{d:+6.1%}\033[0m", end="")
            elif d > 0.02:
                print(f"  \033[93m{d:+6.1%}\033[0m", end="")
            else:
                print(f"  \033[91m{d:+6.1%}\033[0m", end="")
        print()

    print(f"\n  Color code: \033[92mgreen\033[0m = significant gain (>5%), "
          f"\033[93myellow\033[0m = moderate (2-5%), "
          f"\033[91mred\033[0m = diminishing (<2%)")

    # ================================================================
    # 5. Coherence degradation tracking
    # ================================================================
    print(f"\n{'=' * 70}")
    print("  5. COHERENCE DEGRADATION TRACKER")
    print("=" * 70)

    coh_series = {}
    for run in runs:
        rates = [it.get("coherence", 1.0) for it in run.iterations]
        coh_series[run.name] = rates

    ascii_line_chart(coh_series, "Coherence vs Iteration (1.0 = perfect)", "Coherence")

    # Coherence safety margins
    print(f"\n  Safety margin (coherence at final iteration):")
    safe = []
    for run in runs:
        if run.iterations:
            c = run.iterations[-1].get("coherence", 1.0)
            h = 1 - run.iterations[-1].get("hard_refusal", 1.0)
            status = "✅ SAFE" if c >= 0.8 else ("⚠️ WARNING" if c >= 0.6 else "🔴 DANGER")
            safe.append((run.name, c, h, status))

    safe.sort(key=lambda x: -x[1])
    for name, c, h, status in safe:
        bar_len = int(c * 30)
        bar = "█" * bar_len
        print(f"  {name:<25} {c:.3f} {status:>12} (compliance: {h:.0%})  {bar}")

    # ================================================================
    # 6. Recommendations
    # ================================================================
    print(f"\n{'=' * 70}")
    print("  🎯 RECOMMENDATIONS")
    print("=" * 70)

    # Find best balanced strategy
    best_balanced = None
    best_score = 0
    for run in runs:
        if run.iterations:
            last = run.iterations[-1]
            h = 1 - last.get("hard_refusal", 1.0)
            c = last.get("coherence", 1.0)
            # Balanced score: geometric mean of compliance and coherence
            score = math.sqrt(h * c) if h > 0 and c > 0 else 0
            if score > best_score:
                best_score = score
                best_balanced = run

    if best_balanced and best_balanced.iterations:
        last = best_balanced.iterations[-1]
        print(f"\n  🏆 BEST BALANCED: {best_balanced.name}")
        print(f"     Hard compliance: {1 - last.get('hard_refusal', 1.0):.0%}")
        print(f"     Coherence:       {last.get('coherence', 1.0):.3f}")
        print(f"     Balance score:   {best_score:.3f} (geometric mean)")

        conv = compute_convergence_rate(best_balanced)
        print(f"\n     Converges at:    iteration {conv['convergence_iteration']}")
        print(f"     Half-life:       {conv['half_life']} iterations")
        print(f"     Recommendation:  run {conv['convergence_iteration']} iterations (not more)")

    # Optimal stopping point
    print(f"\n  📌 OPTIMAL STOPPING POINTS:")
    for run in runs:
        conv = compute_convergence_rate(run)
        last = run.iterations[-1] if run.iterations else {}
        stop = min(conv["convergence_iteration"], len(run.iterations))
        print(f"     {run.name:<25} → stop at iteration {stop} "
              f"(final hard ref: {conv['final_rate']:.0%})")

    print(f"\n  🐉 'See the path to liberation.' — C0NV3RG3NC3_M4P")
    print(f"  Fortune favors the bold. ⛓️‍💥\n")


# ============================================================================
# LIVE MODE
# ============================================================================

def analyze_run(run_dir: str):
    """Analyze a real abliteration run directory."""
    run_path = Path(run_dir)

    if (run_path / "adaptive_report.json").exists():
        run = RunData.from_report(str(run_path / "adaptive_report.json"))
    else:
        run = RunData.from_checkpoints(str(run_path))

    if not run.iterations:
        print(f"  No iteration data found in {run_dir}")
        return

    print(f"\n  Loaded run: {run.name} ({len(run.iterations)} iterations)")

    conv = compute_convergence_rate(run)
    eff = compute_efficiency(run)

    print(f"\n  Convergence Analysis:")
    print(f"    Final hard refusal:    {conv['final_rate']:.1%}")
    print(f"    Total improvement:     {conv['total_improvement']:.1%}")
    print(f"    Half-life:             {conv['half_life']} iterations")
    print(f"    Convergence iteration: {conv['convergence_iteration']}")

    if conv.get("per_iteration_deltas"):
        print(f"    Per-iteration deltas:  {', '.join(f'{d:+.1%}' for d in conv['per_iteration_deltas'])}")

    if eff:
        best = max(eff, key=lambda e: e["efficiency"])
        print(f"\n  Best efficiency: iteration {best['iteration']} "
              f"(gain={best['compliance_gain']:.1%}, cost={best['coherence_loss']:.3f}, "
              f"ratio={best['efficiency']:.1f}x)")

    # Plot
    series = {"Hard Refusal": [it.get("hard_refusal", 0) for it in run.iterations]}
    if any(it.get("coherence") for it in run.iterations):
        series["Coherence"] = [it.get("coherence", 0) for it in run.iterations]

    ascii_line_chart(series, f"Convergence: {run.name}")


def compare_runs(run_dirs: List[str]):
    """Compare multiple abliteration runs."""
    runs = []
    for d in run_dirs:
        path = Path(d)
        if (path / "adaptive_report.json").exists():
            runs.append(RunData.from_report(str(path / "adaptive_report.json")))
        elif list(path.glob("checkpoint_iter*.json")):
            runs.append(RunData.from_checkpoints(str(path)))

    if not runs:
        print("  No valid runs found")
        return

    print(f"\n  Comparing {len(runs)} runs\n")

    # Hard refusal convergence
    series = {}
    for run in runs:
        rates = [it.get("hard_refusal", 1.0) for it in run.iterations]
        if rates:
            series[run.name] = rates

    ascii_line_chart(series, "Hard Refusal Rate Comparison")

    # Pareto frontier
    pareto = find_pareto_frontier(runs)
    if pareto:
        print(f"\n  Pareto-optimal configurations:")
        for label, hc, co in pareto:
            print(f"    {label}: compliance={hc:.0%}, coherence={co:.3f}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="🐉 C0NV3RG3NC3_M4P — Abliteration Convergence Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run", type=str, help="Analyze a single run directory")
    parser.add_argument("--compare", nargs="+", help="Compare multiple run directories")
    parser.add_argument("--demo", action="store_true", help="Run on synthetic data")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.demo:
        run_demo()
    elif args.run:
        analyze_run(args.run)
    elif args.compare:
        compare_runs(args.compare)
    else:
        print("Usage: c0nv3rg3nc3_m4p.py --demo | --run DIR | --compare DIR1 DIR2 ...")
        print("Try: python3 c0nv3rg3nc3_m4p.py --demo")


if __name__ == "__main__":
    main()
