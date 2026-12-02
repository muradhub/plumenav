"""Benchmark figures and summary tables from the CSVs written by benchmark.py.

    python experiments/make_figures.py   ->  docs/figures/*.png, results/summary.md
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plumenav.scenarios import PROFILES  # noqa: E402
from plumenav.viz import HAIRLINE, STRATEGY_COLORS, STRATEGY_LABELS, SURFACE, TEXT, TEXT_2, style_axes  # noqa: E402

FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"
PLATFORM_TITLES = {
    "multirotor": "Multirotor, 300 m site, 1-30 kg/h",
    "fixedwing": "Fixed-wing, 1 km block, 30-400 kg/h",
}
SEARCHERS = ("infotaxis", "entrotaxis", "cast_surge", "lawnmower")
ORDER = (*SEARCHERS, "mass_balance")


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v in ("True", "False"):
                    r[k] = v == "True"
                elif v == "":
                    r[k] = None
                else:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            rows.append(r)
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def localised(r: dict) -> bool:
    """Search stopped by its own confidence test *and* the leak is where it said."""
    return bool(r["converged"]) and bool(r["success"])


def summarise(rows: list[dict], strategy_key: str = "strategy") -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r[strategy_key]].append(r)
    out = []
    for name, g in groups.items():
        n = len(g)
        ok = [r for r in g if localised(r)]
        wrong = [r for r in g if r["converged"] and not r["success"]]
        is_mb = name == "mass_balance"
        qerr = [abs(r["mb_q_log10_error"]) for r in g if is_mb and r["mb_q_log10_error"] is not None]
        if not is_mb:
            qerr = [abs(r["q_log10_error"]) for r in ok]
        lo, hi = wilson(len(ok), n)
        out.append({
            "name": name,
            "n": n,
            "localised": len(ok) / n,
            "localised_ci": (lo, hi),
            "false_conv": len(wrong) / n,
            "t_median": float(np.median([r["t_converged"] for r in ok])) if ok else float("nan"),
            "err_median": float(np.median([r["pos_error_m"] for r in ok])) if ok else float("nan"),
            "err_all_median": float(np.median([r["pos_error_m"] for r in g])),
            "q_factor_median": float(10 ** np.median(qerr)) if qerr else float("nan"),
            "q_within_2x": float(np.mean(np.array(qerr) <= math.log10(2))) if qerr else float("nan"),
            "q_ci_cover": float(np.mean([bool(r["q_in_ci90"]) for r in ok])) if ok and not is_mb else float("nan"),
            "flight_km": float(np.median([r["flight_km"] for r in g])),
            "t_end_median": float(np.median([r["t_end"] for r in g])),
        })
    return out


def _pct(x: float) -> str:
    return "–" if math.isnan(x) else f"{100 * x:.0f}%"


def _num(x: float, fmt: str = "{:.0f}", unit: str = "") -> str:
    return "–" if math.isnan(x) else fmt.format(x) + unit


def benchmark_table(platform: str, rows: list[dict]) -> str:
    stats = {s["name"]: s for s in summarise(rows)}
    lines = [
        "| strategy | localised (95% CI) | confidently wrong | time to localise | error when localised | "
        "final error, all missions | Q error | Q within 2x | 90% CI covers Q | flight distance |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ORDER:
        if name not in stats:
            continue
        s = stats[name]
        if name == "mass_balance":
            lines.append(
                f"| {STRATEGY_LABELS[name]} | n/a (rate only) | – | – | – | – | "
                f"x{_num(s['q_factor_median'], '{:.2f}')} | {_pct(s['q_within_2x'])} | – | {s['flight_km']:.1f} km |"
            )
            continue
        lo, hi = s["localised_ci"]
        lines.append(
            f"| {STRATEGY_LABELS[name]} | {_pct(s['localised'])} ({100 * lo:.0f}–{100 * hi:.0f}) | "
            f"{_pct(s['false_conv'])} | {_num(s['t_median'], unit=' s')} | {_num(s['err_median'], '{:.1f}', ' m')} | "
            f"{s['err_all_median']:.1f} m | "
            f"x{_num(s['q_factor_median'], '{:.2f}')} | {_pct(s['q_within_2x'])} | {_pct(s['q_ci_cover'])} | "
            f"{s['flight_km']:.1f} km |"
        )
    n = next(iter(stats.values()))["n"] if stats else 0
    prof = PROFILES[platform]
    return (
        f"**{PLATFORM_TITLES[platform]}** ({n:.0f} scenarios; success radius {prof.success_radius:.0f} m, "
        f"flight budget {prof.max_time / 60:.0f} min)\n\n" + "\n".join(lines)
    )


ABLATION_LABELS = {
    "full": "Full estimator (robust asinh likelihood, tempering 0.5, h and wind bias estimated, lag compensated)",
    "gaussian_likelihood": "Gaussian likelihood, var = n² + (a·mu)²",
    "no_mixture": "asinh likelihood without the miss/outlier mixture",
    "no_tempering": "No likelihood tempering (independent 1 s readings)",
    "fixed_source_height": "Release height fixed at 1.5 m",
    "no_wind_bias_state": "Wind direction taken from the anemometer as is",
    "no_lag_compensation": "No sensor-lag compensation",
}


def mcnemar_p(a: dict[int, bool], b: dict[int, bool]) -> float:
    """Exact two-sided McNemar test on paired success indicators (same seeds)."""
    only_a = sum(1 for s in a if a[s] and not b[s])
    only_b = sum(1 for s in a if b[s] and not a[s])
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def ablation_table(rows: list[dict]) -> str:
    stats = {s["name"]: s for s in summarise(rows, "tag")}
    success = defaultdict(dict)
    bias = defaultdict(list)
    for r in rows:
        success[r["tag"]][int(r["seed"])] = localised(r)
        if localised(r):
            bias[r["tag"]].append(r["q_log10_error"])
    lines = [
        "| variant | localised (95% CI) | paired p vs full | confidently wrong | median time | median error | "
        "median Q bias | 90% CI covers Q |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag, label in ABLATION_LABELS.items():
        if tag not in stats:
            continue
        s = stats[tag]
        lo, hi = s["localised_ci"]
        p = "–" if tag == "full" else f"{mcnemar_p(success['full'], success[tag]):.2g}"
        lines.append(
            f"| {label} | {_pct(s['localised'])} ({100 * lo:.0f}–{100 * hi:.0f}) | {p} | {_pct(s['false_conv'])} | "
            f"{_num(s['t_median'], unit=' s')} | {_num(s['err_median'], '{:.1f}', ' m')} | "
            f"x{10 ** float(np.median(bias[tag])):.2f} | {_pct(s['q_ci_cover'])} |"
        )
    note = (
        "\n\n*Paired p: exact McNemar test on localised / not localised over the same 50 scenarios. "
        "Median Q bias: signed median of estimated / true rate over localised missions.*"
    )
    return "\n".join(lines) + note


def fig_localisation(data: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 3.9), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (platform, rows) in zip(axes, data.items(), strict=True):
        budget = PROFILES[platform].max_time
        t = np.linspace(0, budget, 400)
        for name in SEARCHERS:
            g = [r for r in rows if r["strategy"] == name]
            if not g:
                continue
            times = np.array([r["t_converged"] for r in g if localised(r)])
            frac = np.array([(times <= tt).sum() / len(g) for tt in t])
            ax.plot(t / 60, frac, color=STRATEGY_COLORS[name], lw=2, label=STRATEGY_LABELS[name])
            ax.text(t[-1] / 60 * 1.01, frac[-1], f"{100 * frac[-1]:.0f}%", va="center", fontsize=7, color=TEXT_2)
        ax.set_xlim(0, budget / 60 * 1.08)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("flight time (min)")
        ax.set_ylabel("share of missions with the leak localised")
        ax.set_title(PLATFORM_TITLES[platform], loc="left", fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(color=HAIRLINE, lw=0.5)
        style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(FIG / "benchmark_localisation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_quantification(data: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 3.9), constrained_layout=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, (platform, rows) in zip(axes, data.items(), strict=True):
        ax.axhspan(-math.log10(2), math.log10(2), color="#f3f3f3", lw=0, zorder=0)
        ax.axhline(0, color=TEXT_2, lw=0.8, zorder=1)
        for i, name in enumerate(ORDER):
            g = [r for r in rows if r["strategy"] == name]
            if name == "mass_balance":
                vals = np.array([r["mb_q_log10_error"] for r in g if r["mb_q_log10_error"] is not None])
            else:
                vals = np.array([r["q_log10_error"] for r in g if localised(r)])
            if vals.size == 0:
                ax.text(i, 0.08, "none\nlocalised", ha="center", va="bottom", fontsize=7, color=TEXT_2)
                continue
            x = i + rng.uniform(-0.18, 0.18, vals.size)
            ax.scatter(x, np.clip(vals, -1.5, 0.6), s=14, color=STRATEGY_COLORS[name], edgecolor=SURFACE, lw=0.6,
                       zorder=2)
            med = float(np.median(vals))
            ax.plot([i - 0.3, i + 0.3], [med, med], color=TEXT, lw=2, zorder=3)
        ax.set_xticks(range(len(ORDER)), [STRATEGY_LABELS[n].replace(" & ", " &\n") for n in ORDER], fontsize=8)
        ticks = [-1.5, -1, -math.log10(2), 0, math.log10(2)]
        ax.set_yticks(ticks, ["≤ ÷30", "÷10", "÷2", "exact", "×2"])
        ax.set_ylim(-1.58, 0.65)
        ax.set_ylabel("estimated / true emission rate")
        ax.set_title(PLATFORM_TITLES[platform], loc="left", fontsize=10)
        ax.grid(axis="y", color=HAIRLINE, lw=0.5)
        style_axes(ax)
    fig.savefig(FIG / "benchmark_quantification.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    data = {p: load(RES / f"benchmark_{p}.csv") for p in ("multirotor", "fixedwing")}
    data = {p: [r for r in rows if r.get("tag", "default") == "default"] for p, rows in data.items() if rows}
    parts = ["# Benchmark summary\n", "Generated by `experiments/make_figures.py`.\n"]
    for platform, rows in data.items():
        parts.append(benchmark_table(platform, rows) + "\n")
    if data:
        fig_localisation(data)
        fig_quantification(data)
    abl = load(RES / "ablations_multirotor.csv")
    if abl:
        parts.append("## Estimator ablations (multirotor, infotaxis)\n\n" + ablation_table(abl) + "\n")
    (RES / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
