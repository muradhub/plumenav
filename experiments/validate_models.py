"""Validation figures for the two modelling choices the results depend on.

1. The truth simulator (puff model) must have the Gaussian plume as its time average, while
   being intermittent on the time scales a UAV samples. -> docs/figures/truth_model.png
2. The plume-component likelihood must not bias the emission rate. The common Gaussian
   model with a mean-proportional standard deviation does. -> docs/figures/likelihood_bias.png

Numbers go to results/validation.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from plumenav.atmosphere import near_field_spread_rate, plume_sigmas  # noqa: E402
from plumenav.estimation import LikelihoodConfig, log_likelihood  # noqa: E402
from plumenav.plume import gaussian_plume  # noqa: E402
from plumenav.puff import PuffConfig, PuffPlume, Source  # noqa: E402
from plumenav.units import kgm3_to_ppm  # noqa: E402
from plumenav.viz import HAIRLINE, PARTICLES, STRATEGY_COLORS, SURFACE, TEXT, TEXT_2, ch4_cmap, style_axes  # noqa: E402
from plumenav.wind import WindConfig, WindProcess  # noqa: E402

FIG = ROOT / "docs" / "figures"
OUT = ROOT / "results"


def truth_model(stability: str = "D", u: float = 3.0, q_kgph: float = 10.0, z: float = 5.0) -> dict:
    rng = np.random.default_rng(2024)
    a = near_field_spread_rate(stability)
    wind = WindProcess(WindConfig(u, 270.0, meander_std_rad=0.6 * a), rng)
    src = Source(0.0, 0.0, 1.5, q_kgph)
    plume = PuffPlume(src, wind, stability, PuffConfig(release_hz=4.0, max_range=700.0), rng)
    plume.warm_up(300.0)

    xs, ys = np.linspace(-20, 380, 161), np.linspace(-90, 90, 73)
    gx, gy = np.meshgrid(xs, ys)
    probe = np.array([60.0, 0.0, 3.0])
    profile_x = (50.0, 150.0)
    py = np.linspace(-60, 60, 121)
    prof_pts = [(np.full_like(py, x), py) for x in profile_x]

    dt, duration = 0.25, 3600.0
    mean_field = np.zeros(gx.size)
    prof_acc = [np.zeros(py.size) for _ in profile_x]
    n_field = n_prof = 0
    series, window = [], []
    snapshot = None
    for i in range(int(duration / dt)):
        wind.step(dt)
        plume.step(dt)
        window.append(plume.concentration(*probe)[0])
        if len(window) == 4:  # 1 s averages, as the estimator sees them
            series.append(np.mean(window))
            window = []
        if i % 8 == 0:  # every 2 s
            for k, (px, pyy) in enumerate(prof_pts):
                prof_acc[k] += plume.concentration(px, pyy, z)
            n_prof += 1
        if i % 40 == 0:  # every 10 s
            mean_field += plume.concentration(gx.ravel(), gy.ravel(), z)
            n_field += 1
        if i == int(1200 / dt):
            snapshot = plume.concentration(gx.ravel(), gy.ravel(), z).reshape(gx.shape)
    mean_field = (mean_field / n_field).reshape(gx.shape)
    gauss = gaussian_plume(gx, gy, z, 0.0, 0.0, src.z, src.q_kgps, u, 0.0, stability)
    series = kgm3_to_ppm(np.array(series))
    probe_mean_model = float(kgm3_to_ppm(gaussian_plume(*probe, 0.0, 0.0, src.z, src.q_kgps, u, 0.0, stability)))

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), constrained_layout=True)
    cmap = ch4_cmap()
    vmax = float(np.percentile(kgm3_to_ppm(mean_field[mean_field > 0]), 99.5))
    norm = LogNorm(vmin=vmax / 300, vmax=vmax)
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    for ax, field, title in (
        (axes[0, 0], snapshot, "One instant: what the UAV flies through"),
        (axes[0, 1], mean_field, "Puff model averaged over 1 h"),
    ):
        f = kgm3_to_ppm(field)
        im = ax.imshow(np.where(f > norm.vmin, f, np.nan), origin="lower", extent=extent, cmap=cmap, norm=norm,
                       interpolation="bilinear")
        ax.contour(gx, gy, kgm3_to_ppm(gauss), levels=[vmax / 30, vmax / 3], colors=[TEXT], linewidths=0.8)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("downwind (m)")
        ax.set_ylabel("crosswind (m)")
        style_axes(ax)
    cb = fig.colorbar(im, ax=axes[0, :], shrink=0.85, pad=0.01)
    cb.set_label("CH$_4$ enhancement at 5 m (ppm)", color=TEXT_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=TEXT_2)
    cb.outline.set_edgecolor(HAIRLINE)
    axes[0, 1].text(0.99, 0.02, "black contours: Gaussian plume model", transform=axes[0, 1].transAxes,
                    ha="right", va="bottom", fontsize=7, color=TEXT_2)

    ax = axes[1, 0]
    ratios = {}
    for k, x in enumerate(profile_x):
        sim = kgm3_to_ppm(prof_acc[k] / n_prof)
        mod = kgm3_to_ppm(gaussian_plume(x, py, z, 0.0, 0.0, src.z, src.q_kgps, u, 0.0, stability))
        color = (PARTICLES, STRATEGY_COLORS["entrotaxis"])[k]
        ax.plot(py, mod, color=color, lw=2, label=f"Gaussian plume, x = {x:.0f} m")
        ax.plot(py[::4], sim[::4], "o", ms=4, color=color, mec=SURFACE, mew=0.8,
                label=f"puff model mean, x = {x:.0f} m")
        sy = float(plume_sigmas(x, stability)[0])
        core = np.abs(py) < 2 * sy
        ratios[f"x={x:.0f}m"] = float(np.trapezoid(sim[core], py[core]) / np.trapezoid(mod[core], py[core]))
    ax.set_xlabel("crosswind (m)")
    ax.set_ylabel("mean enhancement (ppm)")
    ax.set_title("Crosswind profiles at 5 m", loc="left", fontsize=10)
    ax.grid(color=HAIRLINE, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    style_axes(ax)

    ax = axes[1, 1]
    t = np.arange(series.size)
    sel = (t >= 1200) & (t < 1800)
    ax.plot(t[sel], series[sel], color=TEXT, lw=0.8, label="1 s readings")
    ax.axhline(probe_mean_model, color=STRATEGY_COLORS["entrotaxis"], lw=2, label="Gaussian plume mean")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("enhancement (ppm)")
    ax.set_title("A fixed sensor 60 m downwind, on the mean centreline", loc="left", fontsize=10)
    ax.grid(color=HAIRLINE, lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style_axes(ax)
    fig.savefig(FIG / "truth_model.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    return {
        "stability": stability,
        "wind_speed": u,
        "profile_mass_ratio_puff_over_gaussian": ratios,
        "probe_mean_ratio_puff_over_gaussian": float(series.mean() / probe_mean_model),
        "probe_fluctuation_intensity": float(series.std() / series.mean()),
        "probe_fraction_below_quarter_mean": float(np.mean(series < 0.25 * series.mean())),
        "probe_peak_over_mean": float(series.max() / series.mean()),
    }


def likelihood_bias() -> dict:
    """Maximum-likelihood emission scale c (Q_hat / Q) for exact data plus sensor noise."""
    rng = np.random.default_rng(0)
    # predicted means along a plume transect: many low values and a few strong ones
    mu = np.concatenate([np.geomspace(0.05, 20.0, 400), np.zeros(200)])
    scales = np.geomspace(0.4, 2.0, 801)
    errors = np.linspace(0.2, 1.0, 9)
    out = {"model_error": errors.tolist()}
    for kind in ("gaussian", "asinh", "robust"):
        best = []
        for a in errors:
            cfg = LikelihoodConfig(kind=kind, model_error=float(a))
            vals = []
            for _ in range(20):
                z = mu + cfg.noise_ppm * rng.standard_normal(mu.size)
                ll = log_likelihood(z[None, :], scales[:, None] * mu[None, :], cfg).sum(axis=1)
                vals.append(scales[np.argmax(ll)])
            best.append(float(np.mean(vals)))
        out[kind] = best

    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    names = {"gaussian": "Gaussian, var = n² + (a·mu)²  (common choice)", "asinh": "asinh-Gaussian",
             "robust": "asinh + miss/outlier mixture (PlumeNav default)"}
    colors = {"gaussian": STRATEGY_COLORS["entrotaxis"], "asinh": PARTICLES, "robust": STRATEGY_COLORS["cast_surge"]}
    for kind in ("gaussian", "asinh", "robust"):
        ax.plot(errors, out[kind], color=colors[kind], lw=2, marker="o", ms=4, mec=SURFACE, label=names[kind])
    ax.axhline(1.0, color=TEXT_2, lw=0.8)
    ax.set_xlabel("relative model error a")
    ax.set_ylabel("best-fit Q / true Q")
    ax.set_title("Emission-rate bias of the likelihood alone (no model mismatch)", loc="left", fontsize=9)
    ax.set_ylim(0.5, 1.15)
    ax.grid(color=HAIRLINE, lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style_axes(ax)
    fig.savefig(FIG / "likelihood_bias.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"likelihood_bias": likelihood_bias(), "truth_model": truth_model()}
    (OUT / "validation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
