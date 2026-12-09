"""Paper 3 figures: Bland-Altman stride time, error by pace x direction, speed prediction, 60 vs 30 fps.
Outputs: figures/paper3/fig{2..5}_*.pdf/.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "paper1"))
from figstyle import AQUA, BLUE, INK, INK2, MUTED, ORANGE, W1, W2, label_box, save  # noqa: E402
import analyze_rehab24 as A  # noqa: E402  (ba_repeated)

R = ROOT / "results" / "paper3"; OUT = ROOT / "figures" / "paper3"
PACE = {"SP": ("Slow", AQUA, "^"), "NP": ("Normal", BLUE, "o"), "FP": ("Fast", ORANGE, "s")}


def passes():
    p = pd.read_csv(R / "stats_acf_clip" / "passes.csv")
    return p[p.status == "ok"].dropna(subset=["mp_stride_time", "gr_stride_time"]).copy()


def fig2_bland_altman():
    p = passes()
    m = (p.mp_stride_time + p.gr_stride_time) / 2 * 1000; d = (p.mp_stride_time - p.gr_stride_time) * 1000
    bias, loa = A.ba_repeated(d.values, p.participant.values)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]
    for k in ["SP", "NP", "FP"]:
        g = p.pace == k
        ax.scatter(m[g], d[g], s=8, color=PACE[k][1], marker=PACE[k][2], alpha=0.55, lw=0, label=PACE[k][0])
    for yv, ls, txt in ((bias, "-", f"bias {bias:+.0f} ms"), (bias + loa, (0, (3, 2)), f"upper LoA {bias + loa:+.0f} ms"),
                        (bias - loa, (0, (3, 2)), f"lower LoA {bias - loa:+.0f} ms")):
        ax.axhline(yv, color=INK, lw=0.9, ls=ls)
        ax.annotate(txt, xy=(0.985, yv), xycoords=("axes fraction", "data"), va="center", ha="right", fontsize=7, color=INK,
                    bbox=label_box(), zorder=4)
    ax.set_xlabel("Mean of MediaPipe and GAITRite stride time (ms)"); ax.set_ylabel("MediaPipe − GAITRite (ms)")
    ax.set_title(f"All passes (n = {len(p)}, {p.participant.nunique()} participants)"); ax.legend(loc="upper left", markerscale=1.5)
    ax = axs[1]
    r = (p.mp_stride_time / p.gr_stride_time).clip(0.5, 2.3)
    ax.hist(r, bins=np.arange(0.5, 2.31, 0.025), color=BLUE)
    ax.set_yscale("log"); ax.set_xlabel("Ratio MediaPipe / GAITRite stride time"); ax.set_ylabel("Passes (log scale)")
    ax.set_title("Ratio distribution")
    ax.annotate(f"{(abs(r - 1) <= 0.05).mean() * 100:.0f}% within ±5%", xy=(1.0, 300), xytext=(1.25, 150), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.annotate("period doubling\n(gross errors)", xy=(2.0, 3), xytext=(1.55, 25), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    fig.subplots_adjust(wspace=0.32)
    save(fig, OUT, "fig2_bland_altman_stride")


def fig3_pace_direction():
    b = pd.read_csv(R / "stats_acf_clip" / "rq1_by_pace_direction.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for i, k in enumerate(["SP", "NP", "FP"]):
        for dx, dirn, mk, c in ((-0.13, "away", "o", BLUE), (0.13, "toward", "s", ORANGE)):
            r = b[(b.pace == k) & (b.direction == dirn)].iloc[0]
            ax.plot([r.mae_lo * 1000, r.mae_hi * 1000], [i + dx] * 2, color=c, lw=1.2, solid_capstyle="round")
            ax.plot(r.mae * 1000, i + dx, mk, color=c, ms=5.5, mec="white", mew=1.0,
                    label=("Walking away (posterior view)" if dirn == "away" else "Walking toward (anterior view)") if i == 0 else None)
    ax.set_yticks(range(3)); ax.set_yticklabels(["Slow", "Normal", "Fast"]); ax.invert_yaxis()
    ax.set_xlabel("Stride-time MAE (ms, 95% CI)"); ax.grid(axis="y", visible=False); ax.set_xlim(0, 150)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    save(fig, OUT, "fig3_error_by_pace_direction")


def fig4_speed():
    p = passes().dropna(subset=["gr_speed"]).copy()
    p["dir_away"] = (p.direction == "away").astype(float)
    p["logh_slope_signed"] = np.where(p.direction == "away", -p.logh_slope, p.logh_slope)
    feats = ["mp_cadence", "amp", "logh_slope_signed", "sway", "dir_away"]
    p = p.dropna(subset=feats).reset_index(drop=True)
    pred = np.full(len(p), np.nan); pace = np.full(len(p), np.nan)
    for q in p.participant.unique():                      # identical LOPO ridge as analyze_gait.rq2
        tr, te = (p.participant != q).values, (p.participant == q).values
        sc = StandardScaler().fit(p.loc[tr, feats])
        pred[te] = Ridge(alpha=1.0).fit(sc.transform(p.loc[tr, feats]), p.gr_speed[tr]).predict(sc.transform(p.loc[te, feats]))
        pace[te] = p.loc[te, "pace"].map(p.loc[tr].groupby("pace").gr_speed.mean()).values
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharex=True, sharey=True)
    for ax, yh, ttl in ((axs[0], pace, "Baseline: training mean per pace"), (axs[1], pred, "MediaPipe features (LOPO ridge)")):
        for k in ["SP", "NP", "FP"]:
            g = (p.pace == k).values
            ax.scatter(p.gr_speed[g], yh[g], s=8, color=PACE[k][1], marker=PACE[k][2], alpha=0.55, lw=0, label=PACE[k][0])
        ax.plot([0.3, 2.0], [0.3, 2.0], color=INK, lw=0.9)
        mae = np.mean(np.abs(yh - p.gr_speed)); ax.set_title(ttl)
        ax.annotate(f"MAE {mae:.3f} m/s", xy=(0.04, 0.92), xycoords="axes fraction", fontsize=7.5, color=INK, bbox=label_box())
        ax.set_xlabel("GAITRite gait speed (m/s)")
    axs[0].set_ylabel("Predicted gait speed (m/s)"); axs[1].legend(loc="lower right", markerscale=1.5)
    save(fig, OUT, "fig4_speed_prediction")


def fig5_fps():
    d = pd.read_csv(R / "rq3_fps" / "pairs.csv").dropna(subset=["ae30", "ae60"])
    pp = d.groupby("participant")[["ae60", "ae30"]].mean() * 1000
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for _, r in pp.iterrows():
        ax.plot([0, 1], [r.ae60, r.ae30], color=MUTED, lw=0.8, alpha=0.8)
    ax.plot([0] * len(pp), pp.ae60, "o", color=BLUE, ms=4.5, mec="white", mew=0.6)
    ax.plot([1] * len(pp), pp.ae30, "s", color=ORANGE, ms=4.5, mec="white", mew=0.6)
    s = pd.read_csv(R / "rq3_fps" / "summary.csv").iloc[0]
    ax.set_xticks([0, 1]); ax.set_xticklabels(["60 fps (native)", "30 fps (every 2nd frame)"]); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("Participant stride-time MAE (ms)"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Paired Δ (30 − 60) = {s.diff_30_minus_60 * 1000:+.1f} ms [{s.diff_lo * 1000:.1f}, {s.diff_hi * 1000:.1f}]")
    save(fig, OUT, "fig5_fps_paired")


if __name__ == "__main__":
    fig2_bland_altman(); fig3_pace_direction(); fig4_speed(); fig5_fps()
    print("paper 3 figures ->", OUT)
