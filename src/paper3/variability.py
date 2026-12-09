"""Paper 3, exploratory (plan v0.5b): stride-to-stride variability, video vs GAITRite.
Fixed parameters (not tuned): min peak distance 0.6 x pass ACF step period, prominence 0.1, GAITRite footfall window.
Outputs results/paper3/variability/{passes.csv, cells.csv, summary.csv}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "paper1")); sys.path.insert(0, str(ROOT / "src" / "paper3"))
from angles import fill_gaps, lowpass  # noqa: E402
import analyze_rehab24 as A  # noqa: E402
from analyze_gait import D, MPD, LA, RA, LH, RH, gaitrite, mp_features  # noqa: E402

OUT = ROOT / "results" / "paper3" / "variability"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261126)


def video_strides(npz, win):
    z = np.load(npz); img = z["img"]; fps = float(z["fps_meta"]); n = len(img)
    if np.mean(~np.isnan(img[:, 0, 0])) < 0.8:
        return None
    acf = mp_features(npz, "acf", win)["mp_step_time"]
    if not acf == acf:
        return None
    hw = np.linalg.norm(img[:, LH, :2] - img[:, RH, :2], axis=1)
    hw = pd.Series(hw).rolling(max(int(0.5 * fps), 1), center=True, min_periods=1).median().values
    s = lowpass(fill_gaps(np.abs(img[:, LA, 1] - img[:, RA, 1]) / hw, int(round(0.17 * fps))), fs=fps, fc=6.0)
    a, b = max(int(win[0] * fps), 0), min(int(win[1] * fps) + 1, n)
    pk, _ = find_peaks(np.nan_to_num(s[a:b]), distance=max(int(0.6 * acf * fps), 1), prominence=0.1)
    return (pk[2:] - pk[:-2]) / fps


rows = []
for gp in sorted(D.glob("P*/[FNS]P/*/gaitrite_test.csv")):
    pid, cond, trial = gp.parts[-4], gp.parts[-3], gp.parts[-2]
    npz = MPD / pid / cond / f"{trial}.npz"
    if not npz.exists():
        continue
    g = gaitrite(gp)
    raw = pd.read_csv(gp, sep=";", engine="python")
    grs = raw.Stride_time.replace(0, np.nan).dropna().values
    sj = json.load(open(gp.parent / "sync_auto.json")); off = np.mean([sj[k]["offset_seconds"] for k in ("L", "R")])
    vs = video_strides(npz, (g["gr_first"] + off, g["gr_last"] + off))
    if vs is None or len(vs) < 2 or len(grs) < 2:
        continue
    rows.append(dict(participant=pid, pace=cond, trial=int(trial), direction=g["direction"], n_v=len(vs), n_g=len(grs),
                     sd_v=np.std(vs, ddof=1) * 1000, sd_g=np.std(grs, ddof=1) * 1000,
                     cv_v=np.std(vs, ddof=1) / vs.mean() * 100, cv_g=np.std(grs, ddof=1) / grs.mean() * 100))
P = pd.DataFrame(rows); P.to_csv(OUT / "passes.csv", index=False)
C = P.groupby(["participant", "pace", "direction"])[["sd_v", "sd_g", "cv_v", "cv_g"]].mean().reset_index()
C.to_csv(OUT / "cells.csv", index=False)
Pp = C.groupby("participant")[["sd_v", "sd_g", "cv_v", "cv_g"]].mean()


def stats(df):
    rho = spearmanr(df.sd_v, df.sd_g).correlation
    icc = A.icc_a1(df.sd_v.values, df.sd_g.values)
    return rho, icc, (df.sd_v - df.sd_g).abs().mean(), (df.sd_v - df.sd_g).mean()


est = stats(Pp); parts = Pp.index.values; bs = []
for _ in range(5000):
    bs.append(stats(Pp.loc[rng.choice(parts, len(parts))]))
bs = np.array(bs, float)
cell_rho = spearmanr(C.sd_v, C.sd_g).correlation
S = pd.DataFrame([dict(n_passes=len(P), n_cells=len(C), n_participants=len(Pp), mean_sd_v=Pp.sd_v.mean(), mean_sd_g=Pp.sd_g.mean(),
                       rho=est[0], rho_lo=np.nanpercentile(bs[:, 0], 2.5), rho_hi=np.nanpercentile(bs[:, 0], 97.5),
                       icc=est[1], icc_lo=np.nanpercentile(bs[:, 1], 2.5), icc_hi=np.nanpercentile(bs[:, 1], 97.5),
                       mae_ms=est[2], mae_lo=np.nanpercentile(bs[:, 2], 2.5), mae_hi=np.nanpercentile(bs[:, 2], 97.5),
                       bias_ms=est[3], cell_level_rho=cell_rho,
                       cv_v=Pp.cv_v.mean(), cv_g=Pp.cv_g.mean())])
S.to_csv(OUT / "summary.csv", index=False); print(S.round(3).T.to_string())
print(P[["n_v", "n_g"]].describe().round(1).to_string())
