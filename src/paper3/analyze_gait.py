"""Paper 3 analysis (plan docs/analysis_plan_paper3.md v0.1): MediaPipe gait timing/speed vs GAITRite.

Per pass: MediaPipe step period from the label-free signal s(t) = |y_Lankle - y_Rankle| / hip width
(autocorrelation; event-based secondary), vs GAITRite mean stride/step time, cadence, speed, step length.
Outputs (results/paper3/stats_<tag>/): passes.csv, rq1_agreement.csv, rq1_by_pace_direction.csv, rq2_speed.csv
Usage: python src/paper3/analyze_gait.py [--method acf|events] [--window clip|gaitrite] [--first10] [--drop-p20np8]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "paper1"))
from angles import fill_gaps, lowpass  # noqa: E402
import analyze_rehab24 as A  # noqa: E402  (ba_repeated, icc_a1)

D = ROOT / "data" / "insole-gaitrite"
import os
EST = os.environ.get("P3_EST", "mediapipe")   # "rtmpose" = second-estimator robustness check (docs/second_estimator_plan.md)
MPD = ROOT / "results" / "paper3" / ("mediapipe/full" if EST == "mediapipe" else "rtmpose")
RNG = np.random.default_rng(20261110)
LA, RA, LH, RH, NOSE = 27, 28, 23, 24, 0


def gaitrite(path):
    g = pd.read_csv(path, sep=";", engine="python")
    for c in ("Step_time", "Stride_time", "Stride_velocity", "Step_length"):
        g[c] = g[c].replace(0, np.nan)                          # GAITRite codes missing as 0
    st, sd = g.Step_time.dropna(), g.Stride_time.dropna()
    away = np.nanmean(np.diff(g.Loc_heel_X.values)) > 0
    return dict(gr_stride_time=sd.mean() if len(sd) >= 2 else np.nan, gr_step_time=st.mean() if len(st) >= 2 else np.nan,
                gr_cadence=60.0 / st.mean() if len(st) >= 2 else np.nan,
                gr_speed=g.Stride_velocity.mean() / 100.0, gr_step_length=g.Step_length.mean(),
                gr_first=g.FirstContact.min(), gr_last=g.LastContact.max(), direction="away" if away else "toward",
                n_steps=int(st.notna().sum()), n_strides=int(sd.notna().sum()))


def mp_features(npz, method, window=None):
    z = np.load(npz); img = z["img"]; fps = float(z["fps_meta"]); n = len(img)
    det = np.mean(~np.isnan(img[:, 0, 0]))
    gap = int(round(0.17 * fps))
    hw = np.linalg.norm(img[:, LH, :2] - img[:, RH, :2], axis=1)
    hw = pd.Series(hw).rolling(max(int(0.5 * fps), 1), center=True, min_periods=1).median().values
    s = lowpass(fill_gaps(np.abs(img[:, LA, 1] - img[:, RA, 1]) / hw, gap), fs=fps, fc=6.0)
    if window is not None:
        a, b = max(int(window[0] * fps), 0), min(int(window[1] * fps) + 1, n)
        s, img_w = s[a:b], img[a:b]
    else:
        img_w = img
    out = dict(fps=fps, det=det, n_frames=n)
    x = s[np.isfinite(s)]
    step = np.nan
    if len(x) > int(1.6 * fps):
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[len(x) - 1:]; ac = ac / ac[0]
        lo, hi = int(0.25 * fps), min(int(1.5 * fps), len(ac) - 1)
        pk, pr = find_peaks(ac[lo:hi + 1], height=0.2)
        if method == "acf" and len(pk):
            step = (lo + pk[0]) / fps
    pk2, props = find_peaks(np.nan_to_num(s), distance=max(int(0.25 * fps), 1), prominence=0.1)
    if method == "events" and len(pk2) >= 3:
        step = np.mean(np.diff(pk2)) / fps
    out.update(mp_step_time=step, mp_stride_time=2 * step, mp_cadence=60.0 / step if step == step else np.nan,
               amp=np.median(props["peak_heights"]) if len(pk2) and "peak_heights" in props else
               (np.median(s[pk2]) if len(pk2) else np.nan))
    body = np.linalg.norm(img_w[:, NOSE, :2] - (img_w[:, LA, :2] + img_w[:, RA, :2]) / 2, axis=1)
    t = np.arange(len(body)) / fps; m = np.isfinite(body) & (body > 0)
    out["logh_slope"] = np.polyfit(t[m], np.log(body[m]), 1)[0] if m.sum() > 10 else np.nan
    midx = (img_w[:, LH, 0] + img_w[:, RH, 0]) / 2
    out["sway"] = np.nanstd(midx) / np.nanmedian(hw)
    return out


def build(method, window_mode):
    rows = []
    for gp in sorted(D.glob("P*/[FNS]P/*/gaitrite_test.csv")):
        pid, cond, trial = gp.parts[-4], gp.parts[-3], gp.parts[-2]
        npz = MPD / pid / cond / f"{trial}.npz"
        r = dict(participant=pid, pace=cond, trial=int(trial), **gaitrite(gp))
        if not npz.exists():
            r["status"] = "no_mediapipe"; rows.append(r); continue
        win = None
        if window_mode == "gaitrite":
            sj = json.load(open(gp.parent / "sync_auto.json"))
            off = np.mean([sj[k]["offset_seconds"] for k in ("L", "R")])
            win = (r["gr_first"] + off, r["gr_last"] + off)
        f = mp_features(npz, method, win)
        r.update(f)
        r["status"] = "ok" if (f["det"] >= 0.8 and f["mp_step_time"] == f["mp_step_time"]) else (
            "excluded_detection" if f["det"] < 0.8 else "failed_estimate")
        rows.append(r)
    return pd.DataFrame(rows)


def part_vals(d, col):
    """Per-participant value: mean over that participant's pace x direction cell means."""
    return d.groupby(["participant", "pace", "direction"])[col].mean().groupby("participant").mean().values


def agg_err(d, col):
    """Average within participant x pace x direction first, then across participants."""
    return part_vals(d, col).mean()


def boot_vals(m, nboot=10_000):
    """Participant cluster bootstrap of the mean of per-participant values (identical estimator; values computed once)."""
    m = np.asarray(m, float); m = m[np.isfinite(m)]
    idx = RNG.integers(0, len(m), size=(nboot, len(m)))
    return np.nanpercentile(m[idx].mean(axis=1), [2.5, 97.5])


def rq1(p):
    rows = []
    for mp, gr in (("mp_stride_time", "gr_stride_time"), ("mp_step_time", "gr_step_time"), ("mp_cadence", "gr_cadence")):
        d = p.dropna(subset=[mp, gr]).copy(); d["e"] = d[mp] - d[gr]; d["ae"] = d.e.abs()
        # baseline: LOPO training-participant mean per pace
        base = np.empty(len(d))
        for q in d.participant.unique():
            m = (d.participant == q).values
            means = d.loc[~m].groupby("pace")[gr].mean()
            base[m] = d.loc[m, "pace"].map(means).values
        d["ae_base"] = np.abs(base - d[gr].values)
        bias, loa = A.ba_repeated(d.e.values, d.participant.values)
        r = dict(outcome=gr.replace("gr_", ""), primary=gr == "gr_stride_time", n_passes=len(d), n_participants=d.participant.nunique(),
                 bias=agg_err(d, "e"), mae=agg_err(d, "ae"), rmse=np.sqrt(agg_err(d.assign(se=d.e ** 2), "se")),
                 loa_bias=bias, loa_half=loa, icc=A.icc_a1(d[mp].values, d[gr].values), mae_baseline_pace_mean=agg_err(d, "ae_base"))
        r["mae_lo"], r["mae_hi"] = boot_vals(part_vals(d, "ae"))
        r["bias_lo"], r["bias_hi"] = boot_vals(part_vals(d, "e"))
        rows.append(r)
    by = []
    d = p.dropna(subset=["mp_stride_time", "gr_stride_time"]).copy(); d["ae"] = (d.mp_stride_time - d.gr_stride_time).abs()
    for (pace, dirn), g in d.groupby(["pace", "direction"]):
        lo, hi = boot_vals(g.groupby("participant").ae.mean().values, 2000)
        by.append(dict(pace=pace, direction=dirn, n=len(g), n_participants=g.participant.nunique(),
                       mae=g.groupby("participant").ae.mean().mean(), mae_lo=lo, mae_hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(by)


def rq2(p, target="gr_speed"):
    feats = ["mp_cadence", "amp", "logh_slope_signed", "sway", "dir_away"]
    d = p.dropna(subset=[target]).copy()
    d["dir_away"] = (d.direction == "away").astype(float)
    d["logh_slope_signed"] = np.where(d.direction == "away", -d.logh_slope, d.logh_slope)
    d = d.dropna(subset=feats).reset_index(drop=True)
    y = d[target].values
    pred = {k: np.full(len(d), np.nan) for k in ("ridge", "mean", "pace_mean", "cadence_only")}
    for q in d.participant.unique():
        tr, te = (d.participant != q).values, (d.participant == q).values
        sc = StandardScaler().fit(d.loc[tr, feats])
        pred["ridge"][te] = Ridge(alpha=1.0).fit(sc.transform(d.loc[tr, feats]), y[tr]).predict(sc.transform(d.loc[te, feats]))
        pred["mean"][te] = y[tr].mean()
        pm = d.loc[tr].groupby("pace")[target].mean(); pred["pace_mean"][te] = d.loc[te, "pace"].map(pm).values
        pred["cadence_only"][te] = LinearRegression().fit(d.loc[tr, ["mp_cadence"]], y[tr]).predict(d.loc[te, ["mp_cadence"]])
    rows = []
    for k, yh in pred.items():
        e = yh - y; dd = d.assign(ae=np.abs(e), se=e ** 2)
        mae = dd.groupby("participant").ae.mean().mean()
        lo, hi = boot_vals(dd.groupby("participant").ae.mean().values, 2000)
        rows.append(dict(target=target, model=k, n=len(d), n_participants=d.participant.nunique(), mae=mae, mae_lo=lo, mae_hi=hi,
                         rmse=np.sqrt(dd.groupby("participant").se.mean().mean()),
                         r2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="acf", choices=["acf", "events"])
    ap.add_argument("--window", default="clip", choices=["clip", "gaitrite"])
    ap.add_argument("--first10", action="store_true"); ap.add_argument("--drop-p20np8", action="store_true")
    a = ap.parse_args()
    tag = f"{a.method}_{a.window}" + ("_first10" if a.first10 else "") + ("_noP20NP8" if a.drop_p20np8 else "")
    if EST != "mediapipe":
        tag += f"_{EST}"
    out = ROOT / "results" / "paper3" / f"stats_{tag}"; out.mkdir(parents=True, exist_ok=True)
    p = build(a.method, a.window)
    p.to_csv(out / "passes.csv", index=False)
    q = p[p.status == "ok"]
    if a.first10:
        q = q[q.trial <= 10]
    if a.drop_p20np8:
        q = q[~((q.participant == "P20") & (q.pace == "NP") & (q.trial == 8))]
    r1, by = rq1(q); r1.to_csv(out / "rq1_agreement.csv", index=False); by.to_csv(out / "rq1_by_pace_direction.csv", index=False)
    pd.concat([rq2(q, "gr_speed"), rq2(q, "gr_step_length")]).to_csv(out / "rq2_speed.csv", index=False)
    print(f"{tag}: status {p.status.value_counts().to_dict()}; analysed {len(q)} passes, {q.participant.nunique()} participants")
