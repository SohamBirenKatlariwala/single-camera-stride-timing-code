"""Paper 5: quiet-standing AP sway from single-camera video vs pressure-insole COP (Insole-GAITRite STAND/SITDOWN).
Implements docs/analysis_plan_paper3_sway.md v0.2-v0.3. Pipelines: B0 intercept-only, B1 full mid-hip px, B2 full mid-hip
world, P heavy+crop segmental COM rel. ankle + noise correction, ablations A1 (heavy full frame), A2 (no correction),
A3 (full model). Outputs: results/paper3_sway/{trials.csv, participants.csv, metrics.csv, comparisons.csv, snr.csv, retest.csv}
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, filtfilt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper2"))
from analyze_d1 import icc_a1  # noqa: E402  (n targets x k raters)

D = ROOT / "data" / "insole-gaitrite"
MPD = ROOT / "results" / "paper3_sway" / "mediapipe"
import os
VFC = float(os.environ.get("P5_FC", "5"))  # video cut-off; insole always 5 Hz (plan v0.4)
OUT = ROOT / "results" / "paper3_sway" / (f"round1_fc{os.environ['P5_FC']}" if "P5_FC" in os.environ else ""); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261117)
NBOOT = 10_000
LH, RH, LS, RS, LA, RA = 23, 24, 11, 12, 27, 28
PIPES = {"B1": "full", "B2": "full", "P": "heavy_crop", "A1": "heavy", "A2": "heavy_crop", "A3": "full"}
if os.environ.get("P5_RTM"):   # second-estimator check (docs/second_estimator_plan.md): RTMPose-m, same B1 signal
    PIPES = {"B1": "full", "R1": "../rtmpose"}
    OUT = ROOT / "results" / "paper3_sway" / "rtmpose_check"; OUT.mkdir(parents=True, exist_ok=True)


def process(x, fs, trim=3.0, fc=5.0, max_gap=0.1, min_valid=0.8):
    x = np.asarray(x, float)
    a, b = int(trim * fs), len(x) - int(trim * fs)
    x = x[a:b]
    if len(x) < fs * 5 or np.mean(np.isfinite(x)) < min_valid:
        return None
    x = pd.Series(x).interpolate(limit=int(round(max_gap * fs)), limit_area="inside").ffill().bfill().values
    if np.isnan(x).any():
        return None
    x = detrend(x)
    bb, aa = butter(2, fc / (fs / 2))
    return filtfilt(bb, aa, x)


def summ(x, fs):
    return dict(rms=np.sqrt(np.mean(x ** 2)), rng=np.percentile(x, 95) - np.percentile(x, 5),
                vel=np.mean(np.abs(np.diff(x))) * fs)


def insole(folder):
    L, R = pd.read_csv(folder / "L.csv"), pd.read_csv(folder / "R.csv")
    pl, pr = L.sumP.values.astype(float), R.sumP.values.astype(float)
    cop = (pl * L.copY.values + pr * R.copY.values) / np.maximum(pl + pr, 1e-9)
    x = process(cop, 64.0)
    return (summ(x, 64.0), x) if x is not None else (None, None)


def video(npz, pipe):
    z = np.load(npz); fs = float(z["fps_meta"])
    if pipe in ("B2",):
        W = z["world"]; s = (W[:, LH, 0] + W[:, RH, 0]) / 2
        return process(s, fs, fc=VFC), None, fs
    img = z["img"][..., 0]
    if pipe in ("B1", "R1"):
        return process((img[:, LH] + img[:, RH]) / 2, fs, fc=VFC), None, fs
    com = ((img[:, LH] + img[:, RH]) / 2 + (img[:, LS] + img[:, RS]) / 2) / 2
    ank = (img[:, LA] + img[:, RA]) / 2
    sig, an = process(com - ank, fs, fc=VFC), process(ank, fs, fc=VFC)
    return sig, (np.std(an) if an is not None else np.nan), fs


def xcorr_peak(v, fsv, c, fsc=64.0, maxlag=1.0):
    t = np.arange(len(c)) / fsc
    vv = np.interp(t, np.arange(len(v)) / fsv, v) if len(v) > 2 else None
    if vv is None:
        return np.nan
    vv, cc = (vv - vv.mean()) / vv.std(), (c - c.mean()) / c.std()
    L = int(maxlag * fsc); best = 0.0
    for lag in range(-L, L + 1):
        a, b = (vv[lag:], cc[:len(cc) - lag]) if lag >= 0 else (vv[:lag], cc[-lag:])
        n = min(len(a), len(b))
        if n > 10:
            best = max(best, abs(np.mean(a[:n] * b[:n])))
    return best


def build():
    rows = []
    for cond, pat in (("STAND", "Stand_*_anonymized.mp4"), ("SITDOWN", "Sitdown_*_anonymized.mp4")):
        for v in sorted(D.glob(f"P*/{cond}/*/{pat}")):
            cid = f"{v.parts[-4]}_{v.parts[-3]}_{v.parts[-2]}"
            r = dict(clip=cid, participant=v.parts[-4], cond=cond, trial=int(v.parts[-2]))
            s, cop = insole(v.parent)
            if s:
                r.update({f"ins_{k}": val for k, val in s.items()})
            for p, folder in PIPES.items():
                f = MPD / folder / f"{cid}.npz"
                if not f.exists():
                    continue
                z = np.load(f); r[f"{p}_det"] = float(np.mean(~np.isnan(z["img"][:, 0, 0])))
                sig, noise, fs = video(f, p)
                if sig is None:
                    continue
                m = summ(sig, fs)
                if p in ("P", "A1", "A3"):
                    m["rms"] = np.sqrt(max(m["rms"] ** 2 - noise ** 2, 0.0)) if np.isfinite(noise) else np.nan
                r.update({f"{p}_{k}": val for k, val in m.items()})
                if p in ("P", "A1", "A2", "A3"):
                    r[f"{p}_noise"] = noise
                if s and cop is not None:
                    r[f"{p}_xcorr"] = xcorr_peak(sig, fs, cop)
            rows.append(r)
    return pd.DataFrame(rows)


def part_level(t, col):
    s = t[(t.cond == "STAND") & (t[col] > 0)].assign(lg=lambda d: np.log(d[col]))
    return s.groupby("participant").lg.mean()


def rq1(t, pipe):
    v, y = part_level(t, f"{pipe}_rms"), part_level(t, "ins_rms")
    d = pd.concat([v.rename("v"), y.rename("y")], axis=1).dropna()
    if len(d) < 5:
        return None, d
    rho = spearmanr(d.v, d.y).statistic
    zv, zy = (d.v - d.v.mean()) / d.v.std(), (d.y - d.y.mean()) / d.y.std()
    icc = icc_a1(np.c_[zv.values, zy.values])
    diff = zv - zy
    pred, base = np.empty(len(d)), np.empty(len(d))
    for i in range(len(d)):
        tr = np.arange(len(d)) != i
        b1, b0 = np.polyfit(d.v.values[tr], d.y.values[tr], 1)
        pred[i], base[i] = b1 * d.v.values[i] + b0, d.y.values[tr].mean()
    mae = np.mean(np.abs(np.exp(pred) - np.exp(d.y.values)))
    mae0 = np.mean(np.abs(np.exp(base) - np.exp(d.y.values)))
    return dict(pipeline=pipe, n=len(d), rho=rho, icc=icc, ba_bias=diff.mean(), ba_loa=1.96 * diff.std(),
                cal_mae=mae, cal_mae_B0=mae0), d


def boot_rq1(d_by_pipe, pipes):
    parts = sorted(set.intersection(*[set(d_by_pipe[p].index) for p in pipes]))
    out = {p: {"rho": [], "cal": []} for p in pipes}
    for _ in range(NBOOT):
        ps = RNG.choice(parts, len(parts))
        for p in pipes:
            d = d_by_pipe[p].loc[ps]
            out[p]["rho"].append(spearmanr(d.v, d.y).statistic)
            # calibration MAE within the resample (LOPO over resampled rows)
            x, y = d.v.values, d.y.values; err = []
            for i in range(len(d)):
                tr = np.arange(len(d)) != i
                if np.ptp(x[tr]) == 0:
                    continue
                b1, b0 = np.polyfit(x[tr], y[tr], 1); err.append(abs(np.exp(b1 * x[i] + b0) - np.exp(y[i])))
            out[p]["cal"].append(np.mean(err))
    return {p: {k: np.array(v) for k, v in m.items()} for p, m in out.items()}, parts


if __name__ == "__main__":
    t = build(); t.to_csv(OUT / "trials.csv", index=False)
    avail = [p for p in PIPES if f"{p}_rms" in t]
    print(f"clips {len(t)}; pipelines available {avail}")
    res, dd = [], {}
    for p in avail:
        r, d = rq1(t, p)
        if r:
            res.append(r); dd[p] = d
    M = pd.DataFrame(res)
    pipes = list(dd)
    B, parts = boot_rq1(dd, pipes)
    for p in pipes:
        sel = M.pipeline == p
        M.loc[sel, ["rho_lo", "rho_hi"]] = np.nanpercentile(B[p]["rho"], [2.5, 97.5])
        M.loc[sel, ["cal_lo", "cal_hi"]] = np.nanpercentile(B[p]["cal"], [2.5, 97.5])
    M.to_csv(OUT / "metrics.csv", index=False)
    comp = []
    pairs = [("P", "B1", "primary")] + [(a, b, "secondary") for a, b in [("P", "B2"), ("P", "A1"), ("P", "A2"), ("P", "A3")]]
    for a, b, fam in pairs:
        if a not in B or b not in B:
            continue
        for met, key in (("rho", "rho"), ("cal_mae", "cal")):
            diff = B[a][key] - B[b][key]
            obs = M.loc[M.pipeline == a, met].iloc[0] - M.loc[M.pipeline == b, met].iloc[0]
            p = min(1.0, 2 * min(np.nanmean(diff <= 0), np.nanmean(diff >= 0)))
            comp.append(dict(comparison=f"{a}-{b}", metric=met, family=fam, diff=obs,
                             lo=np.nanpercentile(diff, 2.5), hi=np.nanpercentile(diff, 97.5), p_boot=p))
    C = pd.DataFrame(comp)
    if len(C):
        sec = C.family == "secondary"; order = C[sec].p_boot.sort_values().index; m = sec.sum()
        C.loc[order, "p_holm"] = np.minimum(1, np.maximum.accumulate([C.loc[i, "p_boot"] * (m - j) for j, i in enumerate(order)]))
    C.to_csv(OUT / "comparisons.csv", index=False)
    # RQ2 SNR (STAND / SITDOWN RMS, per participant) and ankle noise
    snr = []
    for p in ["ins"] + [q for q in avail if q not in ("B2",)]:
        col = f"{p}_rms"
        if col not in t:
            continue
        g = t.groupby(["participant", "cond"])[col].mean().unstack()
        if not {"STAND", "SITDOWN"} <= set(g.columns):
            continue
        r = (g.STAND / g.SITDOWN).dropna()
        bs = [np.median(r.values[RNG.integers(0, len(r), len(r))]) for _ in range(NBOOT)]
        snr.append(dict(signal=p, n=len(r), snr_median=np.median(r), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        frac_snr_gt2=np.mean(r > 2)))
    pd.DataFrame(snr).to_csv(OUT / "snr.csv", index=False)
    # RQ3 test-retest (3 STAND trials)
    rt = []
    for p in ["ins"] + avail:
        col = f"{p}_rms"
        if col not in t:
            continue
        w = t[t.cond == "STAND"].pivot_table(index="participant", columns="trial", values=col)
        w = np.log(w[[c for c in (1, 2, 3) if c in w]].dropna())
        if len(w) > 4:
            rt.append(dict(signal=p, n=len(w), icc=icc_a1(w.values)))
    pd.DataFrame(rt).to_csv(OUT / "retest.csv", index=False)
    xc = t[t.cond == "STAND"][[c for c in t if c.endswith("_xcorr")]].median().rename("median_xcorr")
    xc.to_csv(OUT / "xcorr.csv")
    print(M.round(3).to_string()); print(C.round(3).to_string()); print(pd.DataFrame(snr).round(2).to_string())
    print(pd.DataFrame(rt).round(3).to_string()); print(xc.round(3).to_string())
