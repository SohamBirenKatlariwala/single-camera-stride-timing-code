"""Paper 3, exploratory analyses added 2026-11-17 after internal review (plan v0.4).

3A  Period-doubling guard. The rule was fixed before any outcome was computed: after the primary
    autocorrelation (ACF) step period L is found, if the ACF has a local maximum in [0.4 L, 0.6 L]
    with a positive value, the step period is replaced by that half lag. Rationale: the ankle-
    separation signal peaks once per step, so a correct step lag has a trough, not a peak, at L/2.
    Everything else is identical to the primary pipeline (whole clip, same filters, same exclusions).
3B  Cross-direction transfer of the speed model: leave-one-participant-out ridge as in RQ2, but trained
    only on passes in one walking direction and tested on the other direction.
Outputs: results/paper3/stats_acf_clip_guard/ (passes, rq1 tables), results/paper3/speed_transfer.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import analyze_gait as G  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = G.ROOT
_orig = G.mp_features


def mp_features_guard(npz, method, window=None):
    out = _orig(npz, method, window)
    step = out["mp_step_time"]
    if not np.isfinite(step):
        out["guard_applied"] = False
        return out
    z = np.load(npz); img = z["img"]; fps = float(z["fps_meta"])
    gap = int(round(0.17 * fps))
    hw = np.linalg.norm(img[:, G.LH, :2] - img[:, G.RH, :2], axis=1)
    hw = pd.Series(hw).rolling(max(int(0.5 * fps), 1), center=True, min_periods=1).median().values
    s = G.lowpass(G.fill_gaps(np.abs(img[:, G.LA, 1] - img[:, G.RA, 1]) / hw, gap), fs=fps, fc=6.0)
    x = s[np.isfinite(s)]; x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]; ac = ac / ac[0]
    L = int(round(step * fps))
    a, b = int(np.floor(0.4 * L)), int(np.ceil(0.6 * L))
    pk, _ = find_peaks(ac[: b + 2])
    cand = [k for k in pk if a <= k <= b and ac[k] > 0]
    applied = len(cand) > 0
    if applied:
        k = max(cand, key=lambda i: ac[i]); step = k / fps
        out.update(mp_step_time=step, mp_stride_time=2 * step, mp_cadence=60.0 / step)
    out["guard_applied"] = applied
    return out


G.mp_features = mp_features_guard
out = ROOT / "results" / "paper3" / "stats_acf_clip_guard"; out.mkdir(parents=True, exist_ok=True)
p = G.build("acf", "clip"); p.to_csv(out / "passes.csv", index=False)
q = p[p.status == "ok"]
r1, by = G.rq1(q); r1.to_csv(out / "rq1_agreement.csv", index=False); by.to_csv(out / "rq1_by_pace_direction.csv", index=False)
base = pd.read_csv(ROOT / "results" / "paper3" / "stats_acf_clip" / "passes.csv"); base = base[base.status == "ok"]
k = ["participant", "pace", "trial"]
m = q.merge(base[k + ["mp_stride_time"]], on=k, suffixes=("", "_primary"))
err_g = (m.mp_stride_time - m.gr_stride_time).abs(); err_p = (m.mp_stride_time_primary - m.gr_stride_time).abs()
print(f"passes {len(q)} (primary {len(base)}); guard applied to {int(q.guard_applied.sum())}")
print(f"gross errors >0.2 s: primary {int((err_p > 0.2).sum())} -> guard {int((err_g > 0.2).sum())}")
print(f"passes within 5%: primary {np.mean(err_p / m.gr_stride_time <= 0.05):.3f} -> guard {np.mean(err_g / m.gr_stride_time <= 0.05):.3f}")
print(f"changed passes that got worse: {int(((err_g > err_p + 0.01) & m.guard_applied).sum())}")
print(r1.round(3).to_string())

# 3B: cross-direction transfer of the speed model (primary features, primary passes)
feats = ["mp_cadence", "amp", "logh_slope_signed", "sway"]
d = base.dropna(subset=["gr_speed"]).copy()
d["logh_slope_signed"] = np.where(d.direction == "away", -d.logh_slope, d.logh_slope)
d = d.dropna(subset=feats).reset_index(drop=True)
rows = []
for train_dir, test_dir in [("away", "toward"), ("toward", "away"), ("both", "both")]:
    pred = np.full(len(d), np.nan)
    for part in d.participant.unique():
        tr = (d.participant != part) & ((d.direction == train_dir) if train_dir != "both" else True)
        te = (d.participant == part) & ((d.direction == test_dir) if test_dir != "both" else True)
        if te.sum() == 0:
            continue
        sc = StandardScaler().fit(d.loc[tr, feats])
        pred[te.values] = Ridge(alpha=1.0).fit(sc.transform(d.loc[tr, feats]), d.loc[tr, "gr_speed"]).predict(sc.transform(d.loc[te, feats]))
    dd = d[np.isfinite(pred)].assign(ae=np.abs(pred[np.isfinite(pred)] - d.loc[np.isfinite(pred), "gr_speed"]))
    mae_p = dd.groupby("participant").ae.mean()
    lo, hi = G.boot_vals(mae_p.values, 2000)
    yt = dd.gr_speed.values; yh = pred[np.isfinite(pred)]
    rows.append(dict(train=train_dir, test=test_dir, n=len(dd), mae=mae_p.mean(), lo=lo, hi=hi,
                     r2=1 - np.sum((yh - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)))
T = pd.DataFrame(rows); T.to_csv(ROOT / "results" / "paper3" / "speed_transfer.csv", index=False)
print(T.round(3).to_string())
