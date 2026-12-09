"""Paper 3, plan v0.1: RQ3 (60 fps native vs 30 fps by keeping every 2nd frame) and sensitivity S2 (bystanders).

RQ3: on the 60 fps walking clips, the same pass is analysed twice (full 60 fps MediaPipe run vs stride-2 run),
     and the paired difference in |stride-time error| (30 - 60) is summarised with a participant bootstrap.
S2:  primary RQ1 re-run excluding passes where a second pose is detected in > 10 % of frames (num_poses=2 run).
Outputs: results/paper3/rq3_fps/{pairs.csv, summary.csv}; results/paper3/stats_acf_clip_noBystander/rq1_agreement.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper3"))
import analyze_gait as G  # noqa: E402

MP = ROOT / "results" / "paper3" / "mediapipe"


def rq3():
    base = pd.read_csv(ROOT / "results/paper3/stats_acf_clip/passes.csv")
    rows = []
    for r in base[(base.status == "ok") & (base.fps > 50)].itertuples():
        f30 = MP / "stride2" / r.participant / r.pace / f"{r.trial}.npz"
        if not f30.exists():
            continue
        f = G.mp_features(f30, "acf")
        ok30 = f["det"] >= 0.8 and f["mp_stride_time"] == f["mp_stride_time"]
        rows.append(dict(participant=r.participant, pace=r.pace, direction=r.direction, trial=r.trial,
                         gr=r.gr_stride_time, mp60=r.mp_stride_time, mp30=f["mp_stride_time"] if ok30 else np.nan,
                         det60=r.det, det30=f["det"], ok30=ok30))
    d = pd.DataFrame(rows)
    d["ae60"] = (d.mp60 - d.gr).abs(); d["ae30"] = (d.mp30 - d.gr).abs(); d["diff"] = d.ae30 - d.ae60
    out = ROOT / "results/paper3/rq3_fps"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "pairs.csv", index=False)
    v = d.dropna(subset=["diff"])
    pv = v.groupby("participant")["diff"].mean().values
    lo, hi = G.boot_vals(pv)
    summ = dict(n_passes_60fps=len(d), n_valid_both=len(v), n_failed_30fps=int((~d.ok30).sum()), n_participants=v.participant.nunique(),
                mae60=v.groupby("participant").ae60.mean().mean(), mae30=v.groupby("participant").ae30.mean().mean(),
                diff_30_minus_60=pv.mean(), diff_lo=lo, diff_hi=hi,
                median_ae60=v.ae60.median(), median_ae30=v.ae30.median(),
                gross60=int((v.ae60 > 0.2).sum()), gross30=int((v.ae30 > 0.2).sum()),
                det60_mean=d.det60.mean(), det30_mean=d.det30.mean())
    pd.DataFrame([summ]).to_csv(out / "summary.csv", index=False)
    return summ


def s2():
    p = pd.read_csv(ROOT / "results/paper3/stats_acf_clip/passes.csv")
    frac = []
    for r in p.itertuples():
        f2 = MP / "np2" / r.participant / r.pace / f"{r.trial}.npz"
        frac.append(float((np.load(f2)["n_poses"] > 1).mean()) if f2.exists() else np.nan)
    p["second_person_frac"] = frac
    q = p[(p.status == "ok") & ~(p.second_person_frac > 0.10)]
    out = ROOT / "results/paper3/stats_acf_clip_noBystander"; out.mkdir(parents=True, exist_ok=True)
    p.to_csv(out / "passes_with_bystander_flag.csv", index=False)
    r1, by = G.rq1(q); r1.to_csv(out / "rq1_agreement.csv", index=False); by.to_csv(out / "rq1_by_pace_direction.csv", index=False)
    return dict(n_flagged=int((p.second_person_frac > 0.10).sum()), n_ok_after=len(q),
                flagged_by_pace=p[p.second_person_frac > 0.10].groupby("pace").size().to_dict())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    print("RQ3:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rq3().items()})
    print("S2:", s2())
