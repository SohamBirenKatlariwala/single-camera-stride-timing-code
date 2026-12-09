"""Paper 3, supporting analysis pre-specified in docs/analysis_plan_paper3.md:
linear mixed model |stride-time error| (ms) ~ pace + direction + fps + (1 | participant).
Reference levels: normal pace (NP), walking away, 60 fps. Also refitted without gross errors (> 0.2 s),
labelled exploratory. Output: results/paper3/mixed_model.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "paper3"

p = pd.read_csv(R / "stats_acf_clip" / "passes.csv")
p = p[(p.status == "ok") & p.mp_stride_time.notna() & p.gr_stride_time.notna()].copy()
p["abs_err_ms"] = (p.mp_stride_time - p.gr_stride_time).abs() * 1000
p["fps30"] = (p.fps < 45).astype(int)
p["pace"] = pd.Categorical(p.pace, categories=["NP", "SP", "FP"])
p["direction"] = pd.Categorical(p.direction, categories=["away", "toward"])
rows = []
for label, d in [("all passes (pre-specified)", p), ("gross errors excluded (exploratory)", p[p.abs_err_ms <= 200])]:
    m = smf.mixedlm("abs_err_ms ~ C(pace) + C(direction) + fps30", d, groups=d["participant"]).fit(reml=True)
    ci = m.conf_int()
    for k in m.fe_params.index:
        rows.append(dict(model=label, n_passes=len(d), n_participants=d.participant.nunique(), term=k,
                         coef=m.fe_params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1]))
    rows.append(dict(model=label, n_passes=len(d), n_participants=d.participant.nunique(), term="participant SD",
                     coef=float(np.sqrt(m.cov_re.iloc[0, 0])), lo=np.nan, hi=np.nan))
out = pd.DataFrame(rows)
out.to_csv(R / "mixed_model.csv", index=False)
print(p.groupby(["fps30"]).participant.nunique().to_dict(), "participants by fps30;", len(p), "passes")
print(out.round(2).to_string())
