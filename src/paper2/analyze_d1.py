"""Paper 2, D1 analyses (plan v0.3): RQ1 cross-view reliability, RQ3 LOPO detection + quality flag, RQ4 orientation.

Input: results/paper2/reps_d1.csv (from build_reps.py). Outputs CSVs in results/paper2/.
Participant-level cluster bootstrap throughout (persons resampled with replacement).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paper2"
RNG = np.random.default_rng(20261110)
NBOOT = 10_000
ANGLES = {"ex6": ["knee_flex", "hip_flex", "trunk_tilt"],
          "ex1": ["sh_abd", "elbow_flex"],
          "ex7": ["sh_ext", "elbow_flex", "sh_hse"]}
PAIRS = [(1, 2), (1, 3), (2, 3)]


# ---------------------------------------------------------------- helpers
def icc_a1(Y):
    """ICC(2,1)/ICC(A,1): two-way random, absolute agreement, single measure. Y: (n targets, k raters)."""
    Y = Y[~np.isnan(Y).any(1)]
    n, k = Y.shape
    g = Y.mean()
    ssr = k * ((Y.mean(1) - g) ** 2).sum()
    ssc = n * ((Y.mean(0) - g) ** 2).sum()
    sse = ((Y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def boot_persons(persons, stat_fn, nboot=NBOOT):
    """Cluster bootstrap over persons. stat_fn(list_of_persons) -> float."""
    persons = np.array(sorted(persons))
    vals = np.empty(nboot)
    for b in range(nboot):
        vals[b] = stat_fn(RNG.choice(persons, size=len(persons), replace=True))
    return np.nanpercentile(vals, [2.5, 97.5])


def wide(d, col):
    """rep x cam matrix for a scalar column."""
    return d.pivot_table(index=["person", "video_id", "rep", "orientation"], columns="cam", values=col)


def stack(w, persons):
    return np.vstack([w.xs(p, level="person").values for p in persons])


# ---------------------------------------------------------------- RQ1
def rq1(df):
    rows, view_rows = [], []
    for ex, angs in ANGLES.items():
        d = df[df.ex == ex]
        for ang in angs:
            col = f"{ang}_peak"
            w = wide(d, col)
            persons = w.index.get_level_values("person").unique()
            Y = w.values
            r = dict(ex=ex, angle=ang, primary=ang == angs[0], n_reps=len(Y), n_persons=len(persons),
                     icc=icc_a1(Y))
            r["icc_lo"], r["icc_hi"] = boot_persons(persons, lambda ps: icc_a1(stack(w, ps)))
            # pooled within-rep SD across cameras (agreement SEM) and MDC95
            sem = lambda Y_: np.sqrt(np.nanmean(np.nanvar(Y_, axis=1, ddof=1)))
            r["sem"] = sem(Y)
            r["sem_lo"], r["sem_hi"] = boot_persons(persons, lambda ps: sem(stack(w, ps)))
            r["mdc95"] = 1.96 * np.sqrt(2) * r["sem"]
            for i, j in PAIRS:
                dd = w[i] - w[j]
                r[f"bias_{i}{j}"] = dd.mean()
                r[f"loa_{i}{j}"] = 1.96 * dd.std(ddof=1)
                r[f"mad_{i}{j}"] = dd.abs().mean()
            rows.append(r)
            # view dependence: |camera c - mean of the other two| by camera viewing angle
            for c in [1, 2, 3]:
                others = [x for x in [1, 2, 3] if x != c]
                dev = (w[c] - w[others].mean(1)).abs()
                o = w.index.get_level_values("orientation")
                view = {1: -o, 2: 45 - o, 3: 90 - o}[c]
                for v, vals in pd.Series(dev.values, index=np.asarray(view)).groupby(level=0):
                    view_rows.append(dict(ex=ex, angle=ang, cam=c, view=v, abs_dev_mean=vals.mean(), n=len(vals)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "rq1_reliability.csv", index=False)
    pd.DataFrame(view_rows).to_csv(OUT / "rq1_view_dependence.csv", index=False)
    return t


# ---------------------------------------------------------------- RQ3
def features(ex):
    cols = [f"{a}_{s}" for a in ANGLES[ex] for s in ("peak", "min", "rom", "mean")]
    return cols + ["duration_s"]


def disagreement(df):
    """Per rep x cam: mean over the exercise's angles of |peak_c - mean(peak of the other cameras)|."""
    out = pd.Series(np.nan, index=df.index)
    for ex, angs in ANGLES.items():
        d = df[df.ex == ex]
        acc = np.zeros(len(d))
        for a in angs:
            w = d.pivot_table(index=["video_id", "rep", "orientation"], columns="cam", values=f"{a}_peak")
            for c in [1, 2, 3]:
                dev = (w[c] - w[[x for x in [1, 2, 3] if x != c]].mean(1)).abs()
                m = d.cam == c
                key = pd.MultiIndex.from_frame(d.loc[m, ["video_id", "rep", "orientation"]])
                acc[m.values] += dev.reindex(key).values
        out.loc[d.index] = acc / len(angs)
    return out


def bal_acc(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    if len(np.unique(y)) < 2:
        return np.nan
    return 0.5 * ((yhat[y == 1] == 1).mean() + (yhat[y == 0] == 0).mean())


COV = np.round(np.arange(1.0, 0.499, -0.05), 2)


def risk_coverage(y, yhat, score_remove_first):
    """Balanced error on retained reps when the highest-score reps are removed first."""
    order = np.argsort(-score_remove_first, kind="stable")
    n = len(y)
    errs = []
    for cov in COV:
        keep = np.sort(order[n - int(round(cov * n)):]) if cov < 1 else np.arange(n)
        errs.append(1 - bal_acc(y[keep], yhat[keep]))
    return np.array(errs)


def rq3(df):
    df = df.copy()
    df["disagree"] = disagreement(df)
    res, rc_rows, oof_all = [], [], []
    for ex in ANGLES:
        d = df[df.ex == ex].reset_index(drop=True)
        X, y, persons = d[features(ex)].values, d.incorrect.values, d.person.values
        prob = np.full(len(d), np.nan)
        thr_pred = np.full(len(d), -1)
        maj_pred = np.full(len(d), -1)
        for p in np.unique(persons):  # LOPO, fixed folds
            tr, te = persons != p, persons == p
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            prob[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
            maj_pred[te] = int(y[tr].mean() >= 0.5)
            # single-feature threshold rule: best training-AUC feature, Youden threshold on training
            best, best_auc, best_dir = 0, -1, 1
            for j in range(X.shape[1]):
                a = roc_auc_score(y[tr], X[tr, j])
                if max(a, 1 - a) > best_auc:
                    best, best_auc, best_dir = j, max(a, 1 - a), (1 if a >= 0.5 else -1)
            s_tr = best_dir * X[tr, best]
            cands = np.unique(s_tr)
            yj = [bal_acc(y[tr], (s_tr >= t).astype(int)) for t in cands]
            t_star = cands[int(np.nanargmax(yj))]
            thr_pred[te] = (best_dir * X[te, best] >= t_star).astype(int)
        yhat = (prob >= 0.5).astype(int)
        d["prob"], d["yhat"] = prob, yhat
        oof_all.append(d)
        pers = np.unique(persons)

        def auc_on(ps):
            m = np.isin(persons, ps)
            idx = np.concatenate([np.where(persons == p)[0] for p in ps])
            return roc_auc_score(y[idx], prob[idx]) if len(np.unique(y[idx])) > 1 else np.nan

        def ba_on(ps, pred):
            idx = np.concatenate([np.where(persons == p)[0] for p in ps])
            return bal_acc(y[idx], pred[idx])

        r = dict(ex=ex, n_rows=len(d), n_persons=len(pers),
                 auc=roc_auc_score(y, prob), ba=bal_acc(y, yhat),
                 ba_majority=bal_acc(y, maj_pred), ba_threshold_rule=bal_acc(y, thr_pred))
        r["auc_lo"], r["auc_hi"] = boot_persons(pers, auc_on, 2000)
        r["ba_lo"], r["ba_hi"] = boot_persons(pers, lambda ps: ba_on(ps, yhat), 2000)
        for c in [1, 2, 3]:
            m = d.cam.values == c
            r[f"auc_cam{c}"] = roc_auc_score(y[m], prob[m])
        for p in pers:
            m = persons == p
            r[f"auc_fold_{p}"] = roc_auc_score(y[m], prob[m])

        # quality flags (risk-coverage)
        dis, vis = d.disagree.values, d.vis_mean.values
        e_dis = risk_coverage(y, yhat, dis)
        e_vis = risk_coverage(y, yhat, -vis)  # lowest visibility removed first
        e_rand = np.mean([risk_coverage(y, yhat, RNG.random(len(y))) for _ in range(1000)], axis=0)
        for cov, a, b, c_ in zip(COV, e_dis, e_vis, e_rand):
            rc_rows.append(dict(ex=ex, coverage=cov, err_disagreement=a, err_visibility=b, err_random=c_))
        r["aurc_disagreement"], r["aurc_visibility"], r["aurc_random"] = e_dis.mean(), e_vis.mean(), e_rand.mean()

        def aurc_diff(ps):
            idx = np.concatenate([np.where(persons == p)[0] for p in ps])
            yy, hh = y[idx], yhat[idx]
            rnd = np.mean([risk_coverage(yy, hh, RNG.random(len(yy))).mean() for _ in range(20)])
            return risk_coverage(yy, hh, dis[idx]).mean() - rnd

        def aurc_diff_vis(ps):
            idx = np.concatenate([np.where(persons == p)[0] for p in ps])
            yy, hh = y[idx], yhat[idx]
            return risk_coverage(yy, hh, dis[idx]).mean() - risk_coverage(yy, hh, -vis[idx]).mean()

        r["aurc_dis_minus_rand_lo"], r["aurc_dis_minus_rand_hi"] = boot_persons(pers, aurc_diff, 1000)
        r["aurc_dis_minus_vis_lo"], r["aurc_dis_minus_vis_hi"] = boot_persons(pers, aurc_diff_vis, 2000)
        res.append(r)
    t = pd.DataFrame(res)
    t.to_csv(OUT / "rq3_detection.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(OUT / "rq3_risk_coverage.csv", index=False)
    pd.concat(oof_all).to_csv(OUT / "rq3_oof_predictions.csv", index=False)
    return t


# ---------------------------------------------------------------- RQ4
def rq4(df):
    rows = []
    for est in ["est_view_hip", "est_view_sh"]:
        e = ((df[est] - df.view + 180) % 360 - 180)
        d = df.assign(err=e, abs_err=e.abs())
        pers = d.person.unique()
        true_alert = (d.view - 45).abs() > 10
        est_alert = (d[est] - 45).abs() > 10
        r = dict(estimator=est, primary=est == "est_view_hip", n=len(d),
                 mae=d.abs_err.mean(), bias=d.err.mean(), within10=(d.abs_err <= 10).mean(),
                 alert_sens=(est_alert & true_alert).sum() / true_alert.sum(),
                 alert_spec=(~est_alert & ~true_alert).sum() / (~true_alert).sum())
        r["mae_lo"], r["mae_hi"] = boot_persons(pers, lambda ps: pd.concat([d[d.person == p] for p in ps]).abs_err.mean())
        rows.append(r)
        for lo in range(0, 91, 10):
            m = (d.view.abs() >= lo) & (d.view.abs() < lo + 10) if lo < 90 else d.view.abs() == 90
            rows.append(dict(estimator=est, abs_view_bin=f"{lo}", n=int(m.sum()), mae=d.abs_err[m].mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "rq4_orientation.csv", index=False)
    return t


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    df = pd.read_csv(OUT / "reps_d1.csv")
    pd.set_option("display.width", 220, "display.max_columns", 40)
    t1 = rq1(df)
    print("RQ1\n", t1[["ex", "angle", "primary", "n_reps", "icc", "icc_lo", "icc_hi", "sem", "sem_lo", "sem_hi", "mdc95",
                     "mad_12", "mad_13", "mad_23"]].round(3).to_string())
    t3 = rq3(df)
    print("RQ3\n", t3.round(3).T.to_string())
    t4 = rq4(df)
    print("RQ4\n", t4.round(3).to_string())
