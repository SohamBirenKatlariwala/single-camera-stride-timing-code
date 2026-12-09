"""Paper 3, Fig. 1: method illustration on one walking pass, chosen objectively as the normal-pace 'away' pass whose
absolute stride-time error is the median of those passes. (a) frame with MediaPipe skeleton (head region blurred in
addition to the dataset's own pixelation); (b) ankle-separation signal s(t) with GAITRite heel contacts;
(c) autocorrelation of s(t) with the selected step lag. Output: figures/paper3/fig1_method_example.pdf/png"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "paper1")); sys.path.insert(0, str(ROOT / "src" / "paper3"))
from angles import fill_gaps, lowpass  # noqa: E402

D = ROOT / "data" / "insole-gaitrite"; MPD = ROOT / "results" / "paper3" / "mediapipe" / "full"
FIG = ROOT / "figures" / "paper3"
LA, RA, LH, RH = 27, 28, 23, 24
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29),
         (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]

p = pd.read_csv(ROOT / "results" / "paper3" / "stats_acf_clip" / "passes.csv")
p = p[(p.status == "ok") & (p.pace == "NP") & (p.direction == "away")].copy()
p["err"] = (p.mp_stride_time - p.gr_stride_time).abs()
r = p.iloc[(p.err - p.err.median()).abs().argsort().iloc[0]]
pid, cond, trial = r.participant, r.pace, int(r.trial)
print("example:", pid, cond, trial, "MP stride", round(r.mp_stride_time, 3), "GAITRite", round(r.gr_stride_time, 3))

z = np.load(MPD / pid / cond / f"{trial}.npz"); img = z["img"]; fps = float(z["fps_meta"]); n = len(img)
hw = pd.Series(np.linalg.norm(img[:, LH, :2] - img[:, RH, :2], axis=1)).rolling(max(int(0.5 * fps), 1), center=True, min_periods=1).median().values
s = lowpass(fill_gaps(np.abs(img[:, LA, 1] - img[:, RA, 1]) / hw, int(round(0.17 * fps))), fs=fps, fc=6.0)
t = np.arange(n) / fps
x = s[np.isfinite(s)]; x = x - x.mean(); ac = np.correlate(x, x, "full")[len(x) - 1:]; ac /= ac[0]
lag = r.mp_step_time

tdir = D / pid / cond / str(trial)
g = pd.read_csv(tdir / "gaitrite_test.csv", sep=";", engine="python")
sj = json.load(open(tdir / "sync_auto.json")); off = np.mean([sj[k]["offset_seconds"] for k in ("L", "R")])
contacts = np.sort(g.FirstContact.dropna().values + off)

# frame: the detected frame nearest the middle of the GAITRite contacts
video = sorted(tdir.glob("*.mp4"))[0]
ok = np.nonzero(~np.isnan(img[:, 0, 0]))[0]
fi = ok[np.argmin(np.abs(ok - int(np.median(contacts) * fps)))]
cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)); _, fr = cap.read(); cap.release()
P = img[fi, :, :2]
xs, ys = P[:, 0], P[:, 1]
hx0, hx1 = int(np.nanmin(xs[:11]) - 40), int(np.nanmax(xs[:11]) + 40); hy0, hy1 = int(np.nanmin(ys[:11]) - 60), int(np.nanmax(ys[:11]) + 40)
H, W = fr.shape[:2]; hx0, hy0 = max(hx0, 0), max(hy0, 0); hx1, hy1 = min(hx1, W), min(hy1, H)
fr[hy0:hy1, hx0:hx1] = cv2.GaussianBlur(fr[hy0:hy1, hx0:hx1], (0, 0), 8)
for a, b in EDGES:
    cv2.line(fr, tuple(np.int32(P[a])), tuple(np.int32(P[b])), (255, 255, 255), 3, cv2.LINE_AA)
for j in range(11, 33):
    cv2.circle(fr, tuple(np.int32(P[j])), 5, (60, 60, 60), -1, cv2.LINE_AA)
for j, col in ((LA, (43, 108, 176)[::-1]), (RA, (224, 123, 57)[::-1])):
    cv2.circle(fr, tuple(np.int32(P[j])), 11, col, -1, cv2.LINE_AA)
pad = 0.35 * (np.nanmax(ys[11:]) - np.nanmin(ys[11:]))
cx0, cx1 = int(max(np.nanmin(xs) - pad, 0)), int(min(np.nanmax(xs) + pad, W))
cy0, cy1 = int(max(np.nanmin(ys) - pad, 0)), int(min(np.nanmax(ys) + pad, H))
crop = cv2.cvtColor(fr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)

fig = plt.figure(figsize=(3.5, 1.3))   # frame shown in the pipeline figure, so only the signal panels here
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.3)
ax1 = fig.add_subplot(gs[0, 0])
m = (t >= contacts[0] - 0.8) & (t <= contacts[-1] + 0.8)
ax1.plot(t[m], s[m], color="#2b6cb0", lw=0.9)
for c in contacts:
    ax1.axvline(c, color="#e07b39", lw=0.6, ls="--")
ax1.set_title("(a) Ankle separation, walkway contacts", fontsize=6.5)
ax1.set_xlabel("Time (s)", fontsize=6); ax1.set_ylabel("$s(t)$", fontsize=6); ax1.tick_params(labelsize=5.5)
ax2 = fig.add_subplot(gs[0, 1]); L = np.arange(len(ac)) / fps; mm = L <= 2.0
ax2.plot(L[mm], ac[mm], color="#2b6cb0", lw=0.9); ax2.axvline(lag, color="black", lw=0.7)
ax2.text(lag + 0.06, 1.0, f"video {lag:.2f} s\nwalkway {r.gr_step_time:.2f} s", fontsize=5.2, va="top")
ax2.set_title("(b) Autocorrelation", fontsize=6.5)
ax2.set_xlabel("Lag (s)", fontsize=6); ax2.tick_params(labelsize=5.5)
fig.savefig(FIG / "fig1_method_example.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
fig.savefig(FIG / "fig1_method_example.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
print("figure written")
