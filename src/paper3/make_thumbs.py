"""Paper 3 pipeline-figure thumbnails (Insole-GAITRite; faces already pixelated by the dataset, plus a light blur):
- thumb_walk.jpg : the walking pass used in the method figure (P12, normal pace, pass 1), mid-pass frame, MediaPipe skeleton
- thumb_stand.jpg: the same participant's first quiet-standing clip (side view), middle frame, MediaPipe skeleton
Output: figures/paper3/thumb_{walk,stand}.jpg"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "insole-gaitrite"; FIG = ROOT / "figures" / "paper3"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 31),
         (24, 26), (26, 28), (28, 32)]


def render(video, npz, fi, out, crop_h=0.95):
    z = np.load(npz); P = z["img"][fi, :, :2]
    c = cv2.VideoCapture(str(video)); c.set(cv2.CAP_PROP_POS_FRAMES, fi); _, fr = c.read(); c.release()
    face = P[:11][np.isfinite(P[:11]).all(1)]
    if len(face):
        s = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]), 20)
        x0, x1 = int(face[:, 0].min() - 0.9 * s), int(face[:, 0].max() + 0.9 * s)
        y0, y1 = int(face[:, 1].min() - 1.3 * s), int(face[:, 1].max() + 0.8 * s)
        fr[max(y0, 0):y1, max(x0, 0):x1] = cv2.GaussianBlur(fr[max(y0, 0):y1, max(x0, 0):x1], (0, 0), 6)
    for a, b in EDGES:
        if np.isfinite(P[[a, b]]).all():
            cv2.line(fr, tuple(np.int32(P[a])), tuple(np.int32(P[b])), (255, 255, 255), 5, cv2.LINE_AA)
    for j in range(11, 33):
        if np.isfinite(P[j]).all():
            cv2.circle(fr, tuple(np.int32(P[j])), 7, (40, 90, 220), -1, cv2.LINE_AA)
    pts = P[11:33][np.isfinite(P[11:33]).all(1)]
    H, W = fr.shape[:2]; h = (pts[:, 1].max() - pts[:, 1].min()); cx = pts[:, 0].mean(); cy = pts[:, 1].mean()
    half = 0.8 * h
    x0, x1 = int(max(cx - half * 0.75, 0)), int(min(cx + half * 0.75, W)); y0, y1 = int(max(cy - half, 0)), int(min(cy + half, H))
    crop = fr[y0:y1, x0:x1]
    cv2.imwrite(str(FIG / out), cv2.resize(crop, (300, int(300 * crop.shape[0] / crop.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 88])


walk_npz = ROOT / "results" / "paper3" / "mediapipe" / "full" / "P12" / "NP" / "1.npz"
z = np.load(walk_npz); ok = np.nonzero(~np.isnan(z["img"][:, 0, 0]))[0]
render(sorted((D / "P12" / "NP" / "1").glob("*.mp4"))[0], walk_npz, int(ok[len(ok) // 2]), "thumb_walk.jpg")
st_npz = ROOT / "results" / "paper3_sway" / "mediapipe" / "full" / "P12_STAND_1.npz"
z = np.load(st_npz); ok = np.nonzero(~np.isnan(z["img"][:, 0, 0]))[0]
render(D / "P12" / "STAND" / "1" / "Stand_1_anonymized.mp4", st_npz, int(ok[len(ok) // 2]), "thumb_stand.jpg")
print("thumbnails written")
