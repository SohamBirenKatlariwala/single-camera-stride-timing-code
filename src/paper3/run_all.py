"""Paper 3: MediaPipe (full) on all Insole-GAITRite walking clips (FP/NP/SP), at each file's true fps.

STAND/SITDOWN clips are skipped (plan v0.1). Existing outputs are skipped (safe restart).
Usage: python src/paper3/run_all.py 2
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "insole-gaitrite"
MODEL = ROOT / "models" / "pose_landmarker_full.task"
OUT = ROOT / "results" / "paper3" / "mediapipe" / "full"
LOG = ROOT / "results" / "paper3" / "run_full.log"
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2

clips = sorted(p for p in D.glob("P*/*/*/*.mp4") if p.parts[-3] in ("FP", "NP", "SP"))


def job(v):
    pid, cond, trial = v.parts[-4], v.parts[-3], v.parts[-2]
    out = OUT / pid / cond / f"{trial}.npz"
    if out.exists():
        return f"skip {pid}/{cond}/{trial}"
    cap = cv2.VideoCapture(str(v)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "src" / "extract_mediapipe.py"), str(v), str(MODEL), str(out),
                        "--fps", f"{fps:.6f}"], capture_output=True, text=True)
    ok = [l for l in r.stdout.splitlines() if "detection rate" in l]
    msg = f"{pid}/{cond}/{trial} fps={fps:.3f} " + (ok[0].split(": ", 1)[1] if ok else f"FAILED {r.stderr[-300:]}") + f" [{time.time() - t:.0f}s]"
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    return msg


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} walking clips, workers={workers}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(job, clips), 1):
            print(f"[{i}/{len(clips)}] {m}", flush=True)
