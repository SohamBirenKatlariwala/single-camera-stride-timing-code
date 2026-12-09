"""Paper 3 extra MediaPipe runs (plan v0.1):
  stride2 : RQ3 - the 60 fps walking clips re-processed at every 2nd frame (effective 30 fps)
  np2     : sensitivity S2 - all walking clips with num_poses=2 (bystander detection)
Existing outputs are skipped. Usage: python src/paper3/run_variant.py stride2|np2 [workers]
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
variant = sys.argv[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = ROOT / "results" / "paper3" / "mediapipe" / variant
LOG = ROOT / "results" / "paper3" / f"run_{variant}.log"

clips = []
for v in sorted(D.glob("P*/*/*/*.mp4")):
    if v.parts[-3] not in ("FP", "NP", "SP"):
        continue
    c = cv2.VideoCapture(str(v)); fps = c.get(cv2.CAP_PROP_FPS); c.release()
    if variant == "stride2" and fps < 50:
        continue                      # RQ3 uses only the native 60 fps clips
    clips.append((v, fps))


def job(item):
    v, fps = item
    pid, cond, trial = v.parts[-4], v.parts[-3], v.parts[-2]
    out = OUT / pid / cond / f"{trial}.npz"
    if out.exists():
        return f"skip {pid}/{cond}/{trial}"
    extra = ["--stride", "2"] if variant == "stride2" else ["--num-poses", "2"]
    t = time.time()
    p = subprocess.run([sys.executable, str(ROOT / "src" / "extract_mediapipe.py"), str(v), str(MODEL), str(out),
                        "--fps", f"{fps:.6f}", *extra], capture_output=True, text=True)
    ok = [l for l in p.stdout.splitlines() if "detection rate" in l]
    msg = f"{pid}/{cond}/{trial} " + (ok[0].split(": ", 1)[1] if ok else f"FAILED {p.stderr[-300:]}") + f" [{time.time() - t:.0f}s]"
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    return msg


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    print(f"{variant}: {len(clips)} clips, workers={workers}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(job, clips), 1):
            print(f"[{i}/{len(clips)}] {m}", flush=True)
