"""Bench all segmenters through the running parts server (:8102).

    uv run python bench_parts.py [--methods samesh,partfield,p3sam] [GLB ...]

For each GLB x method: POST /segment, POST /parts, render label previews with
spike/render_labels.py; appends one JSON line per run to outputs/bench/results.jsonl.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "outputs", "bench")
URL = "http://127.0.0.1:8102"

DEFAULT = [
    os.path.join(REPO, "ml/trellis/outputs/glasses_8809_1024_s12_lv1.glb"),
    os.path.join(REPO, "ml/trellis/outputs/glasses_8811_1024_s12_lv1.glb"),
    os.path.join(REPO, "ml/trellis/outputs/glasses_8809_512_s12_lv1.glb"),
    os.path.join(HERE, "test_assets/ChairDamaskPurplegold.glb"),
    os.path.join(HERE, "test_assets/AnisotropyBarnLamp.glb"),
]


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": e.code, "detail": e.read().decode()[:2000]}


def health():
    with urllib.request.urlopen(URL + "/health") as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glbs", nargs="*")
    ap.add_argument("--methods", default="samesh,partfield,p3sam")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for glb in a.glbs or DEFAULT:
        name = os.path.splitext(os.path.basename(glb))[0]
        for method in a.methods.split(","):
            d = os.path.join(OUT, f"{name}__{method}")
            t = time.time()
            seg = post("/segment", {"glb_path": glb, "method": method, "out_dir": d, "k": a.k})
            seg_wall = time.time() - t
            mem_after_seg = health().get("mps_driver_gb")
            rec = {"glb": glb, "method": method, "segment": seg, "segment_wall_s": round(seg_wall, 2),
                   "mps_driver_gb_after_segment": mem_after_seg}
            if "labels_path" in seg:
                t = time.time()
                parts = post("/parts", {"glb_path": glb, "labels_path": seg["labels_path"],
                                        "out_dir": os.path.join(d, "parts")})
                rec["parts"] = parts
                rec["parts_wall_s"] = round(time.time() - t, 2)
                py = os.path.join(HERE, ".venv", "bin", "python")
                rl = os.path.join(REPO, "spike", "render_labels.py")
                subprocess.run([py, rl, glb, seg["labels_path"], "--size", "384",
                                "--title", f"{name} {method} raw n={seg.get('n_parts')}",
                                "--out", os.path.join(REPO, "spike", "out", "bench", f"{name}__{method}_raw.png")],
                               capture_output=True)
                if "glb_path" in parts:
                    subprocess.run([py, rl, parts["glb_path"], "--size", "384", "--explode", "0.3",
                                    "--title", f"{name} {method} parts n={parts.get('n_parts')} exploded",
                                    "--out", os.path.join(REPO, "spike", "out", "bench", f"{name}__{method}_parts.png")],
                                   capture_output=True)
            print(json.dumps({k: (v if k != "segment" else {kk: vv for kk, vv in v.items() if kk != "labels_by_k"})
                              for k, v in rec.items()}), flush=True)
            with open(os.path.join(OUT, "results.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    sys.exit(main())
