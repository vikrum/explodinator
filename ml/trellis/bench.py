"""
Benchmark client for the TRELLIS worker. Server must be running.

    .venv/bin/python bench.py --image ../../spike/out/cutout_8809.png --job glasses_8809_512_s12 \
        --pipeline-type 512 --steps 12 [--label "low_vram=1"]

Polls /progress while the job runs, then appends one JSON line (result + /health
before/after) to outputs/bench.jsonl.
"""
import argparse
import json
import os
import threading
import time
import urllib.request

URL = os.environ.get("TRELLIS_URL", "http://127.0.0.1:8101")
HERE = os.path.dirname(os.path.abspath(__file__))


def get(path):
    with urllib.request.urlopen(URL + path, timeout=30) as r:
        return json.loads(r.read())


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--pipeline-type", default="512")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--alpha-mode", default="OPAQUE")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "outputs"))
    a = ap.parse_args()

    h0 = get("/health")
    body = dict(job_id=a.job, image_path=os.path.abspath(a.image), out_dir=os.path.abspath(a.out_dir),
                seed=a.seed, pipeline_type=a.pipeline_type, steps=a.steps, texture_size=a.texture_size,
                no_texture=a.no_texture, alpha_mode=a.alpha_mode)
    res = {}
    t = threading.Thread(target=lambda: res.update(post("/mesh", body)))
    t.start()
    last = None
    while t.is_alive():
        time.sleep(2)
        try:
            p = get(f"/progress/{a.job}")
        except Exception:
            continue
        key = (p.get("stage"), p.get("step"))
        if key != last:
            print(f"  [{p.get('elapsed_s', 0):7.1f}s] {p.get('stage_index')}/{p.get('stage_count')} "
                  f"{p.get('stage')} step={p.get('step')}/{p.get('steps')} attempt={p.get('attempt')}", flush=True)
            last = key
    t.join()
    h1 = get("/health")
    rec = {"job": a.job, "label": a.label, "image": a.image, "health_before": h0, "health_after": h1, "result": res}
    with open(os.path.join(a.out_dir, "bench.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(res, indent=2))
    print(f"health after: alloc={h1['mps_allocated_gb']} driver={h1['mps_driver_gb']} rss_peak={h1.get('rss_peak_gb')}")


if __name__ == "__main__":
    main()
