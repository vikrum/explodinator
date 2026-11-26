"""Segment many meshes in one warm process; writes outputs/<stem>_<mode>/{labels.npy,labels.json,render.png,...}.

uv run python tools/batch.py OUTDIR MESH.glb [MESH.glb ...]   (env MODES=iou,finest0.4 DEVICE=mps)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from render_labels import main as render  # noqa: E402

from p3sam_mac.segment import segment, write_preview  # noqa: E402

out_root = Path(sys.argv[1])
modes = os.environ.get("MODES", "iou,finest0.4").split(",")
device = os.environ.get("DEVICE", "mps")
rows = []
for mesh in sys.argv[2:]:
    for mode in modes:
        kw = {"mask_select": "iou"} if mode == "iou" else {"mask_select": "finest", "finest_min_iou": float(mode[6:])}
        labels, info = segment(mesh, device=device, return_info=True, **kw)
        d = out_root / f"{Path(mesh).stem}_{mode}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "labels.npy", labels)
        info["preview"] = write_preview(trimesh.load(mesh, force="mesh"), labels, str(d / "labels"))
        (d / "labels.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        render(mesh, str(d / "labels.npy"), str(d / "render.png"), f"{Path(mesh).name} [{mode}] parts={info['n_parts']}")
        row = dict(mesh=Path(mesh).name, mode=mode, faces=info["n_faces"], parts=info["n_parts"],
                   t_total=info["t_total_s"], t_feat=info["t_features_s"], t_heads=info["t_prompt_inference_s"],
                   peak_gb=info.get("peak_mps_driver_mem_gb"),
                   top_areas=[round(a, 3) for a in info["part_area_frac"][:8]])
        print(json.dumps(row), flush=True)
        rows.append(row)
(out_root / "batch_summary.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
