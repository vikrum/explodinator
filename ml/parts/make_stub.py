"""Build a stub multi-part "glasses" GLB + parts.json with the real exporter.

    uv run python make_stub.py            # -> outputs/stub/stub_parts.glb, stub_parts.json

The source is a multi-primitive GLB (one primitive per primitive shape, different
materials, the front frame textured with UVs). Labels are assigned per face of
trimesh.load(source, force='mesh') - the same convention the segmenters use - and
the front frame is split into left rim / bridge / right rim so the stub also has
cut caps. Units ~ TRELLIS (object spans ~1.0), +Y up, lenses face +Z.
"""

import json
import os
import shutil

import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from trimesh.visual.material import PBRMaterial

import postprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "stub")


def tortoiseshell(n=256, seed=0):
    rng = np.random.default_rng(seed)
    noise = np.zeros((n, n))
    for s in (4, 8, 16, 32):
        g = rng.random((s, s))
        noise += np.array(Image.fromarray((g * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC)) / 255.0 / s ** 0.3
    noise = (noise - noise.min()) / np.ptp(noise)
    dark, light = np.array([45, 25, 12]), np.array([170, 100, 40])
    img = dark + (light - dark) * (noise[..., None] ** 1.8)
    return Image.fromarray(img.astype(np.uint8))


def ellipse(cx, cy, rx, ry, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Polygon(np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1))


def build_source():
    lens_rx, lens_ry, lens_cx = 0.2, 0.15, 0.24
    rim = 0.035
    depth = 0.04
    # front frame: two rims + bridge as one extruded polygon with two holes
    outer = unary_union([
        ellipse(-lens_cx, 0, lens_rx + rim, lens_ry + rim),
        ellipse(lens_cx, 0, lens_rx + rim, lens_ry + rim),
        Polygon([(-0.08, 0.05), (0.08, 0.05), (0.08, 0.09), (-0.08, 0.09)]),
        # end pieces for the hinges
        Polygon([(-0.5, 0.02), (-0.43, 0.02), (-0.43, 0.08), (-0.5, 0.08)]),
        Polygon([(0.43, 0.02), (0.5, 0.02), (0.5, 0.08), (0.43, 0.08)]),
    ])
    frame_poly = outer.difference(ellipse(-lens_cx, 0, lens_rx, lens_ry)).difference(
        ellipse(lens_cx, 0, lens_rx, lens_ry))
    frame = trimesh.creation.extrude_polygon(frame_poly, depth)
    frame.apply_translation([0, 0, -depth / 2])
    frame = frame.subdivide_to_size(0.02, max_iter=12)
    uv = (frame.vertices[:, :2] - [-0.5, -0.2]) / [1.0, 0.4]
    frame.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=PBRMaterial(name="frame", baseColorTexture=tortoiseshell(),
                                    metallicFactor=0.0, roughnessFactor=0.45))

    lens_mat = PBRMaterial(name="lens", baseColorFactor=[150, 190, 220, 110], alphaMode="BLEND",
                           metallicFactor=0.0, roughnessFactor=0.05, doubleSided=True)
    lenses = []
    for sx in (-1, 1):
        lens = trimesh.creation.extrude_polygon(ellipse(sx * lens_cx, 0, lens_rx + 0.004, lens_ry + 0.004), 0.012)
        lens.apply_translation([0, 0, -0.006])
        lens.visual = trimesh.visual.TextureVisuals(material=lens_mat)
        lenses.append(lens)

    temple_mat = PBRMaterial(name="temple", baseColorFactor=[60, 35, 20, 255],
                             metallicFactor=0.0, roughnessFactor=0.5)
    temples = []
    for sx in (-1, 1):
        arm = trimesh.creation.box(extents=[0.025, 0.035, 0.78])
        arm.apply_translation([sx * 0.4875, 0.05, -0.39 - depth / 2])
        tip = trimesh.creation.box(extents=[0.025, 0.035, 0.16])
        tip.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-40), [1, 0, 0]))
        tip.apply_translation([sx * 0.4875, -0.0, -0.78 - depth / 2 - 0.04])
        t = trimesh.util.concatenate([arm, tip])
        t.visual = trimesh.visual.TextureVisuals(material=temple_mat)
        temples.append(t)

    hinge_mat = PBRMaterial(name="hinge", baseColorFactor=[200, 200, 205, 255],
                            metallicFactor=1.0, roughnessFactor=0.3)
    hinges = []
    for sx in (-1, 1):
        h = trimesh.creation.cylinder(radius=0.012, height=0.06, sections=16)
        h.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
        h.apply_translation([sx * 0.5, 0.05, -depth / 2 - 0.01])
        h.visual = trimesh.visual.TextureVisuals(material=hinge_mat)
        hinges.append(h)

    scene = trimesh.Scene()
    names = ["frame", "lens_L", "lens_R", "temple_L", "temple_R", "hinge_L", "hinge_R"]
    for name, g in zip(names, [frame, *lenses, *temples, *hinges]):
        scene.add_geometry(g, node_name=name, geom_name=name)
    return scene, names


def main():
    os.makedirs(OUT, exist_ok=True)
    scene, names = build_source()
    src = os.path.join(OUT, "stub_source.glb")
    scene.export(src)

    prims = postprocess.load_primitives(src)
    concat = trimesh.load(src, force="mesh")
    assert len(concat.faces) == sum(len(p.faces) for p in prims)
    # label = primitive index; split the frame (primitive whose faces are textured) by x
    labels, off = [], 0
    for i, p in enumerate(prims):
        lab = np.full(len(p.faces), i + 2, dtype=np.int64)
        if p.visual.kind == "texture" and getattr(p.visual, "uv", None) is not None and len(p.visual.uv):
            x = p.triangles_center[:, 0]
            lab = np.where(x < -0.08, 0, np.where(x > 0.08, 1, 9))
        labels.append(lab)
        off += len(p.faces)
    labels = np.concatenate(labels)
    np.save(os.path.join(OUT, "stub_labels.npy"), labels)
    res = postprocess.build_parts(src, labels, OUT, min_area_frac=0.001, out_name="stub_parts.glb",
                                 smooth_iters=0, split_components=False)
    shutil.move(res["parts_json_path"], os.path.join(OUT, "stub_parts.json"))
    meta = json.load(open(os.path.join(OUT, "stub_parts.json")))
    print(os.path.join(OUT, "stub_parts.glb"))
    print(os.path.join(OUT, "stub_parts.json"))
    print("n_parts", res["n_parts"], [(p["id"], p["face_count"], p["has_cap"]) for p in meta["parts"]])


if __name__ == "__main__":
    main()
