"""SAM 2.1 (HF transformers) wrapper: cached image embeddings, point prompts, and a
simple automatic-mask generator (grid prompts + score/stability filter + NMS).

Coordinates: images are loaded with PIL.ImageOps.exif_transpose, so all pixel
coordinates (clicks, masks) are in the EXIF-transposed *display* orientation,
origin top-left, x right, y down, in original full-resolution pixels.
"""

from __future__ import annotations

import os
import threading
import time
import uuid

import numpy as np
import torch
from PIL import Image, ImageOps

MODEL_ID = os.environ.get("SAM2_MODEL", "facebook/sam2.1-hiera-large")


def load_image(path: str) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def pick_device() -> torch.device:
    want = os.environ.get("PARTS_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class SamEngine:
    def __init__(self, model_id: str = MODEL_ID, device: torch.device | None = None):
        from transformers import Sam2Model, Sam2Processor
        self.device = device or pick_device()
        t = time.time()
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()
        self.load_s = time.time() - t
        self.cache: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.model_id = model_id

    # ------------------------------------------------------------------ embed
    @torch.no_grad()
    def embed_pil(self, img: Image.Image) -> dict:
        inputs = self.processor(images=img, return_tensors="pt")
        pv = inputs["pixel_values"].to(self.device)
        emb = self.model.get_image_embeddings(pv)
        return {"emb": emb, "original_sizes": inputs["original_sizes"], "size": img.size}

    def embed(self, image_path: str) -> dict:
        img = load_image(image_path)
        with self.lock:
            e = self.embed_pil(img)
        image_id = uuid.uuid4().hex[:12]
        e["path"] = image_path
        self.cache[image_id] = e
        while len(self.cache) > 16:  # keep memory bounded
            self.cache.pop(next(iter(self.cache)))
        return {"image_id": image_id, "width": img.size[0], "height": img.size[1]}

    # ------------------------------------------------------------------ click
    @torch.no_grad()
    def predict(self, e: dict, points, labels, multimask: bool = True):
        """points: list of [x,y] (display px), labels: list of 1/0. Returns best
        (H,W) bool mask and score."""
        inputs = self.processor(images=None, input_points=[[points]], input_labels=[[labels]],
                                original_sizes=e["original_sizes"], return_tensors="pt")
        with self.lock:
            out = self.model(image_embeddings=[x for x in e["emb"]],
                             input_points=inputs["input_points"].to(self.device),
                             input_labels=inputs["input_labels"].to(self.device),
                             multimask_output=multimask)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), e["original_sizes"])[0]
        scores = out.iou_scores.cpu()[0, 0]
        m = masks[0]  # (n_masks, H, W)
        i = int(torch.argmax(scores))
        return m[i].numpy().astype(bool), float(scores[i])

    def click(self, image_id: str, points, out_path: str) -> dict:
        if image_id not in self.cache:
            raise KeyError(f"unknown image_id {image_id}; call /sam/embed first")
        e = self.cache[image_id]
        pts = [[float(p[0]), float(p[1])] for p in points]
        lab = [int(p[2]) if len(p) > 2 else 1 for p in points]
        # one click is ambiguous (part vs whole) -> multimask + best score;
        # several clicks are specific enough for a single mask
        mask, score = self.predict(e, pts, lab, multimask=len(pts) == 1)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(out_path)
        return {"mask_path": out_path, "score": score}

    # -------------------------------------------------------------- automatic
    @torch.no_grad()
    def auto_masks(self, img: Image.Image, points_per_side: int = 16, batch: int = 64,
                   pred_iou_thresh: float = 0.7, stability_thresh: float = 0.85,
                   nms_iou: float = 0.7, min_area: int = 50, valid: np.ndarray | None = None):
        """Grid-prompt automatic masks. Returns list of dicts {mask (H,W) bool, score}.
        `valid` (H,W) bool restricts grid points (e.g. object foreground)."""
        e = self.embed_pil(img)
        W, H = img.size
        g = (np.arange(points_per_side) + 0.5) / points_per_side
        gx, gy = np.meshgrid(g * W, g * H)
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        if valid is not None:
            ok = valid[np.clip(pts[:, 1].astype(int), 0, H - 1), np.clip(pts[:, 0].astype(int), 0, W - 1)]
            pts = pts[ok]
        cands = []
        for b0 in range(0, len(pts), batch):
            p = pts[b0:b0 + batch]
            inputs = self.processor(images=None, input_points=[[[list(map(float, q))] for q in p]],
                                    input_labels=[[[1] for _ in p]],
                                    original_sizes=e["original_sizes"], return_tensors="pt")
            out = self.model(image_embeddings=[x for x in e["emb"]],
                             input_points=inputs["input_points"].to(self.device),
                             input_labels=inputs["input_labels"].to(self.device),
                             multimask_output=True)
            logits = self.processor.post_process_masks(out.pred_masks.cpu(), e["original_sizes"],
                                                       binarize=False)[0]  # (P,3,H,W)
            scores = out.iou_scores.cpu()[0]  # (P,3)
            # stability: IoU between thresholds +-1 on logits
            hi = (logits > 1.0).flatten(2).sum(-1).float()
            lo = (logits > -1.0).flatten(2).sum(-1).float()
            stab = hi / lo.clamp(min=1)
            keep = (scores > pred_iou_thresh) & (stab > stability_thresh)
            for pi, mi in torch.nonzero(keep).tolist():
                m = (logits[pi, mi] > 0).numpy()
                if m.sum() >= min_area:
                    cands.append({"mask": m, "score": float(scores[pi, mi]) * float(stab[pi, mi])})
        # NMS by mask IoU (on downsampled masks for speed)
        cands.sort(key=lambda c: -c["score"])
        kept = []
        small = []
        for c in cands:
            s = c["mask"][::4, ::4]
            dup = False
            for k in small:
                inter = np.logical_and(s, k).sum()
                uni = np.logical_or(s, k).sum()
                if uni and inter / uni > nms_iou:
                    dup = True
                    break
            if not dup:
                kept.append(c)
                small.append(s)
        return kept


def _fill_lens_holes(m: np.ndarray, min_solidity: float = 0.85, min_frac: float = 0.002,
                     max_frac: float = 0.35) -> np.ndarray:
    """Fill enclosed holes that look like see-through panels (glasses lenses, windows).

    Segmenters (Apple Vision especially) treat clear lenses as background, so TRELLIS
    would build an empty frame. Lens holes are compact and convex (solidity ~0.98+ on the
    spike photos); gaps such as a temple crossing behind the frame are long and thin, so
    they fail the solidity test and stay open. Areas are fractions of the mask bbox."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    holes, n = ndimage.label(ndimage.binary_fill_holes(m) & ~m)
    if n == 0:
        return m
    ys, xs = np.nonzero(m)
    bbox_area = float((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
    out = m.copy()
    rng = np.random.default_rng(0)
    for i in range(1, n + 1):
        hy, hx = np.nonzero(holes == i)
        frac = len(hx) / bbox_area
        if not (min_frac <= frac <= max_frac):
            continue
        pts = np.c_[hx, hy]
        if len(pts) > 20000:
            pts = pts[rng.choice(len(pts), 20000, replace=False)]
        try:
            solidity = len(hx) / ConvexHull(pts).volume
        except Exception:
            continue
        if solidity >= min_solidity:
            out[hy, hx] = True
    return out


def cutout(image_path: str, mask_path: str, out_path: str, feather_px: float = 1.5,
           fill_holes: bool = False, crop: bool = True, pad_frac: float = 0.08,
           fill_lens_holes: bool = True) -> dict:
    """RGBA PNG with alpha = mask (lightly feathered). Image is EXIF-transposed;
    mask must be in display orientation (as written by /sam/click). If crop, the
    output is cropped to the mask bbox plus padding (square), which is what
    TRELLIS prefers; bbox is reported in display-pixel coords of the source."""
    from scipy import ndimage
    img = load_image(image_path)
    m = np.array(Image.open(mask_path).convert("L")) > 127
    if m.shape != (img.size[1], img.size[0]):
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 127
    if fill_holes:
        m = ndimage.binary_fill_holes(m)
    elif fill_lens_holes:
        m = _fill_lens_holes(m)
    # drop tiny islands (< 0.5% of the largest component)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = np.flatnonzero(sizes >= 0.005 * sizes.max()) + 1
        m = np.isin(lab, keep)
    alpha = m.astype(np.float32)
    if feather_px > 0:
        alpha = ndimage.gaussian_filter(alpha, feather_px)
        alpha = np.where(m, np.maximum(alpha, 0.5), alpha)  # keep interior solid-ish
    rgba = np.dstack([np.array(img), (alpha * 255).astype(np.uint8)])
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        raise ValueError("empty mask")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bbox = [x0, y0, x1, y1]
    if crop:
        side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        canvas = np.zeros((side, side, 4), np.uint8)
        sx0, sy0 = cx - side // 2, cy - side // 2
        H, W = m.shape
        ax0, ay0 = max(sx0, 0), max(sy0, 0)
        ax1, ay1 = min(sx0 + side, W), min(sy0 + side, H)
        canvas[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0] = rgba[ay0:ay1, ax0:ax1]
        rgba = canvas
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    return {"out_path": out_path, "bbox": bbox}
