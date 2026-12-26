import argparse
import hashlib
import io
import json
from pathlib import Path
import random

from PIL import Image, ImageEnhance, ImageFilter

RECIPES = {
    "blur": (0.8, 1.4, 2.0),
    "rotate": (1, 3, 6),
    "jpeg": (50, 30, 15),
    "contrast": (0.7, 0.5, 0.35),
    "photocopy": (160, 180, 200),
    "crop": (0.03, 0.06, 0.10),
}


def apply_degradation(im, kind, param, edge="bottom"):
    rgb = im.convert("RGB")
    if kind == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=param))
    if kind == "rotate":
        return rgb.rotate(param, resample=Image.Resampling.BICUBIC, fillcolor="white")
    if kind == "jpeg":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=int(param))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "contrast":
        return ImageEnhance.Contrast(rgb).enhance(param)
    if kind == "photocopy":
        # Grayscale + threshold + light salt-and-pepper grain to mimic office photocopying.
        gray = rgb.convert("L").point(lambda p: 255 if p > param else max(0, p - 40))
        rng = random.Random(int(param))
        px = gray.load()
        w, h = gray.size
        for _ in range((w * h) // 400):
            px[rng.randrange(w), rng.randrange(h)] = rng.choice((0, 40, 255))
        return gray.convert("RGB")
    if kind == "crop":
        w, h = rgb.size
        dx, dy = int(w * param), int(h * param)
        box = {
            "bottom": (0, 0, w, h - dy),
            "top": (0, dy, w, h),
            "right": (0, 0, w - dx, h),
            "left": (dx, 0, w, h),
        }[edge]
        return rgb.crop(box)
    raise ValueError(f"Unknown degradation: {kind}")


def degrade_dir(src_dir, out_dir, seed=7):
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    kinds = list(RECIPES.keys())
    manifest = {"source": str(src), "seed": seed, "files": {}}

    for i, img_path in enumerate(sorted(src.glob("*.png"))):
        truth_path = img_path.with_suffix(".json")
        if not truth_path.exists():
            continue
        kind = kinds[i % len(kinds)]
        param = RECIPES[kind][i % 3]
        edge = rng.choice(("bottom", "top", "left", "right")) if kind == "crop" else None
        with Image.open(img_path) as im:
            deg = apply_degradation(im, kind, param, edge=edge or "bottom")
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        truth["degradation"] = {"kind": kind, "param": param, "edge": edge}
        if kind == "crop":
            truth["expected_abstain"] = True
        stem = f"{img_path.stem}_{kind}"
        out_img, out_truth = out / f"{stem}.png", out / f"{stem}.json"
        deg.save(out_img, format="PNG")
        out_truth.write_text(json.dumps(truth, indent=2), encoding="utf-8")
        manifest["files"][stem] = {
            "kind": kind,
            "param": param,
            "edge": edge,
            "image_sha256": hashlib.sha256(out_img.read_bytes()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Create degraded invoice variants")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    m = degrade_dir(args.src, args.out, seed=args.seed)
    print(f"Created {len(m['files'])} degraded images -> {args.out}")


if __name__ == "__main__":
    main()
