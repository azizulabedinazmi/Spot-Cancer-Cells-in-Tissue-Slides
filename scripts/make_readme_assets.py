"""Animated README assets built from results/ (nothing typed by hand).

    python scripts/make_readme_assets.py

assets/results.svg : animated bar card of PCam test AUC (D4 TTA) and Grad-CAM centre-mass ratios
assets/gradcam.gif : Grad-CAM heat fading in and out over test patches (from results/gradcam_*/examples.npz)
"""

import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
R, A = ROOT / "results", ROOT / "assets"


def load(name):
    p = R / name / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def auc_rows():
    rows = []
    main = [load(f"convnext_tiny_192_seed{s}") for s in (0, 1, 2)]
    main = [m for m in main if m]
    if main:
        rows.append(("ConvNeXt-T 192 px (mean of seeds)", float(np.mean([m["test_d4"]["auc"] for m in main]))))
    for name, label in (("convnext_tiny_96_seed0", "ConvNeXt-T 96 px (no upscale)"),
                        ("convnext_tiny_192_nohed_seed0", "ConvNeXt-T, no HED jitter"),
                        ("effnet_b2_192_seed0", "EfficientNet-B2 192 px")):
        m = load(name)
        if m:
            rows.append((label, m["test_d4"]["auc"]))
    m = load("ensemble_convnext3_effnet")
    if m:
        rows.append(("Ensemble (4 models)", m["test"]["auc"]))
    rows.append(("P4M-DenseNet (Veeling et al. 2018)", 0.963))
    return rows


def results_svg():
    rows = auc_rows()
    lo, hi = 0.95, 1.0
    w, bar_x, bar_w = 1200, 360, 600
    h = 90 + 38 * len(rows) + 175
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
             f'aria-labelledby="rt rd"><title id="rt">Results</title><desc id="rd">Animated bar chart of PCam test AUC '
             f'with eight-view test-time augmentation for each model, and occlusion results.</desc>',
             '<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#38BDF8"/>'
             '<stop offset="0.5" stop-color="#E879F9"/><stop offset="1" stop-color="#F2B705"/></linearGradient>'
             '<style>text{font-family:"Segoe UI",Helvetica,Arial,sans-serif}'
             '.b{transform-box:fill-box;transform-origin:left;animation:grow 1.6s cubic-bezier(.2,.8,.2,1) both}'
             '@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}'
             '.v{opacity:0;animation:fade .6s ease-out forwards}@keyframes fade{to{opacity:1}}</style></defs>',
             f'<rect width="{w}" height="{h}" rx="18" fill="#0B1020"/>',
             '<text x="40" y="48" fill="#F8FAFC" font-size="22" font-weight="700">PCam test AUC (8-view TTA)</text>',
             f'<text x="{bar_x}" y="74" fill="#64748B" font-size="12">{lo:.2f}</text>'
             f'<text x="{bar_x + bar_w}" y="74" fill="#64748B" font-size="12" text-anchor="end">{hi:.2f}</text>']
    for i, (label, auc) in enumerate(rows):
        y = 90 + 38 * i
        frac = max(0.0, min(1.0, (auc - lo) / (hi - lo)))
        ref = label.startswith("P4M")
        fill = "#475569" if ref else "url(#g)"
        parts.append(f'<text x="40" y="{y + 19}" fill="{"#94A3B8" if ref else "#E2E8F0"}" font-size="15">{label}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bar_w}" height="20" rx="10" fill="#1E293B"/>')
        parts.append(f'<rect class="b" style="animation-delay:{0.15 * i:.2f}s" x="{bar_x}" y="{y + 4}" '
                     f'width="{bar_w * frac:.1f}" height="20" rx="10" fill="{fill}"/>')
        parts.append(f'<text class="v" style="animation-delay:{0.15 * i + 1.2:.2f}s" x="{bar_x + bar_w + 16}" y="{y + 19}" '
                     f'fill="#F8FAFC" font-size="15" font-weight="700">{auc:.4f}</text>')
    occ = json.loads((R / "occlusion" / "metrics.json").read_text()) if (R / "occlusion" / "metrics.json").exists() else None
    if occ and "convnext_tiny_192_seed0" in occ:
        o = occ["convnext_tiny_192_seed0"]
        y0 = 90 + 38 * len(rows) + 30
        parts.append(f'<text x="40" y="{y0}" fill="#F8FAFC" font-size="22" font-weight="700">'
                     'Occlusion: what does ConvNeXt-T need? (test AUC)</text>')
        items = [("full patch", o["full"]["auc"], "url(#g)"),
                 ("label window hidden", o["no_centre"]["auc"], "#E879F9"),
                 ("only the label window", o["centre_only"]["auc"], "#475569")]
        lo2 = 0.75
        for i, (label, v, fill) in enumerate(items):
            y = y0 + 16 + 34 * i
            frac2 = (v - lo2) / (1 - lo2)
            parts.append(f'<text x="40" y="{y + 17}" fill="#E2E8F0" font-size="15">{label}</text>')
            parts.append(f'<rect x="{bar_x}" y="{y + 3}" width="{bar_w}" height="18" rx="9" fill="#1E293B"/>')
            parts.append(f'<rect class="b" style="animation-delay:{1.0 + 0.2 * i:.2f}s" x="{bar_x}" y="{y + 3}" '
                         f'width="{bar_w * frac2:.1f}" height="18" rx="9" fill="{fill}"/>')
            parts.append(f'<text class="v" style="animation-delay:{2.0 + 0.2 * i:.2f}s" x="{bar_x + bar_w + 16}" '
                         f'y="{y + 17}" fill="#F8FAFC" font-size="15" font-weight="700">{v:.4f}</text>')
        parts.append(f'<text x="{bar_x}" y="{y0 + 16 + 34 * 3 + 14}" fill="#64748B" font-size="12">axis 0.75 to 1.00</text>')
    parts.append("</svg>")
    (A / "results.svg").write_text("\n".join(parts), encoding="utf-8")
    print("wrote assets/results.svg")


def gradcam_gif(run="convnext_tiny_192_seed0", scale=2):
    p = R / f"gradcam_{run}" / "examples.npz"
    if not p.exists():
        return
    d = np.load(p, allow_pickle=True)
    keep = [i for i, k in enumerate(d["kind"]) if str(k) in ("tp", "tn")][:8]
    cmap = colormaps["inferno"]
    tiles = []
    for i in keep:
        img = d["images"][i].astype(np.float32) / 255
        heat = cmap(d["cams"][i])[..., :3]
        tiles.append((img, heat, str(d["kind"][i]).upper(), float(d["p"][i])))
    s = 96 * scale
    pad, cols = 10, 4
    rows = (len(tiles) + cols - 1) // cols
    frames = []
    for t in list(np.linspace(0, 0.6, 6)) + [0.6] * 4 + list(np.linspace(0.6, 0, 6)) + [0.0] * 3:
        canvas = Image.new("RGB", (cols * (s + pad) + pad, rows * (s + pad + 22) + pad), (11, 16, 32))
        dr = ImageDraw.Draw(canvas)
        for j, (img, heat, kind, prob) in enumerate(tiles):
            mix = (1 - t) * img + t * heat
            im = Image.fromarray((mix * 255).astype(np.uint8)).resize((s, s), Image.NEAREST)
            x, y = pad + (j % cols) * (s + pad), pad + (j // cols) * (s + pad + 22)
            canvas.paste(im, (x, y))
            dr.rectangle([x + 32 * scale, y + 32 * scale, x + 64 * scale, y + 64 * scale], outline=(56, 189, 248), width=2)
            dr.text((x + 4, y + s + 4), f"{kind}  p(tumour)={prob:.2f}", fill=(226, 232, 240))
        frames.append(canvas.quantize(colors=128))
    frames[0].save(A / "gradcam.gif", save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=True)
    print("wrote assets/gradcam.gif", round((A / "gradcam.gif").stat().st_size / 1e6, 2), "MB")


def sync_readme_table():
    """Replace the block between the RESULTS markers in README.md with results/generated/table_main.md."""
    t = R / "generated" / "table_main.md"
    readme = ROOT / "README.md"
    if not t.exists():
        return
    s = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in s and b in s:
        s = s.split(a)[0] + a + "\n" + t.read_text(encoding="utf-8") + b + s.split(b)[1]
        readme.write_text(s, encoding="utf-8")
        print("synced README results table")


if __name__ == "__main__":
    A.mkdir(exist_ok=True)
    results_svg()
    gradcam_gif()
    sync_readme_table()
