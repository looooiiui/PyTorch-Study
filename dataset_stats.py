"""统计 fusion_random_c3 / c4 两个数据集的多样性与规模

注意：不要在缩略图上算 std——边缘图的纹理一平均就没了，
会得到"std=0.003、两两差=0.002"这种假象。这里用原图中心裁片算。
"""

import itertools
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CROP = 256

for tag in ["c4", "c3", "rgba_c4", "semantic_c4"]:
    d = ROOT / "dataset" / ("fusion_random_" + tag)
    if not d.exists():
        continue
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))

    crops = []
    for r in man:
        im = Image.open(d / r["file"]).convert("L")
        W, H = im.size
        x, y = (W - CROP) // 2, (H - CROP) // 2
        crops.append(np.asarray(im.crop((x, y, x + CROP, y + CROP)),
                                dtype=np.float32) / 255.0)

    rnd = random.Random(0)
    idx = rnd.sample(range(len(crops)), 40)
    diffs = [np.abs(crops[i] - crops[j]).mean() for i, j in itertools.combinations(idx, 2)]

    stds = np.array([c.std() for c in crops])
    out_stds = np.array([r["out_std"] for r in man])
    n_kernel = len(man[0]["kernels"])
    size_mb = sum(p.stat().st_size for p in (d / "images").iterdir()) / 1e6
    combos = {tuple(r["kernel_short"]) for r in man}

    print(f"[{tag}] n={len(man)}  通道={n_kernel}  图片合计={size_mb:.1f} MB")
    print(f"   两两平均差={np.mean(diffs):.3f}  (min {min(diffs):.3f} / max {max(diffs):.3f})")
    print(f"   中心裁片 std: 均值={stds.mean():.3f} 中位={np.median(stds):.3f} 最小={stds.min():.3f}")
    print(f"   全图 std（manifest）: 均值={out_stds.mean():.3f} 最小={out_stds.min():.3f}")
    print(f"   不同核组合数={len(combos)} / 理论上限={7 ** n_kernel}")
