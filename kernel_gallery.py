"""单核逐个扫一遍：7 个 3x3 核在同一张图上单独卷积的结果集合图

上排：原始响应（对称标度，黑=负、中灰=0、白=正）
下排：get_convolution_layer_one_normalization 的结果（0~1，融合器实际吃到的输入）

面板用的是自动挑选的细节裁片（梯度能量最高的窗口），原图上有红框标出位置——
整张 2559px 宽的图压进 7 列里就只剩纹理了，看不出核的差别。

用法: python kernel_gallery.py
输出: repro_out/kernel_gallery.png + 控制台统计表
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from image_handle.image_handle import Image_Handle, Image_Kind   # noqa: E402
from lib.convolution.convolution import Convolution              # noqa: E402
from lib.DefaultConst.DefaultConst import DefaultConst           # noqa: E402
from debug_system.debug_system import Debug_System               # noqa: E402

Debug_System.debug_enable = False
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"

CROP_H, CROP_W = 800, 700          # 裁片尺寸（高, 宽）
GAMMA = 0.5                        # 显示用幂次拉伸（符号保留），否则弱响应看不清

KERNELS = [
    ("Sobel-X 横向差分", DefaultConst.DEFAULT_KERNEL_SOBEL_X),
    ("Sobel-Y 纵向差分", DefaultConst.DEFAULT_KERNEL_SOBEL_Y),
    ("Laplacian 4邻域", DefaultConst.KERNEL_LAPLACIAN),
    ("Laplacian 8邻域", DefaultConst.KERNEL_LAPLACIAN_8),
    ("Gaussian 3x3 低通", DefaultConst.KERNEL_GAUSSIAN_3x3),
    ("Sharpen 锐化", DefaultConst.KERNEL_SHARPEN),
    ("All-ones 均值", DefaultConst.DEFAULT_KERNEL_ALL),
]


def matrix_text(k):
    return "\n".join(" ".join(f"{int(v):+d}" for v in row) for row in k.cpu().tolist())


def pick_crop(img):
    """在图上找梯度能量最密的窗口，保证裁片里有东西可看"""
    H, W = img.shape
    gx = Convolution.get_convolution_layer_one(img, DefaultConst.DEFAULT_KERNEL_SOBEL_X)
    gy = Convolution.get_convolution_layer_one(img, DefaultConst.DEFAULT_KERNEL_SOBEL_Y)
    energy = (gx.abs() + gy.abs())[None, None]
    s = 8                                            # 先降采样，省显存
    small = F.avg_pool2d(energy, s)
    h, w = CROP_H // s, CROP_W // s
    blocks = small.unfold(2, h, max(h // 4, 1)).unfold(3, w, max(w // 4, 1))
    score = blocks.mean(dim=(0, 1, 2, 3))
    i, j = divmod(int(score.argmax()), score.shape[1])
    y0 = min(i * max(h // 4, 1) * s, H - CROP_H)
    x0 = min(j * max(w // 4, 1) * s, W - CROP_W)
    return y0, x0


def main():
    img = Image_Handle.load_training_gray_image("train_image.png", DEV, Image_Kind.Gray)
    H, W = img.shape
    y0, x0 = pick_crop(img)
    crop = img[y0:y0 + CROP_H, x0:x0 + CROP_W]
    print(f"image = {tuple(img.shape)} (Gray) · crop y[{y0}:{y0+CROP_H}] x[{x0}:{x0+CROP_W}]\n")

    recs = []
    for name, k in KERNELS:
        raw = Convolution.get_convolution_layer_one(crop, kernel=k)
        norm = Convolution.get_convolution_layer_one_normalization(crop, kernel=k)
        zero_ratio = (raw.abs() < 1e-6).float().mean().item()
        recs.append(dict(name=name, k=k, raw=raw, norm=norm, zero_ratio=zero_ratio))
        print(f"{name:20s} min={raw.min():+8.3f} max={raw.max():+8.3f} "
              f"std={raw.std():.4f} 零响应={zero_ratio:6.2%}")

    # ---------------- 出图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n = len(recs)
    pw = 2.05                                        # 单列宽（英寸）
    pr = pw * CROP_H / CROP_W                        # 单面板高
    fig = plt.figure(figsize=(pw * (n + 1.15), pr * 2 + 1.35))
    gs = fig.add_gridspec(2, n + 1, width_ratios=[1.15] + [1] * n,
                          wspace=0.05, hspace=0.20,
                          left=0.012, right=0.995, top=0.90, bottom=0.075)
    box = dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", alpha=0.85)

    # 左上：原图 + 红线框出裁片位置
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img.cpu().numpy(), cmap="gray")
    ax.add_patch(Rectangle((x0, y0), CROP_W, CROP_H, fill=False,
                           ec="#ff3b30", lw=2.0))
    ax.set_title(f"原图 {W}×{H}（红框为裁片）", fontsize=10.5, pad=5)
    ax.axis("off")

    # 左下：图例
    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off")
    ax.text(0.0, 1.0,
            "上排　原始响应\n"
            "　　　黑 = 负响应\n"
            "　　　中灰 = 零响应\n"
            "　　　白 = 正响应\n\n"
            "下排　逐通道 min-max\n"
            "　　　归一到 [0, 1]\n"
            "　　　（融合器实际输入）",
            va="top", ha="left", fontsize=8.5, linespacing=1.5)

    for i, r in enumerate(recs):
        rng = max(float(np.percentile(r["raw"].abs().cpu().numpy(), 99.5)), 1e-6)
        # 符号保留的幂次拉伸，否则极值把 99% 的弱响应压成一片中灰
        disp = (torch.sign(r["raw"]) *
                (r["raw"].abs() / rng).clamp(0, 1).pow(GAMMA)).cpu().numpy()

        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(disp, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(r["name"], fontsize=9.5, pad=5)
        ax.axis("off")
        ax.text(0.03, 0.035, matrix_text(r["k"]), transform=ax.transAxes,
                fontsize=6.8, family="monospace", va="bottom", ha="left", bbox=box)

        ax = fig.add_subplot(gs[1, i + 1])
        ax.imshow(r["norm"].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"std {r['raw'].std():.3f} → 归一后 {r['norm'].std():.3f}\n"
                     f"原始零响应 {r['zero_ratio']:.1%}",
                     fontsize=7.5, pad=5, color="#333333", linespacing=1.4)
        ax.axis("off")

    fig.suptitle("单核响应集合：7 个 3×3 核各自抽出了什么"
                 "（同一裁片，上排原始响应 / 下排归一后）", fontsize=12.5, y=0.975)
    fig.text(0.5, 0.018,
             f"上排为带符号的原始响应，幅度按 γ={GAMMA} 做幂次拉伸以便观察弱响应（黑=负、白=正、中灰=0）；"
             "下排为 min-max 归一到 [0,1] 的结果，即融合器实际吃到的输入",
             ha="center", fontsize=8.5, color="#555555")

    out = ROOT / "repro_out" / "kernel_gallery.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"\n[图] {out}")


if __name__ == "__main__":
    main()
