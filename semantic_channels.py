"""语义多通道实测：通道相关性 + 核×通道的响应会不会塌成常数

重点看一件事：位置图是线性梯度，零均值差分核卷它得到的是**常数**，
而末端的 min-max 是 (x-min)/(max-min)，常数会变成 0/0 -> NaN。

用法: python semantic_channels.py
输出: repro_out/semantic_channels.png + 控制台矩阵
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from channel_builder import NAMES, SHORT, build_semantic_stack, channel_corr  # noqa: E402
from image_handle.image_handle import Image_Handle, Image_Kind                  # noqa: E402
from lib.convolution.convolution import Convolution                            # noqa: E402
from lib.DefaultConst.DefaultConst import DefaultConst                         # noqa: E402
from debug_system.debug_system import Debug_System                             # noqa: E402

Debug_System.debug_enable = False
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"

KERNELS = [
    ("X", "Sobel-X", DefaultConst.DEFAULT_KERNEL_SOBEL_X),
    ("Y", "Sobel-Y", DefaultConst.DEFAULT_KERNEL_SOBEL_Y),
    ("L4", "Laplacian-4", DefaultConst.KERNEL_LAPLACIAN),
    ("G", "Gaussian", DefaultConst.KERNEL_GAUSSIAN_3x3),
    ("A", "All-ones", DefaultConst.DEFAULT_KERNEL_ALL),
]


def main():
    gray = Image_Handle.load_training_gray_image("train_image.png", DEV, Image_Kind.Gray)
    stack = build_semantic_stack(gray)
    H, W, C = stack.shape
    print(f"semantic stack = {tuple(stack.shape)}  ->  {', '.join(NAMES)}\n")

    ## 1) 通道间相关性
    corr = channel_corr(stack)
    print("通道相关系数矩阵：")
    print("        " + "".join(f"{s:>8s}" for s in SHORT))
    for i, s in enumerate(SHORT):
        print(f"{s:>6s}  " + "".join(f"{corr[i, j]:8.3f}" for j in range(C)))
    off = corr[~torch.eye(C, dtype=torch.bool)]
    print(f"非对角平均 |corr| = {off.abs().mean():.3f}\n")

    ## 2) 每个通道的原始统计
    print("各通道统计：")
    for i, n in enumerate(NAMES):
        ch = stack[..., i]
        print(f"  {n:6s} min={ch.min():.3f} max={ch.max():.3f} std={ch.std():.4f}")

    ## 3) 核 × 通道：响应会不会塌成常数（→ 末端 0/0）
    print("\n响应 std（行=核，列=通道）：")
    print("        " + "".join(f"{s:>10s}" for s in SHORT))
    bad = []
    for k_short, k_name, k in KERNELS:
        row = []
        for i in range(C):
            r = Convolution.get_convolution_layer_one(stack[..., i], kernel=k)
            row.append(r.std().item())
            if r.std().item() < 1e-6:
                bad.append((k_short, SHORT[i]))
        print(f"{k_short:>6s}  " + "".join(f"{v:10.4f}" for v in row))

    if bad:
        print("\n以下组合卷出来是常数，末端 min-max 会变成 0/0：")
        for k_short, c_short in bad:
            print(f"  {k_short} × {c_short}")

    ## 位置图 + 差分核：内部恒为常数，信息全在边界
    print("\n位置图配差分核，内部还剩多少信息（去掉最外 2 像素）：")
    for k_short, k_name, k in KERNELS[:2]:                 # X / Y
        for ci, cn in [(2, "位置X图"), (3, "位置Y图")]:
            r = Convolution.get_convolution_layer_one(stack[..., ci], kernel=k)
            n = Convolution.get_convolution_layer_one_normalization(stack[..., ci], kernel=k)
            inner = r[2:-2, 2:-2]
            inner_n = n[2:-2, 2:-2]
            print(f"  {k_short} × {cn}: 内部 std={inner.std():.2e}  "
                  f"归一后内部均值={inner_n.mean():.4f}（0.5 即纯中灰）"
                  f"  边界占整个动态范围：{r.max() - r.min():.6f}")

    ## 4) 图：4 路原料 + 3 组权重
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    combos = [
        ("只给内容图\nw=1/0/0/0", [1.0, 0.0, 0.0, 0.0],
         [DefaultConst.DEFAULT_KERNEL_SOBEL_X, DefaultConst.KERNEL_GAUSSIAN_3x3,
          DefaultConst.KERNEL_GAUSSIAN_3x3, DefaultConst.KERNEL_GAUSSIAN_3x3]),
        ("只给位置图\nw=0/0/0.5/0.5", [0.0, 0.0, 0.5, 0.5],
         [DefaultConst.DEFAULT_KERNEL_SOBEL_X, DefaultConst.KERNEL_GAUSSIAN_3x3,
          DefaultConst.KERNEL_GAUSSIAN_3x3, DefaultConst.KERNEL_GAUSSIAN_3x3]),
        ("内容 + 位置\nw=0.6/0/0.2/0.2", [0.6, 0.0, 0.2, 0.2],
         [DefaultConst.DEFAULT_KERNEL_SOBEL_X, DefaultConst.KERNEL_GAUSSIAN_3x3,
          DefaultConst.KERNEL_GAUSSIAN_3x3, DefaultConst.KERNEL_GAUSSIAN_3x3]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.6))
    for i in range(4):
        axes[0, i].imshow(stack[..., i].cpu().numpy(), cmap="gray")
        axes[0, i].set_title(NAMES[i], fontsize=11)
        axes[0, i].axis("off")
    for ax, (label, w, ks) in zip(axes[1], combos):
        fused = Convolution.get_convolution_multi_channel_grey(
            stack, kernels=torch.stack(ks), weights=torch.tensor(w, device=DEV))
        ax.imshow(torch.nan_to_num(fused).cpu().numpy(), cmap="gray")
        ax.set_title("融合：" + label, fontsize=10)
        ax.axis("off")
    axes[1, 3].axis("off")
    axes[1, 3].text(0.02, 0.9,
                    "上排：4 路输入\n"
                    "  内容图（原亮度）\n"
                    "  边缘幅值图（信息图）\n"
                    "  位置X / 位置Y（线性 0~1）\n\n"
                    "下排：同一组核，只改权重\n"
                    "  主导通道一换，融合结果\n"
                    "  从\"边缘\"变成\"位置坡面\"",
                    va="top", fontsize=9.5, linespacing=1.5)

    fig.suptitle("语义多通道：4 路不同类型信号 + 权重切换后的融合结果", fontsize=13)
    fig.tight_layout()
    out = ROOT / "repro_out" / "semantic_channels.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"\n[图] {out}")


if __name__ == "__main__":
    main()
