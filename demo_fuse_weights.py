"""演示 get_convolution_multi_channel_grey 里 weights 到底干了什么

用途：给文章提供"手调权重 → 融合结果"的可引用数字与图。
不训练、不修改原函数，全部调用仓库原实现。

用法: python demo_fuse_weights.py
输出: fusion_demo.png + 控制台数据
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from image_handle.image_handle import Image_Handle, Image_Kind   # noqa: E402
from lib.convolution.convolution import Convolution              # noqa: E402
from lib.DefaultConst.DefaultConst import DefaultConst           # noqa: E402
from lib.UseMath.UseMath import Use_Math                         # noqa: E402
from debug_system.debug_system import Debug_System               # noqa: E402

Debug_System.debug_enable = False

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
KERNELS = torch.stack([
    DefaultConst.DEFAULT_KERNEL_SOBEL_X,
    DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
    DefaultConst.KERNEL_GAUSSIAN_3x3,
    DefaultConst.DEFAULT_KERNEL_ALL,
])
NAMES = ["Sobel_X", "Sobel_Y", "Gaussian", "All-ones"]


def fuse(img, w):
    return Convolution.get_convolution_multi_channel_grey(
        img, kernels=KERNELS, weights=torch.tensor(w).float().to(DEV))


def corr(a, b):
    a = a.flatten().double() - a.double().mean()
    b = b.flatten().double() - b.double().mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def main():
    img = Image_Handle.load_training_gray_image("train_image.png", DEV, Image_Kind.RGBNormal)
    C = img.shape[2]
    print(f"image = {tuple(img.shape)}  (RGBA, 每个通道当一路信号)")
    print(f"kernels = {tuple(KERNELS.shape)}\n")

    # 每路通道单独归一后的样子（这就是"融合的原料"）
    # 注意：必须走和 fuse() 内部完全相同的调用，否则 padding 层数会不一致
    normed = []
    for c in range(C):
        normed.append(Convolution.get_convolution_layer_one_normalization(img[..., c], KERNELS[c]))
    print("各通道归一图统计：")
    for n, m in zip(NAMES, normed):
        print(f"  {n:10s} mean={m.mean():.4f} std={m.std():.4f}")

    print("\n[1] 权重只有相对意义：整体缩放")
    a = fuse(img, [0.3, 0.7, 1.0, 1.0])
    b = fuse(img, [3.0, 7.0, 10.0, 10.0])
    c = fuse(img, [0.03, 0.07, 0.1, 0.1])
    print(f"  w=(0.3,0.7,1,1) vs w=(3,7,10,10) 最大差 = {(a-b).abs().max():.2e}")
    print(f"  w=(0.3,0.7,1,1) vs w=(0.03,0.07,0.1,0.1) 最大差 = {(a-c).abs().max():.2e}")

    print("\n[2] 权重是混合比例：单通道独占 vs 对半混")
    only = {}
    for i, n in enumerate(NAMES):
        w = [0.0] * C
        w[i] = 1.0
        only[n] = fuse(img, w)
    half = fuse(img, [0.5, 0.5, 0.0, 0.0])
    print(f"  w=(0.5,0.5,0,0) 与 Sobel_X 归一图的相关系数 = {corr(half, normed[0]):+.4f}")
    print(f"  w=(0.5,0.5,0,0) 与 Sobel_Y 归一图的相关系数 = {corr(half, normed[1]):+.4f}")
    mid = 0.5 * normed[0] + 0.5 * normed[1]
    print(f"  与 0.5*normX + 0.5*normY 的相关系数 = {corr(half, mid):+.4f}")

    print("\n[3] Σw=1 时，融合结果 ≈ 各归一图的凸组合（仅差一个仿射重标定）")
    for w in ([1.0, 0, 0, 0], [0.5, 0.5, 0, 0], [0.7, 0.2, 0.1, 0],
              [0.25, 0.25, 0.25, 0.25]):
        f = fuse(img, w)
        mix = sum(wi * m for wi, m in zip(w, normed))
        # 拟合 f ≈ k*mix + b，报告最大残差
        mx, fm = mix.flatten().double(), f.flatten().double()
        A = torch.stack([mx, torch.ones_like(mx)], dim=1)
        sol = torch.linalg.lstsq(A, fm).solution
        resid = (A @ sol - fm).abs().max().item()
        print(f"  w={w}  拟合 k={sol[0]:.4f} b={sol[1]:+.4f}  最大残差={resid:.2e}")

    print("\n[4] 换权重 → 结果实际变化多大（相邻权重步进的差）")
    seq = [[1, 0, 0, 0], [0.75, 0.25, 0, 0], [0.5, 0.5, 0, 0],
           [0.25, 0.75, 0, 0], [0, 1, 0, 0]]
    outs = [fuse(img, w) for w in seq]
    for i in range(len(seq) - 1):
        d = (outs[i + 1] - outs[i]).abs().mean().item()
        print(f"  {seq[i]} -> {seq[i+1]}  平均绝对变化 = {d:.4f}")

    print("\n[5] 默认权重 (0.3,0.7,1.0,1.0) 的融合图主要由谁决定")
    default = fuse(img, [0.3, 0.7, 1.0, 1.0])
    for n, m in zip(NAMES, normed):
        print(f"  与 {n:10s} 归一图的相关系数 = {corr(default, m):+.4f}")
    no_gauss = fuse(img, [0.3, 0.7, 0.0, 1.0])
    print(f"  把 Gaussian 权重从 1.0 压到 0，输出变化 = {(default-no_gauss).abs().mean():.4f}")
    no_all = fuse(img, [0.3, 0.7, 1.0, 0.0])
    print(f"  把 All-ones 权重从 1.0 压到 0，输出变化 = {(default-no_all).abs().mean():.4f}")

    # ---------- 出图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:                                   # noqa: BLE001
        print(f"[跳过绘图] {exc}")
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(4):
        axes[0, i].imshow(normed[i].cpu().numpy(), cmap="gray")
        axes[0, i].set_title(f"channel {i}: {NAMES[i]}\n(normalized)", fontsize=10)
        axes[0, i].axis("off")
    blends = [
        ([1, 0, 0, 0], "w=(1,0,0,0)\nonly Sobel_X"),
        ([0.5, 0.5, 0, 0], "w=(0.5,0.5,0,0)\nSobel_X + Sobel_Y"),
        ([0.7, 0.2, 0.1, 0], "w=(0.7,0.2,0.1,0)\nweighted mix"),
        ([0.25, 0.25, 0.25, 0.25], "w=(0.25,0.25,0.25,0.25)\nequal mix"),
    ]
    for i, (w, label) in enumerate(blends):
        axes[1, i].imshow(fuse(img, w).cpu().numpy(), cmap="gray")
        axes[1, i].set_title(label, fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("get_convolution_multi_channel_grey: what manual weights actually do")
    fig.tight_layout()
    out = ROOT / "repro_out" / "fusion_demo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n[图] {out}")


if __name__ == "__main__":
    main()
