"""随机跑一批多通道融合数据集

固定 4 个输入通道（train_image.png 是 RGBA，正好 4 路），每次随机做两件事：
  1. 给每一路独立抽一个核（7 个 3x3 核里抽，允许重复）
  2. 抽一组融合权重

权重只采"比例"（Dirichlet，和为 1）：函数末尾有一次整体 min-max，
权重的绝对量级对输出没有影响（已实测：×10 输出差 1.79e-07），
所以采绝对量只会造出一堆等价样本。

用法:
  python dataset_fusion.py                      # 128 张，默认参数
  python dataset_fusion.py --n 32 --scale 0.5   # 少量试跑
输出:
  dataset/fusion_random/*.jpg      融合结果
  dataset/fusion_random/manifest.json  每张的核组合 + 权重 + 统计
  dataset/fusion_random/README.md      生成参数与口径说明
  dataset/fusion_random/contact_sheet.png  前 16 张的拼版预览
"""

import argparse
import json
import random
from pathlib import Path

import sys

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

## 核池：短名用于文件名与拼版标签
KERNEL_POOL = [
    ("X", "Sobel-X", DefaultConst.DEFAULT_KERNEL_SOBEL_X),
    ("Y", "Sobel-Y", DefaultConst.DEFAULT_KERNEL_SOBEL_Y),
    ("L4", "Laplacian-4", DefaultConst.KERNEL_LAPLACIAN),
    ("L8", "Laplacian-8", DefaultConst.KERNEL_LAPLACIAN_8),
    ("G", "Gaussian-3x3", DefaultConst.KERNEL_GAUSSIAN_3x3),
    ("S", "Sharpen", DefaultConst.KERNEL_SHARPEN),
    ("A", "All-ones", DefaultConst.DEFAULT_KERNEL_ALL),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=128, help="样本数")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--scale", type=float, default=0.5, help="输出缩放，1.0 为原尺寸")
    p.add_argument("--alpha", type=str, default="0.3,1.0,3.0",
                   help="Dirichlet alpha 候选，控制稀疏/均衡的比例")
    p.add_argument("--stack", choices=["rgba", "semantic"], default="rgba",
                   help="rgba=原图通道；semantic=内容/边缘/位置X/位置Y 四路不同类信号")
    p.add_argument("--channels", type=int, default=4,
                   help="取前几个通道：4=RGBA（原样），3=只取 RGB；semantic 下按语义顺序取")
    p.add_argument("--reject-mid", type=float, default=0.10,
                   help="落在 (0.1,0.9) 的像素占比低于此值则重采（防极值压死）")
    p.add_argument("--reject-std", type=float, default=0.02,
                   help="输出 std 低于此值则重采（防整张压平）")
    p.add_argument("--tries", type=int, default=20, help="单样本最多重采次数")
    p.add_argument("--jpg-quality", type=int, default=92)
    p.add_argument("--sheet", type=int, default=16, help="拼版预览张数")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


def mid_fraction(x):
    return ((x > 0.1) & (x < 0.9)).float().mean().item()


def main():
    args = parse_args()
    out_dir = ROOT / (args.out or f"dataset/fusion_random_{args.stack}_c{args.channels}")
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):          # 清掉上一次的产物，避免新旧混在一起
        old.unlink()

    rng = random.Random(args.seed)
    alphas = [float(a) for a in args.alpha.split(",")]

    if args.stack == "semantic":
        from channel_builder import NAMES, build_semantic_stack, channel_corr
        gray = Image_Handle.load_training_gray_image("train_image.png", DEV, Image_Kind.Gray)
        stack = build_semantic_stack(gray)
        H, W, C_all = stack.shape
        C = min(args.channels, C_all)
        img = stack[..., :C]
        names = NAMES[:C]
        print(f"{H}x{W}，语义通道：{', '.join(names)}")
        corr = channel_corr(img)
        off = corr[~torch.eye(C, dtype=torch.bool)]
        print(f"通道非对角平均 |corr| = {off.abs().mean():.3f}")
    else:
        full = Image_Handle.load_training_gray_image("train_image.png", DEV, Image_Kind.RGBNormal)
        H, W, C_all = full.shape
        C = min(args.channels, C_all)
        img = full[..., :C]
        names = [f"ch{i}" for i in range(C)]
        print(f"{H}x{W}x{C_all} -> 使用前 {C} 路")
        for c in range(C_all):
            ch = full[..., c]
            flag = "  <-- 恒定，无信息" if ch.std() < 1e-3 else ""
            print(f"  ch{c}: mean={ch.mean():.4f} std={ch.std():.5f}{flag}")

    print(f"{args.n} samples, scale={args.scale}, seed={args.seed}\n")

    from PIL import Image as PILImage

    manifest = []
    previews = []
    rejected = 0

    for i in range(args.n):
        best = None
        for _ in range(args.tries):
            ## 每一路独立抽核（允许重复）
            picks = [rng.randrange(len(KERNEL_POOL)) for _ in range(C)]
            kernels = torch.stack([KERNEL_POOL[j][2] for j in picks])
            ## 权重只采比例：和为 1
            alpha = alphas[rng.randrange(len(alphas))]
            weights = torch.distributions.Dirichlet(
                torch.full((C,), alpha)).sample().to(DEV)

            fused = Convolution.get_convolution_multi_channel_grey(
                img, kernels=kernels, weights=weights)
            best = (picks, alpha, weights, fused)
            if (mid_fraction(fused) >= args.reject_mid
                    and fused.std().item() >= args.reject_std):
                break
            rejected += 1
        picks, alpha, weights, fused = best

        ## 降采样后存图
        if args.scale != 1.0:
            h = int(round(H * args.scale / 2)) * 2
            wdt = int(round(W * args.scale / 2)) * 2
            small = F.interpolate(fused[None, None], size=(h, wdt),
                                  mode="bilinear", align_corners=False)[0, 0]
        else:
            small = fused
        arr = (small.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

        name = (f"{i:04d}_" + "".join(KERNEL_POOL[j][0] + "-" for j in picks).rstrip("-")
                + ".jpg")
        PILImage.fromarray(arr).save(img_dir / name, quality=args.jpg_quality)

        rec = dict(
            index=i,
            file=f"images/{name}",
            kernels=[KERNEL_POOL[j][1] for j in picks],
            kernel_short=[KERNEL_POOL[j][0] for j in picks],
            weights=[round(float(v), 4) for v in weights.cpu()],
            dirichlet_alpha=alpha,
            mid_fraction=round(mid_fraction(fused), 4),
            out_std=round(fused.std().item(), 4),
            shape=[int(small.shape[0]), int(small.shape[1])],
        )
        manifest.append(rec)
        if i < args.sheet:
            previews.append((arr, rec))

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    ## 拼版预览
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        m = len(previews)
        cols = 4
        rows = (m + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.55))
        axes = axes.ravel() if rows * cols > 1 else [axes]
        for ax in axes:
            ax.axis("off")
        for ax, (arr, rec) in zip(axes, previews):
            ax.imshow(arr, cmap="gray")
            ax.set_title("核 " + "/".join(rec["kernel_short"]) + "　α=" + str(rec["dirichlet_alpha"])
                         + "\nw " + "/".join(f"{v:.2f}" for v in rec["weights"]),
                         fontsize=8, pad=3)
        fig.suptitle(f"随机融合数据集预览（前 {m} / {args.n} 张，{C} 路随机构核 + 随机比例权重）",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "contact_sheet.png", dpi=150,
                    bbox_inches="tight", facecolor="white")
        print(f"[拼版] {out_dir / 'contact_sheet.png'}")
    except Exception as exc:                                   # noqa: BLE001
        print(f"[跳过拼版] {exc}")

    ## README
    if args.stack == "semantic":
        channel_note = (
            "本集用的是**语义通道**，不是 RGBA：\n\n"
            "- 通道 0 内容图（原亮度）\n"
            "- 通道 1 边缘幅值图（Sobel 两方向合成的模长）\n"
            "- 通道 2 位置 X 图（列坐标线性 0~1）\n"
            "- 通道 3 位置 Y 图（行坐标线性 0~1）\n\n"
            "四路是不同种类的信号，实测非对角平均 |corr| 约 0.09；\n"
            "对比 RGBA 那版的三路 RGB 相关系数 0.88~0.95、第 4 路 alpha 恒为 1.0。\n\n"
            "注意：位置图配差分核（Sobel / Laplacian）时内部恒为常数，\n"
            "响应几乎全部来自 padding 边界，归一后内部是一片纯灰。\n"
            "位置图更适配平滑核（高斯 / 均值）。"
        )
    else:
        channel_note = (
            "`train_image.png` 是 RGBA，**第 4 路是 alpha，恒等于 1.0（std=0）**。\n"
            "也就是说 4 路里只有 3 路有信号，第 4 路喂任何核都只得到常数\n"
            "（经过末尾 min-max 后变成纯噪声）。三路 RGB 的相关系数 0.88~0.95，\n"
            "本质是同一张近灰度截图。\n\n"
            "- 默认 `--channels 4`：忠于原代码的 4 路断言，但其中一路是空通道\n"
            "- 想要 3 路全有信号：`--channels 3`（只取 RGB，核数随之变 3，断言仍成立）\n"
            "- 真要看通道差异：`--stack semantic`（内容/边缘/位置 X/位置 Y）"
        )

    (out_dir / "README.md").write_text(f"""# 随机融合数据集（{C} 路 / {args.stack}）

由 `dataset_fusion.py` 生成，同 seed 可复现。

## 生成参数

- 底图：`train_image.png`，{H}×{W}
- 通道来源：**{args.stack}**（{', '.join(names)}）
- 样本数：{args.n}　seed：{args.seed}　输出缩放：{args.scale}
- 每路核：从 7 个 3×3 核独立抽取，**允许重复**
  短名：X=Sobel-X, Y=Sobel-Y, L4=Laplacian-4, L8=Laplacian-8,
  G=Gaussian-3x3, S=Sharpen, A=All-ones
- 权重：Dirichlet(α,…,α)，α ∈ {alphas}，**和为 1**
- 剔除重采：以下任一条件命中则重采，共重采 {rejected} 次
  1) 输出落在 (0.1,0.9) 的像素占比 < {args.reject_mid}（极值把画面压死）
  2) 输出 std < {args.reject_std}（整张被压平成一色）
- 存图：jpg q={args.jpg_quality}，长边约 {int(W * args.scale)} px

## 为什么权重只采比例

`get_convolution_multi_channel_grey` 末尾有一次整体 min-max，
权重整体乘任何正数，输出逐位相同（实测 ×10 差 1.79e-07）。
所以采绝对量级只会造出等价样本，这里固定和为 1，只让比例变化。

α=0.3 偏稀疏（常有一路独大），α=3.0 偏均衡（各路接近等权）。

## 通道说明（重要）

{channel_note}

## 目录

- `images/`　{args.n} 张融合结果
- `manifest.json`　每张的核组合、权重、α、mid_fraction、out_std、尺寸
- `contact_sheet.png`　前 {min(args.sheet, args.n)} 张的拼版预览
""", encoding="utf-8")

    print(f"\n[完成] {args.n} 张 -> {img_dir}（重采 {rejected} 次）")
    print(f"[清单] {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
