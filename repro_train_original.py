"""复现实测：Trainer.train_original 的 loss 曲线 / 收敛核 / 标签极性稳定性

设计原则：随机数消费顺序与 Trainer.train_original 逐行对齐
  seed → linear_self_score(W1) → linear(W2, b2) → linear_self_dim(伪标签) → 10000 步训练
这样 seed=0 的复现结果应当与未改动的原函数完全一致（用于校验本脚本本身没问题）。

用法:
    python repro_train_original.py            # 默认 3 个种子
    python repro_train_original.py --seeds 1
输出:
    repro_out/repro_result.json, repro_out/loss_curve.png, repro_out/kernel_compare.png
"""

import sys
import json
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from image_handle.image_handle import Image_Handle, Image_Kind      # noqa: E402
from lib.DefaultConst.DefaultConst import DefaultConst              # noqa: E402
from lib.UseMath.UseMath import Use_Math                            # noqa: E402
from lib.Trainer.Trainer import Trainer                             # noqa: E402
from debug_system.debug_system import Debug_System                  # noqa: E402

Debug_System.debug_enable = False        # 关掉每步 print（原实现会打 10000 行）

PATCH = 4
STEPS = 10000
LR = 1.0                                 # = DEFAULT_FRONT_DISTANCE
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TARGET = DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4.flatten()          # [16]
MODEL_KERNEL = DefaultConst.MODEL_ORIGINAL_KERNEL_SOBEL_X.flatten() # [16] 已落盘的收敛核
RECORD_STEPS = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500,
                1000, 2000, 3000, 5000, 7000, 9000, 9999]


def load_tokens():
    """读图 → 4×4 非重叠切块 → [N, 16]，切法与 Trainer 第 25–43 行一致"""
    img = Image_Handle.load_training_gray_image("train_image.png", DEVICE, Image_Kind.Gray)
    rearr = img.unfold(0, PATCH, PATCH).unfold(1, PATCH, PATCH)
    flat = rearr.flatten(2)
    h, w = flat.shape[0], flat.shape[1]
    return flat.reshape(h * w, PATCH * PATCH), img, (h, w)


def cos_sim(a, b):
    a = a.detach().flatten().double().cpu()
    b = b.detach().flatten().double().cpu()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def run_once(tokens, seed):
    """逐行对齐 Trainer.train_original，只在循环里加了记录"""
    torch.manual_seed(seed)
    first = Use_Math.linear_self_score(tokens, PATCH, PATCH)      # W1 = randn(16,1)
    W1 = first[1]
    second = Use_Math.linear(first[0], 1, 2)                      # W2 = randn(1,2), b=0
    W2 = second[1]

    # 伪标签（原实现第 59–66 行，W_cls 在这里随机初始化）
    standard_logits = Use_Math.linear_self_dim(
        tokens, DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4.reshape(PATCH * PATCH), 1, 2)
    label = Use_Math.generate_standard_label(
        Use_Math.generate_standard_pro(standard_logits))
    label_pos = float(label.float().mean().item())

    losses, norms, cosines, accs = [], [], [], []
    init_loss = None
    t0 = time.perf_counter()
    for step in range(STEPS):
        logits = Use_Math.linear_self_score_kernel_flatten(tokens, W1)
        logits = Use_Math.linear_self(logits, W2)
        loss = Use_Math.loss_cal(logits, label)
        if step == 0:
            init_loss = float(loss.item())

        g1, g2 = torch.autograd.grad(loss, inputs=[W1, W2])
        with torch.no_grad():
            W1 -= g1 * LR
            W2 -= g2 * LR

        if step in RECORD_STEPS:
            with torch.no_grad():
                losses.append([step, float(loss.item())])
                norms.append([step, float(W1.norm().item())])
                cosines.append([step, cos_sim(W1, TARGET)])
                accs.append([step, float((logits.argmax(dim=1) == label).float().mean().item())])
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        final_logits = Use_Math.linear_self(
            Use_Math.linear_self_score_kernel_flatten(tokens, W1), W2)
        final_acc = float((final_logits.argmax(dim=1) == label).float().mean().item())
        final_loss = float(Use_Math.loss_cal(final_logits, label).item())
        kernel = W1.detach().flatten().cpu()
        w2 = W2.detach().flatten().cpu()

    return {
        "seed": seed,
        "label_pos_ratio": round(label_pos, 4),
        "init_loss": round(init_loss, 4),
        "elapsed_sec": round(elapsed, 2),
        "kernel": [round(v, 4) for v in kernel.tolist()],
        "w2": [round(v, 4) for v in w2.tolist()],
        "kernel_norm": round(float(kernel.norm()), 4),
        "final_loss": round(final_loss, 6),
        "final_acc": round(final_acc, 4),
        "cos_target": round(cos_sim(kernel, TARGET), 4),
        "cos_recorded": round(cos_sim(kernel, MODEL_KERNEL), 4),
        "curve": {"loss": losses, "norm": norms, "cos": cosines, "acc": accs},
    }


def ratio_table(kernel):
    """收敛核 / 目标核 的逐项比值（按极性对齐后）"""
    k = torch.tensor(kernel)
    tgt_vec = TARGET.cpu()
    if cos_sim(k, tgt_vec) < 0:
        k = -k
    rows = []
    for i in range(4):
        for j in range(4):
            idx = i * 4 + j
            tgt = float(tgt_vec[idx].item())
            val = float(k[idx])
            rows.append({
                "row": i + 1, "col": j + 1, "train": round(val, 4), "target": tgt,
                "ratio": round(val / tgt, 3) if tgt != 0 else None,
            })
    nz = [r["ratio"] for r in rows if r["ratio"] is not None]
    mean = sum(nz) / len(nz)
    variance = sum((v - mean) ** 2 for v in nz) / len(nz)
    return rows, round(mean, 3), round(variance ** 0.5, 3)


def plot(runs, out_path, n_tokens):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception as exc:                      # noqa: BLE001
        print(f"[跳过绘图] matplotlib 不可用: {exc}")
        return
    cjk = None
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            cjk = name
            break
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 8), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_norm = fig.add_subplot(gs[1, 0])
    ax_cos = fig.add_subplot(gs[1, 1])

    for run in runs:
        tag = f"seed={run['seed']}"
        loss = run["curve"]["loss"]
        norm = run["curve"]["norm"]
        cos = run["curve"]["cos"]
        # step 0 不能进 log 轴，单独用散点标在 x=1
        ax_loss.semilogx([p[0] for p in loss][1:], [p[1] for p in loss][1:],
                         marker="o", ms=3, lw=1, label=tag)
        ax_loss.scatter([1], [run["init_loss"]], s=26, zorder=5)
        ax_zoom.plot([p[0] for p in loss], [p[1] for p in loss],
                     marker="o", ms=4, lw=1, label=tag)
        ax_norm.plot([p[0] for p in norm], [p[1] for p in norm],
                     marker="s", ms=3, lw=1, label=tag)
        ax_cos.plot([p[0] for p in cos], [p[1] for p in cos],
                    marker="^", ms=3, lw=1, label=tag)

    ax_loss.set_title("cross entropy (log step; dot = step 0 / init)")
    ax_loss.set_xlabel("step"); ax_loss.set_ylabel("cross entropy")
    ax_loss.set_xlim(1, STEPS)
    ax_loss.axhline(0.019, ls="--", lw=0.8, color="gray")
    ax_loss.text(300, 0.075, "plateau ~0.019", fontsize=8, color="dimgray")

    ax_zoom.set_title("cross entropy, first 300 steps (init loss varies)")
    ax_zoom.set_xlabel("step"); ax_zoom.set_ylabel("cross entropy")
    ax_zoom.set_xlim(-5, 300)
    peak = max(runs, key=lambda r: r["init_loss"])
    ax_zoom.annotate(f"seed={peak['seed']}: init {peak['init_loss']:.2f}",
                     xy=(0, peak["init_loss"]), xytext=(60, peak["init_loss"] * 0.75),
                     fontsize=8, color="dimgray",
                     arrowprops=dict(arrowstyle="->", lw=0.7, color="dimgray"))

    ax_norm.set_title("||W1|| (scale drift: log-like growth)")
    ax_norm.set_xlabel("step"); ax_norm.set_ylabel("L2 norm")

    ax_cos.set_title("cos(W1, Sobel-X 4x4), first 1500 steps")
    ax_cos.set_xlabel("step"); ax_cos.set_ylabel("cosine")
    ax_cos.set_xlim(-5, 1500)
    ax_cos.set_ylim(-1.15, 1.15)
    for y in (-1.0, 0.0, 1.0):
        ax_cos.axhline(y, ls="--", lw=0.8, color="gray")

    for ax in (ax_loss, ax_zoom, ax_norm, ax_cos):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Trainer.train_original measured: 4x4 patch / {n_tokens} tokens"
        f" / lr={LR} / full-batch SGD / {STEPS} steps")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)

    # 核对比三面板（极性对齐后），色条单独一个轴，避免压住数字
    fig2 = plt.figure(figsize=(14, 4.6), layout="constrained")
    gs2 = fig2.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.07])
    axes_k = [fig2.add_subplot(gs2[0, i]) for i in range(3)]
    cax = fig2.add_subplot(gs2[0, 3])

    run = runs[0]
    kernel = torch.tensor(run["kernel"]).reshape(4, 4).numpy()
    target = TARGET.reshape(4, 4).cpu().numpy()
    scale = abs(run["ratio_mean"])
    if run["cos_target"] < 0:
        kernel = -kernel
    panels = ((axes_k[0], kernel, f"trained W1 (seed={run['seed']})"),
              (axes_k[1], target * scale, f"target kernel × {scale:.2f}"),
              (axes_k[2], kernel - target * scale, "difference"))
    vmax = max(float(abs(kernel).max()), float(abs(target * scale).max()))
    im = None
    for ax, data, title in panels:
        im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=10)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    if im is not None:
        fig2.colorbar(im, cax=cax)
    fig2.savefig(out_path.with_name("kernel_compare.png"), dpi=160)
    print(f"[绘图] {out_path} / {out_path.with_name('kernel_compare.png')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--plot-only", action="store_true",
                        help="不训练，只用 repro_out/repro_result.json 重绘两张图")
    args = parser.parse_args()

    if args.plot_only:
        out_dir = ROOT / "repro_out"
        payload = json.loads((out_dir / "repro_result.json").read_text(encoding="utf-8"))
        plot(payload["runs"], out_dir / "loss_curve.png", payload["config"]["N"])
        return

    print(f"device = {DEVICE}, patch = {PATCH}, steps = {STEPS}, lr = {LR}")
    if torch.cuda.is_available():
        print(f"gpu = {torch.cuda.get_device_name(0)}, torch = {torch.__version__}")
    tokens, img, grid = load_tokens()
    n = tokens.shape[0]
    print(f"image = {tuple(img.shape)} (H, W), patch grid = {grid}, N = {n}")

    runs = []
    for seed in range(args.seeds):
        run = run_once(tokens, seed)
        rows, mean, std = ratio_table(run["kernel"])
        run["ratio_rows"] = rows
        run["ratio_mean"] = mean
        run["ratio_std"] = std
        runs.append(run)
        print(f"[seed={seed}] pos={run['label_pos_ratio']:.4f} | init_loss={run['init_loss']:.4f} "
              f"| loss={run['final_loss']:.4f} | acc={run['final_acc']:.4f} "
              f"| cos(target)={run['cos_target']:+.4f} | cos(recorded)={run['cos_recorded']:+.4f} "
              f"| ||W1||={run['kernel_norm']} | ratio={mean}+-{std} | {run['elapsed_sec']}s")

    # 未修改的 Trainer.train_original 对照（同 seed=0，用于校验复现是否逐位一致）
    torch.manual_seed(0)
    t0 = time.perf_counter()
    ref_kernel = Trainer.train_original(img)
    ref_elapsed = time.perf_counter() - t0
    ref = {
        "kernel": [round(v, 4) for v in ref_kernel.flatten().cpu().tolist()],
        "cos_replica": round(cos_sim(ref_kernel.flatten(),
                                     torch.tensor(runs[0]["kernel"])), 4),
        "cos_target": round(cos_sim(ref_kernel.flatten(), TARGET), 4),
        "norm": round(float(ref_kernel.norm()), 4),
        "elapsed_sec": round(ref_elapsed, 2),
    }
    print(f"[Trainer original] cos(replica)={ref['cos_replica']:+.4f} | cos(target)={ref['cos_target']:+.4f} "
          f"| ||W1||={ref['norm']} | {ref['elapsed_sec']}s")

    out_dir = ROOT / "repro_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "patch": PATCH, "steps": STEPS, "lr": LR, "N": n,
            "image_hw": list(img.shape), "grid": list(grid),
            "device": str(DEVICE),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        },
        "target_kernel": [float(v) for v in TARGET.tolist()],
        "model_kernel_recorded": [round(float(v), 4) for v in MODEL_KERNEL.tolist()],
        "runs": runs,
        "trainer_reference": ref,
    }
    (out_dir / "repro_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[result] {out_dir / 'repro_result.json'}")
    plot(runs, out_dir / "loss_curve.png", n)


if __name__ == "__main__":
    main()
