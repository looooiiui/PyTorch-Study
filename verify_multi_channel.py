"""核对 convolution.py 多通道部分的实际行为（不是为了修，是为了把问题钉在数字上）

每个 check 打印实测结果与预期，方便直接把输出贴进文章。
用法: python verify_multi_channel.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lib.convolution.convolution import Convolution            # noqa: E402
from lib.DefaultConst.DefaultConst import DefaultConst          # noqa: E402
from lib.UseMath.UseMath import Use_Math                        # noqa: E402
from debug_system.debug_system import Debug_System              # noqa: E402

Debug_System.debug_enable = False

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def title(s):
    print("\n" + "=" * 72)
    print(s)
    print("=" * 72)


def make_image(c, h=12, w=10, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(h, w, c, generator=g).to(DEV)


title("CHECK 1  get_convolution_layer_one_multi_channel: 输出通道数与声明不符")
img4 = make_image(4)
kernels = torch.stack([torch.stack([
    DefaultConst.DEFAULT_KERNEL_SOBEL_X,
    DefaultConst.DEFAULT_KERNEL_SOBEL_X,
    DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
    DefaultConst.DEFAULT_KERNEL_ALL])])
print(f"image.shape   = {tuple(img4.shape)}")
print(f"kernels.shape = {tuple(kernels.shape)}   # (channel_out, ker_cha_in, kh, kw)")
out = Convolution.get_convolution_layer_one_multi_channel(img4, kernels)
ch_out, ch_in = kernels.shape[0], kernels.shape[1]
print(f"channel_out(声明) = {ch_out}, channel_in = {ch_in}")
print(f"out.shape    = {tuple(out.shape)}")
print(f"-> 输出通道数 = {out.shape[2]}，期望 channel_out = {ch_out}")
print(f"一致? {out.shape[2] == ch_out}")

title("CHECK 2  默认 kernels 只接受 4 通道，RGB(3 通道) 直接断言失败")
img3 = make_image(3)
try:
    Convolution.get_convolution_layer_one_multi_channel(img3, kernels)
    print("没有报错（与预期不符）")
except AssertionError as e:
    print(f"AssertionError: {e}")
    print(f"  image 3 通道 vs kernels 期望 {kernels.shape[1]} 通道")

title("CHECK 3  channel_out 变量被读出但从未使用")
import inspect  # noqa: E402
src = inspect.getsource(Convolution.get_convolution_layer_one_multi_channel)
uses = [l.strip() for l in src.splitlines() if "channel_out" in l]
print("channel_out 出现的所有行:")
for l in uses:
    print("   ", l)
print(f"-> 出现 {len(uses)} 次，均为解包/未参与运算；循环里用的是 kernels[0, channel]（硬编码 out=0）")

title("CHECK 3b  它是 depthwise（逐通道独立），不是真正的 C_in→C_out 互相关")
raw_each = []
for c in range(4):
    k = kernels[0, c] if c < 3 else DefaultConst.DEFAULT_KERNEL_ALL
    raw_each.append(Convolution.get_convolution_layer_one_normalization(img4[..., c], k))
depthwise = torch.stack(raw_each, dim=-1)
true_conv1out = torch.zeros(img4.shape[0], img4.shape[1], device=DEV)
for c in range(4):
    k = kernels[0, c] if c < 3 else DefaultConst.DEFAULT_KERNEL_ALL
    true_conv1out += Convolution.get_convolution_layer_one_normalization(img4[..., c], k)
true_conv1out = Use_Math.normalize_matrix_by_image(true_conv1out)
print(f"逐通道独立输出 (depthwise) shape = {tuple(depthwise.shape)}")
print(f"跨通道求和输出 (C_in->1)  shape = {tuple(true_conv1out.shape)}")
cur = Convolution.get_convolution_layer_one_multi_channel(img4, kernels)
print(f"get_convolution_layer_one_multi_channel 实测 shape = {tuple(cur.shape)}")
print(f"与 depthwise 一致? {torch.allclose(cur, depthwise, atol=1e-6)}")
print("-> 真正的多通道卷积要把 C_in 个通道的结果相加；这里只是逐通道过滤后塞回同序号")

title("CHECK 4  get_convolution_layer_one 用 4x4 核时输出尺寸漂移")
small = make_image(1, 8, 8)
for k, name in ((DefaultConst.DEFAULT_KERNEL_SOBEL_X, "3x3"),
                (DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4, "4x4")):
    r = Convolution.get_convolution_layer_one(small[..., 0], k)
    print(f"输入 {tuple(small[..., 0].shape)} + {name} 核 -> 输出 {tuple(r.shape)}")

title("CHECK 5a  同图案不同强度：逐通道归一后两通道变成同一个张量")
h, w = 8, 8
base = make_image(1, h, w, seed=7)[..., 0]
strong = base                       # 通道 A
weak = base * 0.1                   # 通道 B：同样的图案，强度只有 1/10
print(f"A 的响应范围 [{strong.min():.4f}, {strong.max():.4f}]  std={strong.std():.4f}")
print(f"B 的响应范围 [{weak.min():.4f}, {weak.max():.4f}]  std={weak.std():.4f}")
nA = Use_Math.normalize_matrix_by_image(strong)
nB = Use_Math.normalize_matrix_by_image(weak)
print(f"归一后 A 与 B 的最大差: {(nA - nB).abs().max():.3e}")
print(f"-> 归一后两通道完全相同? {torch.allclose(nA, nB, atol=1e-6)}")
wA, wB = 0.3, 0.7
fused = wA * nA + wB * nB
print(f"按 weights(0.3,0.7) 融合后，与只用 A(权重 1.0) 的最大差: {(fused - nA).abs().max():.3e}")
print("-> 通道强度差被归一吃掉，weights 对'谁更强'完全不起作用")

title("CHECK 5b  weights 的绝对量级无效（整体乘 10，输出不变）")
kernels3_for5 = torch.stack([DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                             DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
                             DefaultConst.KERNEL_GAUSSIAN_3x3])
img3b = make_image(3, seed=11)
w1 = torch.tensor([0.3, 0.7, 1.0]).float().to(DEV)
w10 = w1 * 10
o1 = Convolution.get_convolution_multi_channel_grey(img3b, kernels=kernels3_for5, weights=w1)
o10 = Convolution.get_convolution_multi_channel_grey(img3b, kernels=kernels3_for5, weights=w10)
print(f"weights={w1.tolist()}  -> 输出范围 [{o1.min():.4f}, {o1.max():.4f}]")
print(f"weights={w10.tolist()} -> 输出范围 [{o10.min():.4f}, {o10.max():.4f}]")
print(f"两者最大差: {(o1 - o10).abs().max():.3e}  -> 完全相同? {torch.allclose(o1, o10, atol=1e-6)}")
print("-> 函数末尾又做了一次 min-max 归一，weights 只剩'相对比例'，绝对量级被抹平")

title("CHECK 5c  不同图案时 weights 仍有效（说明它只是被降级为相对权重）")
img3c = make_image(3, seed=13)
oa = Convolution.get_convolution_multi_channel_grey(
    img3c, kernels=kernels3_for5, weights=torch.tensor([1.0, 0.0, 0.0]).float().to(DEV))
ob = Convolution.get_convolution_multi_channel_grey(
    img3c, kernels=kernels3_for5, weights=torch.tensor([0.0, 1.0, 0.0]).float().to(DEV))
print(f"只用通道0 与 只用通道1 的最大差: {(oa - ob).abs().max():.4f}  -> 仍然不同")
print("-> 结论：weights 决定'怎么混合不同图案'，但决定不了'混合前后整体多强'")

title("CHECK 6  两个函数的默认核集合不一致（Sobel_X 重复一次 vs 换成高斯）")
import re  # noqa: E402
src1 = inspect.getsource(Convolution.get_convolution_layer_one_multi_channel)
src2 = inspect.getsource(Convolution.get_convolution_multi_channel_grey)
k1 = re.findall(r"DEFAULT_KERNEL_\w+|KERNEL_\w+", src1.split("def get_convolution_layer_one_multi_channel")[1].split("*/\n")[0])
print("multi_channel(:", k1[:6])
k2 = re.findall(r"DEFAULT_KERNEL_\w+|KERNEL_\w+", src2.split("def get_convolution_multi_channel_grey")[1])
print("multi_channel_grey(:", k2[:6])

title("CHECK 7  get_convolution_multi_channel_grey 实跑（3 通道 RGB）")
kernels3 = torch.stack([DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                        DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
                        DefaultConst.KERNEL_GAUSSIAN_3x3])
weights3 = torch.tensor([0.3, 0.7, 1.0]).float().to(DEV)
out3 = Convolution.get_convolution_multi_channel_grey(img3, kernels=kernels3, weights=weights3)
print(f"image {tuple(img3.shape)} -> out {tuple(out3.shape)}")
print(f"3 核 3 权重通过断言；换成 2 个核会被拦: ")
try:
    Convolution.get_convolution_multi_channel_grey(img3, kernels=kernels3[:2], weights=weights3[:2])
    print("   没报错")
except AssertionError as e:
    print(f"   AssertionError: {e}")
print("-> 核的个数被强制等于图像通道数，无法对同一通道用两个不同核")

print("\n完成。")
