# 随机融合数据集

由 `dataset_fusion.py` 生成，可直接重跑复现（同 seed 同结果）。

## 生成参数

- 底图：`train_image.png`，1439×2559，**RGBA 4 通道**（正好喂满融合函数的 4 路断言）
- 样本数：32　seed：20261201　输出缩放：0.5
- 每路核：从 7 个 3×3 核独立抽取，**允许重复**
  短名对应 X=Sobel-X, Y=Sobel-Y, L4=Laplacian-4, L8=Laplacian-8,
  G=Gaussian-3x3, S=Sharpen, A=All-ones
- 权重：Dirichlet(α,α,α,α)，α 从 [0.3, 1.0, 3.0] 里随机取，和为 1

## 为什么权重只采比例

`get_convolution_multi_channel_grey` 末尾有一次整体 min-max，
权重整体乘任何正数输出逐位相同（实测 ×10 差 1.79e-07）。
所以采样绝对量级只会造出等价样本，这里固定和为 1，只让比例变化。

α=0.3 偏稀疏（常有一路独大），α=3.0 偏均衡（四路接近等权）。

## 目录

- `images/`　32 张融合结果，jpg q=92
- `manifest.json`　每张的核组合、权重、α、尺寸
- `contact_sheet.png`　前 16 张的拼版预览
