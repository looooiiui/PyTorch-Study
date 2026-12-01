# 从零手搓一个最简 CNN 训练器：不用 nn.Module，18 个参数学出 Sobel 核

> 仓库：`PyTorch`（自己写的图像/图神经网络实验仓）
> 主角文件：`lib/Trainer/Trainer.py` → `Trainer.train_original`
> 环境：`torch 2.15.0+cu132` / `RTX 5070 Laptop` / Python 3.15

## 前言

这篇不聊 SOTA、不聊精度对比，只讲两件事：

1. **这个仓库的代码是怎么分层的**，为什么一个"手搓 CNN"的项目要拆成六个模块；
2. **最简 CNN 训练器是怎么写出来的**，为什么不用 `nn.Conv2d`、不用 `optimizer`，18 个参数也能学出一颗 Sobel 核。

如果你也在用 PyTorch 做图像实验，但每次都被 `nn.Module` 包一层之后"看不见中间发生了什么"，这套写法可以直接照搬。

---

## 一、仓库结构：六层分离，单向依赖

```
PyTorch/
├─ machine_main.py               # 入口：图像 → 卷积 → GNN，串流程
├─ image_handle/                 # 图像 IO：路径、灰度转换、/255、张量回写成 PNG
├─ lib/
│  ├─ DefaultConst/              # 常量：Sobel / 拉普拉斯 / 高斯 / 锐化核，以及训练结果核
│  ├─ UseMath/                   # 纯数学：归一、z-score、softmax、交叉熵、线性层、伪标签
│  ├─ convolution/               # 卷积算子：pad + unfold + matmul，单通道/多通道
│  ├─ Trainer/                   # CNN 训练器  ← 本文主角
│  ├─ Graph_Network/             # GNN：KNN 建边 + 消息传递 + 训练
│  └─ TestNetwork/               # 中间实验：卷积 + 中心信息留存
├─ debug_system/                 # 调试输出（自写，零依赖）
└─ train_image/                  # 输入图（train_image.png / standard_image.png）
```

依赖方向是**单向**的，这点是刻意设计：

```
machine_main
   └─ image_handle
   └─ lib/convolution ──┐
   └─ lib/Trainer ──────┼─→ lib/UseMath ─→ lib/DefaultConst
   └─ lib/Graph_Network ┘        └────────→ debug_system
```

| 层 | 职责 | 设计理由 |
|---|---|---|
| `image_handle` | 只负责"磁盘上的图 ↔ 张量" | 换数据集只改这一层 |
| `DefaultConst` | 所有算子常量集中一处 | 想试新核，只改一个文件 |
| `UseMath` | 不依赖任何网络结构的纯函数 | softmax / CE / 归一 只写一份，CNN 和 GNN 共用 |
| `convolution` | 算子实现（只推理） | 与"训练"彻底解耦，可单独验证 |
| `Trainer` | 训练闭环 | 只依赖 `UseMath`，不碰文件、不碰可视化 |
| `Graph_Network` | 另一条任务线 | 复用同一套 `loss_cal` / `autograd.grad` 骨架 |

**为什么要这么拆？** 因为手搓网络最怕两件事：一是同一段数学在五个文件里各写一遍，改一处忘四处；二是"算子实现"和"训练流程"搅在一起，出问题时不知道是核算错了还是梯度算错了。分层之后，卷积可以单独拿一张小图验证（`convolution.py` 的三个函数都能独立跑），训练器出问题就只看 `Trainer` 和 `UseMath`。

---

## 二、最简训练模型长什么样

`Trainer.train_original` 是整个仓库里**唯一带梯度更新的 CNN 闭环**。结构简单到可以画完：

```
灰度图 [976, 1308]（值域 [0,1]）
        │  unfold ×2（4×4 非重叠切块）
        ▼
tokens X [79788, 16]        # 每个 4×4 patch 展平成 16 维
        │  z1 = X @ W1        W1: [16, 1]   → 等价一颗 4×4 卷积核
        │  z2 = z1 @ W2       W2: [1, 2]    → 1×1 卷积，二分类
        ▼
logits [79788, 2] → softmax → 交叉熵 → 手写 SGD × 10000 步
```

它等价于：

```python
nn.Conv2d(1, 1, kernel_size=4, stride=4, bias=False)   # = W1，16 个参数
nn.Conv2d(1, 2, kernel_size=1, bias=False)             # = W2，2 个参数
```

加起来 **18 个可训练参数**。整篇代码的核心设计就一句话：**把"卷积"还原成"矩阵乘"，于是每一步的张量形状都看得见。**

---

## 三、逐段拆解

### 3.1 切 patch：为什么是两次 `unfold`

```python
# lib/Trainer/Trainer.py:25
rearr_matrix = cnn_mask.unfold(
        dimension=0, size=node_size, step=node_size     # [244, 1308, 4]
    ).unfold(
        dimension=1, size=node_size, step=node_size     # [244, 327, 4, 4]
    )

flatten_matrix = rearr_matrix.flatten(2)                # [244, 327, 16]
tokens = flatten_matrix.reshape(h * w, node_size * node_size)   # [79788, 16]
```

三个要点：

- `unfold` **不拷贝数据**，只产生一个带 stride 的视图，所以切块几乎没有开销；
- 图像是 2D，所以 `unfold` 要调用两次（先高后宽），第三次维度就是 channel（这里没有）；
- 形状变化必须记牢：`[976,1308] → [244,1308,4] → [244,327,4,4] → [79788,16]`。`244=(976-4)/4+1`、`327=(1308-4)/4+1`，**这张图正好整除**，所以没有丢边。

> 坑：`step = size` 时裁切是"只取整块"，图尺寸不能整除时会静默丢掉右边/下边几个像素，没有任何告警。

### 3.2 两层线性：16 → 1 → 2

```python
# lib/Trainer/Trainer.py:46
score_result_one = Use_Math.linear_self_score(tokens, node_size, node_size)
# 返回 (z1, W1, z1)，W1 = randn(16, 1)

# lib/Trainer/Trainer.py:48
score_result_second = Use_Math.linear(score_result_one[0], 1, 2)
# 返回 (z2, W2, b2)，W2 = randn(1, 2)，b2 = zeros(2)
```

对应 `UseMath.py` 里两行核心：

```python
# UseMath.py:166
score_result = feature @ randn_kernel + offset          # [N,16] @ [16,1] → [N,1]

# UseMath.py:117
feature = in_mask @ feature_matrix + offset             # [N,1]  @ [1,2]  → [N,2]
```

**为什么 W1 是 `16×1` 而不是 `4×4`？** 因为参数是按"展平后的 patch"组织的，一个 16 维向量就是一颗 4×4 核的全部权重。训练完 `W1.reshape(4, 4)` 打出来，就是可视化意义上的卷积核。这是"矩阵乘 = 卷积"最直观的一次演示。

**为什么第二层是 1→2？** 二分类只要两个 logits，`1×2` 的矩阵正好；`b2` 恒为 0 且不参与更新，等于把决策面按死在原点上——本例的标签恰好也是过原点的线性函数，所以没问题。

### 3.3 标签从哪来：拿 Sobel 当 teacher

这个仓库没有标注数据，所以标签是**算**出来的：

```python
# lib/Trainer/Trainer.py:59
standard_label = Use_Math.linear_self_dim(
    tokens,
    DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4.reshape(node_size * node_size),
    in_dim=1, out_dim=2
)
standard_pro = Use_Math.generate_standard_pro(standard_label)   # softmax
label = Use_Math.generate_standard_label(standard_pro)          # argmax → 硬标签 [N]
```

流程是：每个 patch 先和 4×4 核做一次内积，得到一个标量 `f`；再乘一个随机的 `1×2` 矩阵，`argmax` 出类别。因为两列乘的是同一个 `f`，比较等价于比较 `sign(f)`——**所以标签其实就是"Sobel 响应的正负"，极性由随机初值决定。**

这就是最朴素的 teacher-student：teacher 是算子，student 是那 18 个参数。设计上的好处是**标签完全可解释、可复算**，不依赖任何标注流程。

### 3.4 交叉熵：用 `logsumexp` 而不是先 softmax

```python
# UseMath.py:77
logsum = torch.logsumexp(logits, dim=1)
selected_logit = logits[torch.arange(logits.shape[0]), label]
loss = (-selected_logit + logsum).mean()
```

`logsumexp` 自带"减最大值"操作，等价于先 softmax 再取对数但不会溢出。这行是标准 `nn.CrossEntropyLoss` 的手写版本，`.mean()` 按 token 平均 —— **这一步决定了后面 `lr=1.0` 敢用**：梯度被 1/N 缩放，量级自然合适。

### 3.5 手写 SGD：`autograd.grad` 而不是 `loss.backward()`

```python
# lib/Trainer/Trainer.py:74
for current_time in range(train_time):
    # 每轮重建计算图（W 在上一轮被原地改过，旧图已失效）
    logits = Use_Math.linear_self_score_kernel_flatten(tokens, feature_one)
    logits = Use_Math.linear_self(logits, feature_second)

    loss = Use_Math.loss_cal(logits, label)

    # 直接拿 dL/dW1 与 dL/dW2
    derivative_matrix_one, derivative_matrix_second = torch.autograd.grad(
        loss, inputs=[feature_one, feature_second]
    )

    with torch.no_grad():
        feature_one -= derivative_matrix_one * DEFAULT_FRONT_DISTANCE      # 1.0
        feature_second -= derivative_matrix_second * DEFAULT_FRONT_DISTANCE
```

三个设计点：

1. **`autograd.grad` 而不是 `backward`**：它只返回指定张量的梯度，不需要 `.grad` 累积，也就**不需要 `zero_grad()`**，少一个易错点；
2. **每轮重建计算图**：更新发生在 `no_grad()` 里且是原地操作，上一轮的图已经指向旧数值，必须重新前向；
3. **`-=` 原地减**：省掉一次临时张量分配。

手推出来的梯度链正好对上这两个返回值，写文章时可以对照：

```
∂L/∂z2 = (P − Y)/N
∂L/∂W2 = z1ᵀ(P − Y)/N      →  derivative_matrix_second  [1,2]
∂L/∂W1 = Xᵀ(P − Y)W2ᵀ/N    →  derivative_matrix_one     [16,1]
```

---

## 四、设计取舍：每一项"不用"都有代价

| 选择 | 好处 | 代价 |
|---|---|---|
| 不用 `nn.Module` | 每一步张量形状可见，出错能定位到具体一行 | 没有 `state_dict`，没有自动 device 管理 |
| 不用 `optimizer` | 更新只有一行，能直接试任意更新规则 | 没有动量、权重衰减、学习率调度 |
| 不用 `DataLoader` | 单图全批，`N=79788` 一次吃完 | 无法扩容到多图/多 batch |
| `unfold + matmul` 代替 `Conv2d` | 显式控制 stride 与 padding，方便试非标准核 | 没有 cuDNN 融合，吞吐低一个量级 |
| 数学全部进 `UseMath` | 一份实现，CNN / GNN 共用 | 函数签名和"张量形状"强耦合，可读性靠注释兜 |
| 常量全部进 `DefaultConst` | 换核只改一处 | 模块导入时就 `.cuda()`，没有 GPU 直接 import 失败 |
| 自写 `debug_system` | 零依赖，分级开关 | 没有文件落盘、没有结构化字段 |

一句话总结这套设计的定位：**它不是给人用的框架，是给"想知道每一步到底算了什么"的人用的脚手架。**

---

## 五、跑起来是什么效果

同一张 1308×976 灰度图，10,000 步全批 SGD：

| 指标 | 结果 |
|---|---|
| 训练耗时 | **17.6 s**（约 1.8 ms/步） |
| 末步 loss | 0.0190 |
| 末步准确率 | 0.9997 |
| 与目标 Sobel 核的余弦相似度 | **0.9998** |
| 学出的核 / 目标核（逐元素比值） | 3.83 ± 0.09 |

`W1.reshape(4,4)` 打出来是这样的（右图是目标核等比放大后的对照）：

```
-3.80   0.05  -0.05   3.87
-7.65  -0.02   0.03   7.63
-7.68  -0.12   0.04   3.64
-3.86   0.15   0.01   3.97        （目标核 ×3.83：-3.83 / -7.65 / -7.65 / 3.83 …）
```

有意思的是它连**手写核的瑕疵都学进去了**：`DefaultConst` 里那颗 4×4 核第 3 行右侧写的是 `+1` 而不是 `+2`（正常的 Sobel 应该是 `[1,2,2,1]`），训练结果对应位置正好是 `3.64 ≈ 1×3.83`，而同行左侧是 `-7.68 ≈ -2×3.83`。**说明它拟合的是这颗具体的矩阵，而不是"理想 Sobel"。**

至于那个 3.83 倍的缩放：交叉熵只看 logits，`(W1, W2)` 和 `(aW1, W2/a)` 是完全等价的，梯度下降在这条等 loss 的线上自由漂移，所以**幅度不唯一、方向才唯一**。不同种子跑出来的范数都在 15.5–15.8 附近，比值稳定在 3.81–3.85，方向余弦都是 0.999±。

---

## 六、几个值得注意的坑

| # | 现象 | 位置 |
|---|---|---|
| 1 | `unfold` 不整除时静默丢边（本例 1308/976 恰好整除才没踩到） | `Trainer.py:25` |
| 2 | `DefaultConst` / `UseMath` 在 import 或调用时硬编码 `.cuda()`，没 GPU 直接导入失败 | `DefaultConst.py:20`、`UseMath.py:46` |
| 3 | `b2` 恒 0 且不更新 → 决策面被钉在原点，真实标注数据会欠拟合 | `UseMath.py:100` |
| 4 | 每步 `print`，10000 行刷屏（实测对速度几乎无影响，但日志信噪比很差） | `Trainer.py:92` |
| 5 | 最后只 `return` 了 W1 并 `detach()`，**W2 没存**，落盘的核无法单独做推理 | `Trainer.py:99` |

第 5 条最值得记：想复现 logits，光有核不够，还得知道 `W2`（或者至少它和 W1 的比例）。

---

## 七、小结

这套东西的价值不在性能，而在**可见性**：

- 卷积 = `unfold` + `matmul`，形状变化全程可打印；
- 损失 = 一行 `logsumexp`，没有隐藏的 reduction；
- 反传 = `autograd.grad` 指定两个张量，返回什么就是要更新的什么；
- 更新 = 一行 `-=`，学习率和步数都在文件头。

下一步是把同一套 patch 喂给 GNN：同样的 `unfold` 切块，换成 KNN 建边 + `scatter_add` 做邻域聚合，训练骨架一模一样，只是 `lr` 从 1.0 降到 0.1。这部分在 `lib/Graph_Network/Graph_Network.py`，下一篇再展开。

> 代码在自建仓库 `PyTorch` 里，`lib/Trainer/Trainer.py` 是全部训练逻辑（不到 100 行）。想要复现上面那张表，仓库里附了 `repro_train_original.py`，跑一次约 100 秒（5 个种子 + 一次原函数对照）。
