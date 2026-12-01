# 多通道 Kernel 识别部分 · 文章素材

> 代码位置：`lib/convolution/convolution.py`（全文 192 行，多通部分在第 92–188 行）
> 依赖：`lib/DefaultConst/DefaultConst.py`（核常量）、`lib/UseMath/UseMath.py`（归一化）、`image_handle/image_handle.py`（3 通道/4 通道读图）
> 最近改动：`convolution.py` 自 2026-11-17 21:54 未再变动（commit `e488d73`「增加了多通道卷积」）
> 核对脚本：`verify_multi_channel.py`（7 项 CHECK，全用合成张量，与图片无关）、`demo_fuse_weights.py`（手调权重实验）
> 本文所有数字均为实跑结果（RTX 5070 / torch 2.15.0+cu132 / Python 3.15）
>
> **定位先说明**：`get_convolution_multi_channel_grey` 的 `weights` 是**手动给的常量**，不训练、无梯度。这段代码不是"可训练的多通道卷积层"，而是**演示用的融合器**——目的是把"每个核抽出什么、按比例叠起来是什么样"直接摆出来看。下文的讨论都建立在这个定位上：不问"为什么不训练权重"，只问"这条链路里 weights 这个旋钮实际能控制什么"。

---

## 一、这段代码在仓库里的位置

两个函数，一个类：

```python
class Convolution:
    # 单通道基元（三个函数共用，多通道都建立在这上面）
    def get_convolution_layer_one(...)                  # 第 17 行：pad + unfold + matmul
    def get_cnn_layer_minus(...)                        # 第 56 行：上面 + z-score
    def get_cnn_normalization_layer_minus(...)          # 第 68 行：上面 + z-score + min-max
    def get_convolution_layer_one_normalization(...)    # 第 80 行：上面 + min-max（多通道两个函数都用它）

    # 多通道部分 ← 本文主角
    def get_convolution_layer_one_multi_channel(...)    # 第 92 行：多通道进、多通道出
    def get_convolution_multi_channel_grey(...)         # 第 138 行：多通道进、单通道出（带权重融合）

    def get_convolution_layer_second(...)               # 第 192 行：pass，空实现
```

调用关系（实测 grep 全仓）：

```
machine_main.py ──→ Image_Handle.load_training_gray_image(..., Image_Kind.Gray)
                └─→ Convolution.get_cnn_layer_minus(...)      # 走的是单通道
                └─→ Graph_Network.gnn_handle(...)

get_convolution_layer_one_multi_channel   ← 全仓 0 个调用点
get_convolution_multi_channel_grey        ← 全仓 0 个调用点
```

**这条要先写清楚**：多通道部分是"写完了但还没接进主干"。主干 `machine_main.py` 只喂灰度图（2D），而这两个函数都要求 3D 输入（`img_height, img_width, channel_in = image.shape`），直接传灰度图会 `ValueError`。所以文章里别写成"我的 CNN 现在跑多通道"，写成"多通道算子的实验分支"更准确。

---

## 二、数据结构约定（文章的地基）

两个函数共用一套形状语义，先把这张表立住，后面所有推导都靠它：

| 变量 | 形状 | 含义 |
|---|---|---|
| `image` | `[H, W, C_in]` | 通道在最后一维（不是 PyTorch 原生的 `[C,H,W]`） |
| `kernels`（多通道版） | `[C_out, C_in, kh, kw]` | 第一维是输出通道 |
| `kernels`（融合版） | `[C, kh, kw]` | 每个输入通道配一个核 |
| `weights`（融合版） | `[C]` | 每通道一个融合权重 |
| 输出（多通道版） | 应为 `[H, W, C_out]` | 实测是 `[H, W, C_in]`（见第五节） |
| 输出（融合版） | `[H, W]` | 单通道 |

对比 PyTorch 原生：`nn.Conv2d(C_in, C_out, kh)` 的权重就是 `[C_out, C_in, kh, kw]`，通道维在前。**这个仓库把通道放最后一维**，原因是整条链路都从 PIL 的 `numpy.array(image)` 出来，形状天生是 `[H, W, C]`，作者没做 `permute`，后面全靠索引适配。

---

## 三、多通道版：`get_convolution_layer_one_multi_channel`

### 3.1 代码

```python
def get_convolution_layer_one_multi_channel(
        image: torch.tensor,
        kernels: torch.tensor = torch.stack(
            [torch.stack(
                [DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                 DefaultConst.DEFAULT_KERNEL_SOBEL_X,     # ← 和上一个重复
                 DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
                 DefaultConst.DEFAULT_KERNEL_ALL]
            )]
        )
    ):
    ## 获得输入通道以及输出通道等基本信息
    img_height, img_width, channel_in = image.shape
    channel_out, ker_cha_in, ker_height, ker_width = kernels.shape
    ## 检查通道是否符合要求
    assert ker_cha_in == channel_in, "Kernel单核输入通道数量与图像输入通道(信号路数)不一致"
    assert ker_height == ker_width, "Kernel单核高度和宽度不一致"

    ## 最终图像结果
    result_image = torch.zeros_like(image)          # ← [H,W,C_in]，不是 C_out

    ## 拆分每一个通道，然后单独处理kernel核
    for channel in range(channel_in):
        single_channel_image = image[..., channel]               # [H,W]
        single_channel_image = single_channel_image              # 无操作
        single_convolution_result = Convolution.get_convolution_layer_one_normalization(
            single_channel_image,
            kernel=kernels[0, channel]                           # ← 硬编码 out=0
        )
        single_convolution_result = single_convolution_result    # 无操作
        result_image[:, :, channel] = single_convolution_result

    Debug_System.debug_log("多通道卷积", f"多通道卷积结果: {result_image}")
    return result_image
```

### 3.2 设计意图（从代码反推）

从变量命名能看出原本的想法：

- `channel_out, ker_cha_in, ker_height, ker_width = kernels.shape` —— 解包顺序和 PyTorch `[C_out, C_in, kh, kw]` 完全一致，说明写的时候脑子里是标准多通道卷积；
- `assert ker_cha_in == channel_in` —— 核的输入通道数必须等于图像通道数，这是标准多通道卷积的必要条件；
- `result_image = torch.zeros_like(image)` —— 但 allocate 用的是 `image`，期望输出和输入同形状。

**问题就在第三条**：如果真是 `C_in → C_out`，输出应该是 `[H,W,C_out]`，不该用 `zeros_like(image)`。作者在这一步把"输出同形状"和"标准多通道卷积"两个想法混在了一起，后面就顺着错下来了。

### 3.3 实际行为（实测）

```
image.shape   = (12, 10, 4)
kernels.shape = (1, 4, 3, 3)        # C_out=1, C_in=4
out.shape     = (12, 10, 4)         # 期望 (12, 10, 1)
```

它做的是：**对 4 个输入通道各做一次 3×3 卷积，结果按原序号塞回 4 个输出通道**。也就是 depthwise（逐通道过滤），不是 `C_in → C_out` 的互相关。实测比对：

```
逐通道独立输出 (depthwise) shape = (12, 10, 4)
跨通道求和输出 (C_in→1)  shape = (12, 10)
实测返回                   shape = (12, 10, 4)
与 depthwise 一致? True
```

### 3.4 三个具体错误

| # | 位置 | 错误 | 实测证据 |
|---|---|---|---|
| 1 | 第 117 行 `zeros_like(image)` | 输出形状取 `C_in`，与声明的 `C_out` 无关 | `C_out=1` 却输出 4 通道 |
| 2 | 第 128 行 `kernels[0, channel]` | 输出通道写死 `0`，`C_out>1` 时其余输出核被完全忽略 | `channel_out` 变量全文只出现 1 次（解包那行），从未参与运算 |
| 3 | 第 126 行 `result_image[:,:,channel] = ...` | 用输入通道号当输出通道号，等于强制 `C_out == C_in` | 同上 |

正确答案：输出通道应该是外层循环，输入通道是内层循环并**求和**。

---

## 四、融合版：`get_convolution_multi_channel_grey`

### 4.1 代码

```python
def get_convolution_multi_channel_grey(
        image: torch.tensor,
        kernels: torch.tensor = torch.stack(
            [DefaultConst.DEFAULT_KERNEL_SOBEL_X,
             DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
             DefaultConst.KERNEL_GAUSSIAN_3x3,      # ← 这里换成了高斯（上一个函数是重复的 Sobel_X）
             DefaultConst.DEFAULT_KERNEL_ALL]
        ),
        weights: torch.tensor = torch.tensor([0.3, 0.7, 1.0, 1.0]).float().cuda()
    ):
    img_height, img_width, channel_in = image.shape
    ker_cha_in, ker_height, ker_width = kernels.shape
    weight_channel = weights.shape[0]
    assert ker_cha_in == channel_in, "Kernel单核输入通道数量与图像输入通道(信号路数)不一致"
    assert ker_height == ker_width, "Kernel单核高度和宽度不一致"
    assert weight_channel == channel_in, "权重通道数量与图像输入通道不一致"

    result_image = torch.zeros(img_height, img_width).float().cuda()

    for channel in range(channel_in):
        single_channel_image = image[..., channel]
        single_convolution_result = Convolution.get_convolution_layer_one_normalization(
            single_channel_image,
            kernel=kernels[channel]
        )
        result_image[:, :] += weights[channel] * single_convolution_result

    ## 结果再次归一化处理
    result_min = result_image.min()
    result_max = result_image.max()
    result_image = (result_image - result_min) / (result_max - result_min)
    return result_image
```

### 4.2 它本来就不是"多通道卷积"，而是"通道融合"

名字容易误读，但对这一段的用途来说，它是**对的那一半**。

看断言 `ker_cha_in == channel_in` 和索引 `kernels[channel]`：

- `kernels.shape[0]` 被当成 **输入通道数**，不是输出通道数；
- 所以"第 c 个核"永远配"第 c 个通道"，一一绑定；
- 最终 `+=` 求和到一张单通道图上。

这是 **channel fusion（通道加权融合）**，和 `1×1 conv` 是近亲：把 C 个通道按权重压成 1 个。它做的是"算子链的收尾"——各路特征 → 按比例叠成一张图 → 直接可视化。

所以两个函数的分工是：`get_convolution_layer_one_multi_channel` 想往"多进多出"走但走错了（见第三节），`get_convolution_multi_channel_grey` 只做"多进一出"，而后者正是能出图的那个。**文章主角应该是后者。**

### 4.3 weights 到底干了什么（这段代码的正题）

`weights` 手动给，默认 `[0.3, 0.7, 1.0, 1.0]`，没有梯度、不参与更新。**这不是缺陷，是这个函数的存在理由**：不要它学，要它把"每个核抽出什么、按比例叠起来是什么样"直接摆出来看。

但既然是手动旋钮，就得说清这个旋钮能拧动什么。一个通道进到 `result_image` 之前经过三次变换：

```
image[...,c] ──卷积──> 带正负的响应 ──逐通道 min-max──> [0,1] ──×weights[c]──> 累加 ──整体 min-max──> 输出
```

两次 min-max，一次在通道内、一次在整体，weights 夹在中间，于是只剩"比例"这一个自由度。三条实测：

**(a) 整体缩放无效。** 末尾的整体 min-max 把绝对量级抹平了：

```
weights=[0.3, 0.7, 1.0]  vs  [3.0, 7.0, 10.0]    -> 最大差 1.788e-07
weights=[0.3, 0.7, 1.0]  vs  [0.03, 0.07, 0.1]   -> 最大差 1.79e-07
```

乘 10、除 10，输出逐位相同。**weights 只是比例尺，不是强度。**

**(b) 相对比例有效。** 只要图案不同，weights 就真的在起作用：

```
只用通道 0（w=[1,0,...]）与只用通道 1（w=[0,1,...]）的输出最大差: 0.7191
```

**(c) Σw=1 时，输出就是各归一图的凸组合，只差一个仿射拉伸。** 这是最准确的一句表述：

```
w=[1,0,0,0]              与 1.0·normX             相关 +1.0000   拟合 k=1.0000  b=+0.0000
w=[0.5,0.5,0,0]          与 0.5normX+0.5normY     相关 +1.0000   拟合 k=1.2915  b=-0.1399
w=[0.7,0.2,0.1,0]        与 0.7X+0.2Y+0.1G        相关 +1.0000   拟合 k=1.2121  b=-0.1061
w=[0.25,0.25,0.25,0.25]  与四通道等权平均          相关 +1.0000   拟合 k=1.5089  b=-0.3685
```

相关系数全部精确到 `1.0000`，拟合残差 ≤ 8.8e-08。所以这个函数的语义可以一句话概括：

> **weights 是配方比例：输出 = 各通道归一图的加权平均，再被末尾的 min-max 自动拉到满量程（相当于自动曝光）。**

`k` 为什么不是 1：加权平均的动态范围被压在原图 `[min, max]` 区间里，末尾 min-max 又把它撑回 `[0,1]`，撑的倍数就是 `k`。权重越平均、混合图越"平"，`k` 越大（0.25 等权时 k=1.51）。

**语义边界（文章里要写清楚的一句）**：weights 能表达"混多少"，不能表达"哪个通道更强"。逐通道归一已经把幅度信息丢掉了——两张同图案、强度差 10 倍的通道，归一后是同一个张量（最大差 `1.192e-07`），此时 `0.3×A + 0.7×B` 与 `1.0×A` 完全等价。对一个"只管显示"的函数，这个取舍是有意的；如果哪天要它表达强度，就得把归一挪到加权之后（见 4.4）。

### 4.4 为什么逐通道归一（这个取舍的来源）

逐通道归一不是为了数学正确，是为了**能出图**。Sobel / Laplacian 是带符号的差分算子，响应天然有正有负，直接加权相加会正负抵消，整张图糊成中灰。逐通道 min-max 到 `[0,1]` 是最省事的"保证非负 + 拉满对比度"手段。

代价刚好落在 weights 上：通道间幅度在这一步被压掉，weights 从"强度权重"降级成"混合比例"。

如果目的从"显示"变成"测量"，更合适的写法是**先加权求和、只在最后归一一次**（保留通道间相对强度），或归一前先做 `|x|` / `x + 128` 保非负。两种写法代码只差几行，输出语义完全不同——这个对照比"这代码有 bug"更有价值。

### 4.5 手调权重实录（图 + 数，可直接进文章）

脚本 `demo_fuse_weights.py`，调用仓库原函数、不训练。输入是 `train_image.png`（RGBA 4 通道），核 `[Sobel_X, Sobel_Y, Gaussian3x3, All-ones]`。

**先看四路归一图各自的底子：**

```
Sobel_X    mean=0.5000  std=0.0429      ← 几乎全灰，只有边缘处有起伏
Sobel_Y    mean=0.5000  std=0.0471      ← 同上，方向不同
Gaussian   mean=0.1720  std=0.2326      ← 几乎就是原图（低通）
All-ones   mean=0.9987  std=0.0279      ← 接近全白，只剩噪声级起伏
```

这四行解释了一个反直觉现象：Sobel 归一后 std 只有 0.043，因为 min-max 被极少数超强边缘占住了极值，99% 的像素被压在同一档灰度上；均值核输出近似常数，归一后被放大成纯噪声。**"归一化"不等于"信息量均衡"，它只是把每张图的极差拉满。**

**默认权重 (0.3, 0.7, 1.0, 1.0) 实际融合出了什么：**

```
与 Sobel_X  归一图的相关系数 = +0.0868
与 Sobel_Y  归一图的相关系数 = +0.1394
与 Gaussian 归一图的相关系数 = +0.9817     ← 主导
与 All-ones 归一图的相关系数 = +0.1383
把 Gaussian 权重 1.0→0：输出平均变化 0.2187
把 All-ones 权重 1.0→0：输出平均变化 0.1906
```

也就是说，名义上"0.3、0.7 给了边缘，1.0 给高斯"，**实际那张融合图基本就是高斯通道**（相关 0.98）。原因是各通道归一后的动态范围差了一个数量级（0.043 vs 0.233），而输出 ≈ `Σ w_c·n_c`，实际贡献正比于 `w_c × σ_c`：

> **有效占比 ≈ w_c·σ_c / Σ w_k·σ_k** → 4.2% / 10.8% / **75.9%** / 9.1%

名义权重 0.7 的 Sobel_Y 实际只占 10.8%，名义 0.3 的 Sobel_X 只占 4.2%。这是"手调权重"最容易踩的一个坑，也是文章里最值得写的一条：**权重不是投票数，它乘在一张已经被各自拉满的图上。**

**权重扫描（沿 X→Y 方向挪，每次的平均绝对变化）：**

```
[1,0] -> [0.75,0.25]        0.0043
[0.75,0.25] -> [0.5,0.5]    0.0102
[0.5,0.5] -> [0.25,0.75]    0.0102
[0.25,0.75] -> [0,1]        0.0042
```

中段变化是两端的两倍多：两端各有一路独占，混合图本来就"单薄"，拉伸系数 `k` 小；走到中间两路都在，混合图更"平"，末尾 min-max 撑得更狠，可见差异被放大。

**图**：`repro_out/fusion_demo.png`（上排四张通道归一图，下排四组权重的融合结果）。看点：把 Gaussian 权重从 1.0 降到 0.1（第三格），边缘才浮出来；等权 0.25 那一格，画面几乎回到原图——因为高斯通道的动态范围一项就压过其余三路。

### 4.6 单核逐个扫一遍（融合的"原料"长什么样）

脚本 `kernel_gallery.py`：把仓库里 7 个 3×3 核分别单独卷一次，出图 `repro_out/kernel_gallery.png`。

排版说明（写文章时别漏）：面板用的是**自动挑选的细节裁片**（梯度能量最密的 800×700 窗口，`y[639:1439] x[336:1036]`），原图上有红框标位置——整张 2559px 宽的图压进 7 列只剩纹理，看不出核的差别。上排是带符号的原始响应、幅度做了 γ=0.5 的幂次拉伸（否则极值把 99% 的弱响应压成一片中灰）；下排是 `get_convolution_layer_one_normalization` 的结果，也就是 4.5 里融合器实际吃到的输入。

**实测统计（裁片 800×700 上）：**

| 核 | 3×3 权重 | 响应 min / max | 原始 std | 零响应占比 | 归一后 std |
|---|---|---|---|---|---|
| Sobel-X 横向差分 | `-1 0 +1 / -2 0 +2 / -1 0 +1` | −3.373 / +3.706 | 0.253 | 67.0% | 0.036 |
| Sobel-Y 纵向差分 | `-1 -2 -1 / 0 0 0 / +1 +2 +1` | −3.698 / +3.737 | 0.247 | 68.0% | 0.033 |
| Laplacian 4 邻域 | `0 -1 0 / -1 +4 -1 / 0 -1 0` | −2.098 / +2.114 | 0.155 | 64.6% | 0.037 |
| Laplacian 8 邻域 | `-1 -1 -1 / -1 +8 -1 / -1 -1 -1` | −4.361 / +4.725 | 0.389 | 61.7% | 0.043 |
| Gaussian 3×3 低通 | `+1 +2 +1 / +2 +4 +2 / +1 +2 +1` | 0.000 / +16.000 | 1.350 | 21.2% | 0.084 |
| Sharpen 锐化 | `0 -1 0 / -1 +5 -1 / 0 -1 0` | −1.961 / +2.957 | 0.219 | 23.0% | 0.045 |
| All-ones 均值 | 全 `+1` | 0.000 / +9.000 | 0.748 | 21.2% | 0.083 |

**四个能直接写进文章的观察：**

1. **Sobel-X / Sobel-Y 是互补的一对**：X 核在竖直边缘上响应强（横向一阶差分），Y 核对水平边缘强，两者的响应图互为"转 90°"的关系。这是"多通道"最朴素的一次解释——同一张图，换个核就是另一路信号。
2. **差分核的零响应占比天然 60%+**：Sobel / Laplacian 在平坦区域恒等于 0（图上大片中灰）。这解释了为什么它们归一后几乎看不出内容，也解释了 4.5 里"边缘类通道 std 只有 0.04"。
3. **8 邻域 Laplacian 的 std 是 4 邻域的 2.5 倍**（0.389 vs 0.155），因为它把斜向也计进去，中心权重 8 而不是 4。同一族核换一个邻域连通性，响应幅度直接差 2.5 倍。
4. **归一化把 8.7 倍的差距压到 2.5 倍**：原始 std 最大 1.350 / 最小 0.155 = 8.7×，归一后 0.084 / 0.033 = 2.5×。这正是 4.5 那个"名义权重 ≠ 实际占比"的根源——归一之后各路信号还是不平，只是没原来那么悬殊了。

> 口径注意：4.6 的数字取自裁片，4.5 取自整图，两者不要混着引。全图上 Sobel_X/Gaussian 的归一 std 是 0.043 / 0.233（4.5 第二节），裁片上是 0.036 / 0.084——裁片里的高斯通道细节更"硬"，所以归一后对比度反而没那么高。

### 4.7 随机核 + 随机比例：跑一批融合数据集

脚本 `dataset_fusion.py`。固定 4 路输入，每次随机构核、随机给权重，批量出图。两个产物：

```
dataset/fusion_random_c4/     4 路（RGBA，忠于原代码断言）
dataset/fusion_random_c3/     3 路（只取 RGB，去掉恒定的 alpha）
   ├── images/               128 张 720×1280 jpg (q92)，各约 16~17 MB
   ├── manifest.json         每张的核组合 / 权重 / α / out_std
   ├── contact_sheet.png     前 16 张拼版
   └── README.md             生成参数 + 通道说明
```

**采样规则（两条都是被 4.3 的结论逼出来的）：**

1. **每路独立从 7 个 3×3 核里抽，允许重复。** 所以会出现 `Y/Y/Y/Y` 这种四路同核，此时融合结果就是那一张归一图本身——这是合法样本，不是 bug。
2. **权重只采比例（Dirichlet，和为 1）。** 因为末尾有整体 min-max，权重整体乘任何正数输出逐位相同（×10 差 1.79e-07），采绝对量级只会造出一堆等价样本。α ∈ {0.3, 1.0, 3.0}：0.3 偏稀疏（常有一路独大），3.0 偏均衡。

另外加了两条剔除重采，专治两种废样本：

| 条件 | 症状 | 重采次数（c4 / c3） |
|---|---|---|
| (0.1, 0.9) 内像素占比 < 0.10 | 极值占满，主体被压成一片黑 | 7 / 0 |
| 输出 std < 0.02 | 整张被压平成一色 | 同上 |

**实测统计：**

| 指标 | c4（4 路） | c3（3 路） |
|---|---|---|
| 样本数 / 尺寸 | 128 / 720×1280 | 128 / 720×1280 |
| 图片合计 | 16.2 MB | 17.3 MB |
| 不同核组合数 | 126（上限 7⁴=2401） | 104（上限 7³=343） |
| 两两平均绝对差 | 0.180（0.008 ~ 0.637） | 0.147（0.007 ~ 0.367） |
| 全图 std 均值 / 最小 | 0.090 / 0.022 | 0.109 / 0.027 |

**一个必须写进文章的限制：这张图的多通道其实没什么"通道差异"。**

实测每路统计：

```
ch0  mean=0.1889  std=0.2386
ch1  mean=0.1658  std=0.2404
ch2  mean=0.1721  std=0.2411
ch3  mean=1.0000  std=0.0000   <-- alpha，恒定，无信息
RGB 通道相关系数：R-G 0.930  R-B 0.878  G-B 0.948
```

三路 RGB 相关系数 0.88~0.95，本质是同一张近灰度截图；第 4 路 alpha 恒为 1.0，喂什么核都只得到常数（过一遍 min-max 后变成纯噪声——4.5 里 All-ones 那格全是噪声，就是这个原因）。

所以这批数据的多样性**全部来自"核不同 + 比例不同"，几乎不来自"通道不同"**。要真正体现多通道的价值，得换一张色彩差异大的图（`standard_image.png` 更极端，RGB 相关 1.0000，是灰度存成 RGBA）。这条限制写进文章比装作没看见更好——它正好解释了为什么"多通道"在这套代码里更像"多核"。

### 4.8 语义多通道：把"不同种类的信号"当通道

4.7 的结论指向一个更根本的问题：**RGB 本来就是同一张图的三份派生，拿它当多通道是选错了素材。** 多通道本来该干的事，是把不同种类的信息叠在同一个空间网格上——内容、位置、纹理、掩码。这类信号天生不相关，才配叫"通道"。

脚本 `channel_builder.py` + `semantic_channels.py` 搭了一组 4 路：

| 通道 | 内容 | 构造 |
|---|---|---|
| 0 | 内容图 | 原灰度亮度 |
| 1 | 边缘幅值图（信息图） | Sobel-X/Y 响应的模长，归一到 0~1 |
| 2 | 位置 X 图 | 列坐标线性 0~1 |
| 3 | 位置 Y 图 | 行坐标线性 0~1 |

**相关性对照（这就是差距）：**

```
语义 4 路非对角平均 |corr| = 0.086
             C      E     PX     PY
   C      1.000  0.219  0.085 -0.116
   E      0.219  1.000 -0.085  0.012
   PX     0.085 -0.085  1.000 -0.000
   PY    -0.116  0.012 -0.000  1.000

对照 RGBA：R-G 0.930 / R-B 0.878 / G-B 0.948，alpha 恒 1.0
```

0.086 对 0.93，差一个数量级。**同一套融合函数，喂什么通道，决定了它到底是"多通道"还是"多核"。**

**同一组核只改权重，融合结果的语义就换了：**

| 权重 | 输出是什么 |
|---|---|
| `w=1/0/0/0`（只给内容，核 X） | 边缘图：灰底上的亮边 |
| `w=0/0/0.5/0.5`（只给位置，核 G） | 对角坡面：干净的渐变，几乎没有内容 |
| `w=0.6/0/0.2/0.2`（内容 + 位置） | 坡面上叠着边缘：左边暗、右上亮，边缘浮在坡面上 |

图：`repro_out/semantic_channels.png`。这是"权重 = 混合比例"最直观的一次演示——不改核、不改代码，只调四个数，输出从"内容"跨到"位置"。

**一个必须提前说的坑：位置图不能配差分核。**

位置图是线性梯度，Sobel / Laplacian 卷它，内部恒为常数（梯度处处相等），响应几乎全部来自 padding 边界：

```
X × 位置X图: 内部 std=8.63e-08   归一后内部均值=1.0000
Y × 位置Y图: 内部 std=5.64e-08   归一后内部均值=1.0000
X × 位置Y图: 内部 std=0.00e+00   归一后内部均值=0.5000（纯中灰）
```

内部 std 是 1e-08 量级 —— 整张图被边界几条线决定，内部一片纯灰。所以位置图只适配平滑核（高斯 / 均值），差分核用在它身上等于白算。这条不是理论推演，是这套代码跑出来的。

**数据集也扩了一版：** `dataset/fusion_random_semantic_c4/`（128 张）。跟 RGBA 版对比：

| | RGBA 4 路 | 语义 4 路 |
|---|---|---|
| 通道非对角平均 \|corr\| | 0.93（RGB）/ 含空通道 | **0.086** |
| 结果结构种类 | 基本只有"原图 + 灰雾"一类 | 三类：纯坡面 / 边缘图 / 坡面叠内容 |
| 两两平均绝对差 | 0.180 | 0.182 |

注意最后一行：**像素级平均差几乎没变**，说明用"平均像素差"衡量多样性在这里是失效的——它区分不出"结构换了种类"。真正的差别得看图，或者看通道相关性。

> 写文章时的建议说法：不要用"多通道 = RGB 三通道"来开场，直接说"多通道是把不同种类的信号叠在一起"，然后拿 RGB 当反例（相关 0.93、还有一路是常数 alpha），再用语义通道做正例（0.086）。这个对比把"通道"这个概念讲清楚了，也顺手解释了为什么这套代码里"多通道"跑出来更像"多核"。





---

## 五、实测核对表（可直接贴进文章）

脚本：`verify_multi_channel.py`，逐项打印。

| CHECK | 内容 | 实测结果 |
|---|---|---|
| 1 | 多通道版输出通道数 | `C_out=1` → 实际输出 4 通道，**不一致** |
| 2 | 默认核用于普通 RGB(3 通道) | `AssertionError: Kernel单核输入通道数量与图像输入通道(信号路数)不一致` |
| 3 | `channel_out` 是否被使用 | 全文出现 1 次（解包），**未参与运算** |
| 3b | 是 depthwise 还是 C_in→C_out | 与 depthwise 输出 `allclose=True`，**不是跨通道求和** |
| 4 | 4×4 核喂给单通道卷积 | `8×8 → 9×9`，**尺寸漂移**（`pad=kh//2` 对偶数核不成立） |
| 5a | 同图案不同强度经逐通道归一 | 两通道最大差 `1.19e-07`，**变成同一个张量** |
| 5b | weights 整体乘 10 | 输出最大差 `1.79e-07`，**完全相同** |
| 5c | 不同图案时 weights | 最大差 `0.7191`，**仍有效** |
| 6 | 两函数默认核集合 | 前者 `[X, X, Y, ALL]`（X 重复），后者 `[X, Y, Gauss, ALL]`，**不一致** |
| 7 | 融合版对同一通道用两个核 | 被断言拦下，**核数被强制等于通道数** |

### 关于那张"4 通道"图的真相

默认核是 4 个，看着像"为 RGB 准备"，其实不是。实测：

```
Gray  shape = (1439, 2559)
RGB   shape = (1439, 2559, 4)      ← 4 通道，因为这 PNG 带 alpha（RGBA）
```

`train_image.png` 是 **RGBA**，所以 `Image_Kind.RGBNormal` 读出来是 4 通道，正好和默认 4 个核对上；换成普通 RGB 图（3 通道）立刻断言失败。**默认核的 4 是"碰巧"匹配这个文件，不是按 3 通道设计的。** 这个细节很适合当文章的一个小反转。

> 提醒：`train_image.png` 在 2026-12-01 23:18 被换过（1.9 MB，1439×2559）。第一篇里"79,788 个 token"那组数是旧的 976×1308 版本；用现在这张图切 4×4 块是 359×639 = **229,401** 个 token。两篇的数字若要并列，得先统一用哪张图。


---

## 六、问题清单（按严重度）

**这张表只放真正会算错的地方。**

| 级别 | 问题 | 行 | 后果 |
|---|---|---|---|
| 高 | 输出形状用 `zeros_like(image)`，`C_out` 失效 | 117 | `C_out≠C_in` 时形状错、语义错 |
| 高 | `kernels[0, channel]` 写死输出通道 0 | 128 | 多输出核只有一个生效 |
| 中 | 默认核里 Sobel_X 重复一次 | 97 | 两通道做同一件事，浪费一个通道 |
| 中 | 两函数默认核集合不一致 | 98 vs 141 | 无法用同一套核对比两种输出 |
| 中 | 偶数核（4×4）padding 导致尺寸 +1 | 22–36 | `8×8 → 9×9`，后续形状全错 |
| 低 | `result_image[:, :] +=` | 181 | 等价于 `+=`，无实际影响，但会误导读者以为是子区域写入 |
| 低 | `single_channel_image = single_channel_image` 两处 | 122/130、171/180 | 纯残留 |
| 低 | `weights` 默认值 `.cuda()` 硬编码 | 148 | 无 GPU 时导入/调用即失败 |
| 低 | 默认 `weights` 长度 4 与 `channel_in` 强绑 | 149/165 | 换 3 通道图必须显式传参 |
| 低 | `get_convolution_layer_second` 空 `pass` | 192 | 名字暗示有第二层，实际没有 |

### 设计取舍（不是错误，但文章里要说清）

下面三条以前被我按缺陷写过，性质其实是**刻意的最简**，列在表外：

| 取舍 | 表现 | 为什么这么做 | 代价 |
|---|---|---|---|
| `weights` 手动常量、不训练 | 无梯度、不参与更新 | 这段代码是演示器，目的是"看清权重干了什么、核融合成什么" | 只能手调到满意为止，没有自动寻优 |
| 逐通道先归一、再加权、末尾再归一 | weights 只剩相对比例（×10 输出不变） | Sobel 有负响应，直接相加正负抵消成灰图；归一保证非负又能出图 | weights 不能表达"哪个通道更强"（见 4.3 语义边界） |
| 核数被强制等于通道数 | 同一通道无法配两个核 | "一通道一核 → 按权重叠成一张"的融合语义 | 想对同一通道做多种滤波，只能先复制通道 |


---

## 七、最小修正版（可直接换成文章里的"正确写法"）

### 7.1 真正的多通道卷积

```python
import torch.nn.functional as F

def conv2d_multi_channel(image, kernels):
    """image [H,W,C_in] · kernels [C_out,C_in,kh,kw] -> [H,W,C_out]
    与 nn.Conv2d(C_in, C_out, kh, bias=False) 等价，通道在最后一维
    """
    H, W, C_in = image.shape
    C_out, kc, kh, kw = kernels.shape
    assert kc == C_in, "核的输入通道数必须等于图像通道数"

    ph, pw = kh // 2, kw // 2
    ## [H,W,C] -> [1,C,H,W] -> pad -> [1,C,H+2ph,W+2pw]
    padded = F.pad(image.permute(2, 0, 1).unsqueeze(0), (pw, pw, ph, ph))
    ## 一次 unfold 出全部滑动窗口: [1, C_in*kh*kw, L]
    cols = F.unfold(padded, kernel_size=(kh, kw))
    ## [C_out, C_in*kh*kw] @ [C_in*kh*kw, L] -> [C_out, L]
    out = kernels.reshape(C_out, -1) @ cols[0]
    oh, ow = H + 2 * ph - kh + 1, W + 2 * pw - kw + 1
    return out.reshape(C_out, oh, ow).permute(1, 2, 0)
```

关键点，正好对上原实现的三个错：

1. `kernels.reshape(C_out, -1)` 把 `[C_out,C_in,kh,kw]` 摊成 `[C_out, C_in·kh·kw]`，**一次矩阵乘就完成了"C_in 求和"**——原实现缺的就是这个求和；
2. `C_out` 决定输出的最后一维，不再借 `image` 的形状；
3. 循环没了，GPU 上是一次算子。

### 7.2 融合版（权重放在归一之前）

```python
def fuse_channels(image, kernels, weights):
    """image [H,W,C] · kernels [C,kh,kw] · weights [C] -> [H,W]
    先加权求和，最后只归一一次：保留通道间相对强度
    """
    C = image.shape[2]
    assert kernels.shape[0] == C and weights.shape[0] == C

    acc = torch.zeros(image.shape[0], image.shape[1], device=image.device)
    for c in range(C):
        r = raw_conv(image[..., c], kernels[c])     # 不做逐通道归一，保留正负
        acc = acc + weights[c] * r

    ## 整体归一一次（或改用 |r| / r+128 保非负）
    return (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
```

### 7.3 偶数核的 padding

```python
## 通用写法：奇数核保持尺寸，偶数核上取整留 1 像素差
ph, pw = (kh - 1) // 2, (kw - 1) // 2      # 3x3 -> 1,1 ；4x4 -> 1,1（而不是 2,2）
```

若要"偶数核也保持尺寸"，必须非对称 padding（左 1 右 2），否则 `H+2·(kh//2)-kh+1 = H+1`，必然多一行一列。

---

## 八、文章大纲（四个角度，任选）

### A. 从零实现多通道卷积（技术教学向）
1. 为什么 `[H,W,C]` 而不是 `[C,H,W]`：PIL → numpy 的天然形状
2. 单通道基元：`pad + unfold + matmul` 三行讲完
3. 多通道怎么扩展：`C_in × C_out` 个核，而不是 `C_in` 个
4. `C_in` 维必须**求和**——用 `reshape(C_out,-1) @ cols` 一步做完
5. 我第一版踩的坑：输出形状抄了 `zeros_like(image)`、`kernels[0,channel]` 写死、`channel_out` 解包了没用
6. `F.unfold` 版与逐通道循环版的性能与形状对照
7. 收尾怎么写：C 路特征 → 按权重融成 1 张图（配 4.5 的实测）

### B. 一次代码自审（经验向，传播力更强）
1. 起因：想给 CNN 加多通道输入，发现主干只喂灰度图
2. 读自己的代码：`channel_out` 只出现一次 → 立刻起疑
3. 写核对脚本，7 个 CHECK 全打出来
4. 发现 1：`C_out=1` 却输出 4 通道
5. 发现 2：这其实是 depthwise，不是多通道卷积（`allclose=True` 那一行）
6. 发现 3：weights 只是比例尺——×10 输出不变（1.79e-07），而名义 0.7 的通道实际只占 10.8%
7. 发现 4：那张 PNG 是 RGBA，默认 4 个核是"碰巧"对上的
8. 修正版三行核心：`reshape(C_out,-1) @ cols`
9. 教训："解包了但没用"是自审最快的信号

### C. 算子分层设计（架构向）
1. 仓库分层：`convolution`（算子） / `UseMath`（数学） / `Trainer`（训练）
2. 为什么算子层只做前向、不做训练
3. 单通道基元复用的价值：4 个函数全建立在 `get_convolution_layer_one` 上
4. 代价：归一化被塞进算子层，融合语义就被绑成"只能表达比例"（见 4.3 的语义边界）
5. 正确切法：`conv`（纯卷积，带正负） / `norm`（归一，显式可选） / `fuse`（融合）
6. 结论：算子不该顺便做归一

### D. 手调权重做可视化：这张图里权重到底干了什么（最贴这段代码的本意）
1. 出发点：不训练，只想看清"每个核抽出什么、按比例叠起来是什么样"
2. 12 行链路的全貌：卷积 → 逐通道归一 → 乘权重累加 → 整体归一（画一条流程图）
3. 四个核各抽出什么：Sobel_X 全灰（std 0.043）/ Gaussian 几乎是原图（std 0.233）/ 全 1 核几乎全白（std 0.028）
4. 权重是比例不是强度：×10 与 ÷10 输出逐位相同（1.79e-07）
5. 名义 vs 实际：给 0.7 的 Sobel_Y 只占 10.8%，给 1.0 的 Gaussian 占 75.9%——`w_c·σ_c` 才是真实占比
6. 为什么必须逐通道归一：Sobel 有负响应，直接叠加会正负抵消成灰图
7. 想让权重表达强度怎么办：把归一挪到加权之后（贴 7.2 的 fuse_channels）
8. 收尾：换一行权重就是一张新图，这就是"最简"的用法


---

## 九、几个可以引用的对照数字

| 项目 | 数值 |
|---|---|
| `get_convolution_layer_one` 行数 | 37 行（含注释） |
| 多通道版核心循环 | 5 行 |
| 融合版核心循环 | 6 行（一个 for + 一次 `+=`） |
| 多通道版理论参数量（C_in=4, C_out=1, 3×3） | 4×1×9 = **36** |
| 多通道版实际使用的参数量 | 36（4 个核全用），但只产出 4 个通道，无跨通道求和 |
| 实测 `C_out=1` 输出通道 | 4（错误） |
| 归一后同图案强度差 10 倍的通道距离 | `1.192e-07`（视作相同） |
| weights ×10 的输出差 | `1.788e-07`（视作相同） |
| 只用通道 0 与只用通道 1 的输出差 | `0.7191` |
| 各通道归一图 std（X / Y / Gauss / All） | 0.0429 / 0.0471 / 0.2326 / 0.0279 |
| 默认权重融合图与 Gaussian 通道的相关系数 | **+0.9817** |
| 默认权重融合图与 Sobel_X / Sobel_Y 的相关系数 | +0.0868 / +0.1394 |
| 名义权重 → 实际占比（0.3/0.7/1.0/1.0） | 4.2% / 10.8% / **75.9%** / 9.1% |
| Σw=1 时融合图与“归一图凸组合”的相关系数 | **+1.0000**，拟合残差 ≤ 8.8e-08 |
| 拟合系数 k / b（0.25 等权四项） | k=1.5089，b=-0.3685 |
| 4×4 核 + `pad=kh//2` 的尺寸变化 | `8×8 → 9×9` |
| 当前训练图 | 1439×2559，**RGBA 4 通道**；灰度版 2D |
| 当前图切 4×4 块 | 359×639 = **229,401** 个 token |


---

## 十、复现

```powershell
# 7 项 CHECK（合成张量，与图片无关），约 2 秒
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\verify_multi_channel.py"

# 手调权重实验（读 train_image.png，出 repro_out\fusion_demo.png）
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\demo_fuse_weights.py"

# 单核响应集合图（出 repro_out\kernel_gallery.png）
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\kernel_gallery.py"

# 随机融合数据集（4 路 / 3 路各 128 张）
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\dataset_fusion.py" --n 128
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\dataset_fusion.py" --n 128 --channels 3

# 数据集统计
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\dataset_stats.py"

# 语义多通道（内容/边缘/位置X/位置Y）：通道相关性 + 核×通道响应
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\semantic_channels.py"

# 语义通道上的随机融合数据集
& "D:\Software\python\python3.15.2\python.exe" `
  "D:\WorkCode\VsCode\PyTorch\dataset_fusion.py" --n 128 --stack semantic
```

第一个脚本的输出即第五节核对表的原始来源，7 个 CHECK 一次跑完。第二个脚本给出 4.5 节全部数字。第三个脚本给出 4.6 节的统计表与那张 7 核集合图（裁片窗口由梯度能量自动选取，每次跑结果一致）。第四个脚本生成 4.7 的数据集，`dataset_stats.py` 只做统计不写盘。最后两个是 4.8 的语义通道：先验相关性再跑数据集。

