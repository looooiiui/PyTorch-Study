"""构建"语义多通道"输入：把不同种类的信号叠到同一个空间网格上

和 RGBA 的区别：
  RGB 是同一张图的三份派生，相关系数天生 0.9+，当多通道用没有信息增益；
  这里每一路是**不同种类**的信号，彼此不相关，才谈得上"通道"。

默认 4 路：内容图 / 边缘幅值图 / 位置 X 图 / 位置 Y 图
"""

import torch
import torch.nn.functional as F

from lib.convolution.convolution import Convolution
from lib.DefaultConst.DefaultConst import DefaultConst


def _norm01(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if (hi - lo) > 1e-8 else torch.zeros_like(x)


def build_semantic_stack(gray):
    """gray [H,W] in [0,1] -> [H,W,4] = 内容 / 边缘幅值 / 位置X / 位置Y"""
    H, W = gray.shape

    ## 1. 内容图：原亮度
    content = gray

    ## 2. 信息图：边缘幅值（Sobel 两方向合成后归一到 0~1）
    gx = Convolution.get_convolution_layer_one(gray, DefaultConst.DEFAULT_KERNEL_SOBEL_X)
    gy = Convolution.get_convolution_layer_one(gray, DefaultConst.DEFAULT_KERNEL_SOBEL_Y)
    edge = _norm01((gx ** 2 + gy ** 2).sqrt())

    ## 3~4. 空间位置图：列坐标 / 行坐标，线性 0~1
    pos_x = torch.arange(W, device=gray.device).float().div(max(W - 1, 1))
    pos_y = torch.arange(H, device=gray.device).float().div(max(H - 1, 1))
    pos_x = pos_x[None, :].expand(H, W)
    pos_y = pos_y[:, None].expand(H, W)

    return torch.stack([content, edge, pos_x, pos_y], dim=-1)


NAMES = ["内容图", "边缘幅值图", "位置X图", "位置Y图"]
SHORT = ["C", "E", "PX", "PY"]


def channel_corr(stack):
    """[H,W,C] -> C×C 相关系数矩阵"""
    C = stack.shape[-1]
    flat = stack.reshape(-1, C).double()
    flat = flat - flat.mean(dim=0, keepdim=True)
    cov = (flat.T @ flat) / flat.shape[0]
    sd = cov.diag().sqrt()
    return (cov / (sd[:, None] * sd[None, :] + 1e-12)).cpu()
