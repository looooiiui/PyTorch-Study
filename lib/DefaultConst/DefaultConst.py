## 提供给图像处理的常量，包括 Kernel核等

## 系统库
# from pathlib import Path
# import os
## 自定义库
import torch
from debug_system.debug_system import Debug_System

## 当前python绝对路径
# THIS_FILE = Path(__file__).resolve()
# SCRIPT_DIR = THIS_FILE.parent           ## 当前目录
# LIB_DIR = SCRIPT_DIR.parent             ## lib目录
# PROJECT_ROOT = LIB_DIR.parent           ## 根目录

## 常量库
class DefaultConst():
    """这里是提供默认卷积库和其他图像处理的库""" 
    ## 默认全核(卷积Kernal核)
    DEFAULT_KERNEL_ALL: torch.tensor = torch.tensor(
        [[1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]]
    ).float().cuda()
    ## Kernel 核(sobel_x): 默认值模拟值
    DEFAULT_KERNEL_SOBEL_X: torch.tensor = torch.tensor(
        [[-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]]
    ).float().cuda()
    ## Kernel 核(sobel_x): 默认值模拟值 4x4 打分核
    DEFAULT_KERNEL_SOBEL_X_4x4: torch.tensor = torch.tensor(
        [[-1, 0, 0, 1],
        [-2, 0, 0, 2],
        [-2, 0, 0, 1],
        [-1, 0, 0, 1]]
    ).float().cuda()
    ## Kernel 核(sobel_y): 默认值模拟值
    DEFAULT_KERNEL_SOBEL_Y: torch.tensor = torch.tensor(
        [[-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]]
    ).float().cuda()
    ## 标准四邻域拉普拉斯
    KERNEL_LAPLACIAN = torch.tensor(
        [[ 0., -1.,  0.],
        [-1.,  4., -1.],
        [ 0., -1.,  0.]]
    ).float().cuda()
    ## 八邻域拉普拉斯（对斜向边缘更敏感）
    KERNEL_LAPLACIAN_8 = torch.tensor(
        [[-1., -1., -1.],
        [-1.,  8., -1.],
        [-1., -1., -1.]]
    ).float().cuda()
    ## 高斯模糊 3 x 3
    KERNEL_GAUSSIAN_3x3 = torch.tensor(
        [[1., 2., 1.],
        [2., 4., 2.],
        [1., 2., 1.]]
    ).float().cuda()
    ## 锐化核
    KERNEL_SHARPEN = torch.tensor(
        [[ 0., -1.,  0.],
        [-1.,  5., -1.],
        [ 0., -1.,  0.]]
    ).float().cuda()

    """模型测试训练出来的核"""
    MODEL_ORIGINAL_KERNEL_SOBEL_X = torch.tensor(
        [[-4.9055, -0.0160,  0.0066,  4.8773],
        [-9.7014, -0.0328,  0.0000,  9.5280],
        [-9.7882,  0.0400, -0.0130,  4.9351],
        [-4.8297, -0.0370,  0.0178,  4.8008]]
    ).float().cuda()