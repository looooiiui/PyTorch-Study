"""这里用来测试 CNN 到 GNN 中间各种各样的图像处理形式的 """
## 系统库
import torch
## 自定义库
from lib.DefaultConst.DefaultConst import DefaultConst
from lib.convolution.convolution import Convolution

## 默认CNN核尺寸
DEFAULT_SPRITE_SIZE: int = 3

## 测试图像网络
class TestNetwork():
    """ 测试网络 """
    ## 图像归一处理
    def normalize_matrix_by_image(origin_matrix: torch.tensor) -> torch.tensor:
        """ 根据 255 图像归一"""
        ## 归一化处理卷积
        result_min_num = origin_matrix.min()
        result_max_num = origin_matrix.max()
        normalization_matrix = (origin_matrix - result_min_num) / (result_max_num - result_min_num)
        ## 返回归一处理后的矩阵
        return normalization_matrix

    """ 
    卷积配合中心信息留存网络 
    中心 3 x 3 获得邻居信息
    带原图拼接
    原图信息 (非运行递归邻居信息)
    """
    def get_convolution_center_network_image(
            picture_mask: torch.tensor, 
            kernel: torch.tensor = DefaultConst.DEFAULT_KERNEL_SOBEL_X
        ) -> torch.tensor:
        ## 补充边缘(Padding)
        ker_height, ker_width = kernel.shape
        pad_top = ker_height // 2
        pad_bottom = ker_height // 2
        pad_left  = ker_height // 2
        pad_right = ker_height // 2

        """ 第一步处理原图 """
        ## padding 补充边缘
        picture_mask = torch.nn.functional.pad(
            picture_mask,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0.0
        )

        ## 使用默认 Kernerl核做运算,获得窗口集合
        matrix_windows_set: torch.tensor = picture_mask.unfold(
            dimension=0, 
            size=DEFAULT_SPRITE_SIZE, 
            step=1
            ).unfold(
                dimension=1, 
                size=DEFAULT_SPRITE_SIZE, 
                step=1
                )
        ## 展平矩阵计算第一层卷积
        matrix_windows_dimension_one: torch.tensor = matrix_windows_set.flatten(-2, -1)
        matrix_kernel_dimension_one: torch.tensor = kernel.flatten()
        ## 需要图像展平矩阵先乘，否则kernel展平矩阵无法乘到图像展平矩阵
        convolution_step_one: torch.tensor = matrix_windows_dimension_one @ matrix_kernel_dimension_one

        """ 第二步处理处理后的原图的中心 """
        ## 处理中心信息，将 3 x 3 的中心信息集中在中心
        ## 先对结果图像补齐边缘
        padded_image: torch.tensor = torch.nn.functional.pad(
            convolution_step_one,
            [1, 1, 1, 1],
            "constant",
            value=0.0
            )
        ## 取出 3 x 3 矩阵
        windows: torch.tensor = padded_image.unfold(0, size=3, step=1)
        windows = windows.unfold(1, size=3, step=1)
        ## 对 3 x 3 矩阵，每一个求中心(去除自己)
        center_result = windows.sum(dim=(-2, -1))
        center_result = center_result - convolution_step_one

        ## 原图和中心图同时做归一(不带负数)
        convolution_step_one_nor = TestNetwork.normalize_matrix_by_image(convolution_step_one)
        center_result_nor = TestNetwork.normalize_matrix_by_image(center_result)
        ## 归一化结果相加
        normalization_matrix = convolution_step_one + center_result_nor
        normalization_matrix = TestNetwork.normalize_matrix_by_image(normalization_matrix)
        ## 返回归一处理后的矩阵
        return normalization_matrix

    ## GNN图像处理测试
    def get_gnn_matrix(
            picture_mask: torch.tensor,
        ):
        """
        这里测试手写的GNN
        使用CNN先第一步处理
        """
        cnn_handle_image: torch.tensor = Convolution.get_convolution_layer_one_normalization(picture_mask)