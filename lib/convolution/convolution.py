"""这里是手写提供的卷积库"""
import torch
## 自定义库
from debug_system.debug_system import Debug_System
from lib.DefaultConst.DefaultConst import DefaultConst
from lib.UseMath.UseMath import Use_Math

DEFAULT_SPRITE_SIZE: int = 3

## 核心Convolution类
class Convolution:
    """目前看起来卷积库并不需要什么初始化"""
    def __init__(self):
        pass
    
    ## 第一层原始卷积(Kernel核与图像矩阵卷积)
    def get_convolution_layer_one(
            ## 输入图像
            picture_mask: torch.tensor, 
            ## 输入卷积核
            kernel: torch.tensor = DefaultConst.DEFAULT_KERNEL_SOBEL_X
        ) -> torch.tensor:
        """第一层卷积计算，初始化卷积模拟"""
        ## 补充边缘(Padding)按照核的大小补充，防止特征输出缩小
        ker_height, ker_width = kernel.shape
        pad_top = ker_height // 2
        pad_bottom = ker_height // 2
        pad_left  = ker_width // 2
        pad_right = ker_width // 2


        ## padding 补充边缘(这里就是对周围一圈都补上面算出的数字，得到补充后的矩阵)
        picture_mask = torch.nn.functional.pad(
            picture_mask,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0.0
        )

        ## 对补充后的图像做滑动窗口Kernel卷积计算
        ## unfold 函数用于将输入张量沿指定维度展开为滑动窗口的形式，这样可以方便地进行卷积操作。
        matrix_windows_set: torch.tensor = picture_mask.unfold(
            dimension=0, 
            size=ker_height, 
            step=1
            ).unfold(
                dimension=1, 
                size=ker_width, 
                step=1
                )
        ## 展平最后两维矩阵,用于矩阵乘法计算卷积
        matrix_windows_dimension_one: torch.tensor = matrix_windows_set.flatten(-2, -1)
        ## 展平Kernel核，用于矩阵乘法计算卷积
        matrix_kernel_dimension_one: torch.tensor = kernel.flatten()
        ## 由于滑动窗口是更高维度的矩阵，含有很多与kernel相同大小的矩阵，需要图像展平矩阵先乘，否则kernel展平矩阵无法乘到图像展平矩阵
        convolution_result: torch.tensor = matrix_windows_dimension_one @ matrix_kernel_dimension_one
        return convolution_result

    ## 第一层卷积，带负数(使用z-score)
    def get_cnn_layer_minus(
        picture_mask: torch.tensor, 
        kernel: torch.tensor = DefaultConst.DEFAULT_KERNEL_SOBEL_X 
    ) -> torch.tensor:
        """带负数的第一层卷积，使用 z-score"""
        ## 获得原始卷积输出
        original_result: torch.tensor = Convolution.get_convolution_layer_one(picture_mask)
        ## 使用带负数的归一化处理
        matrix: torch.tensor = Use_Math.matrix_by_z(original_result)
        return matrix

        ## 第一层卷积，带负数(使用z-score)，归一
    def get_cnn_normalization_layer_minus(
        picture_mask: torch.tensor, 
        kernel: torch.tensor = DefaultConst.DEFAULT_KERNEL_SOBEL_X 
    ) -> torch.tensor:
        """带负数的第一层卷积，使用 z-score, 归一"""
        ## 获得原始卷积输出
        original_result: torch.tensor = Convolution.get_convolution_layer_one(picture_mask)
        ## 使用带负数的归一化处理
        matrix: torch.tensor = Use_Math.normalize_matrix_by_z(original_result)
        return matrix

    ## 第一层卷积，padding处理
    def get_convolution_layer_one_normalization(
            picture_mask: torch.tensor, 
            kernel: torch.tensor = DefaultConst.DEFAULT_KERNEL_SOBEL_X
        ) -> torch.tensor:
        """第一层卷积计算，归一化处理(正向留存)带Padding"""
        result_image: torch.tensor = Convolution.get_convolution_layer_one(picture_mask, kernel)
        normalization_matrix: torch.tensor = Use_Math.normalize_matrix_by_image(result_image)

        ## 返回归一处理后的矩阵
        return normalization_matrix

    """第一层卷积，多通道(单图片)原图通道输出"""
    def get_convolution_layer_one_multi_channel(
            image: torch.tensor,
            kernels: torch.tensor = torch.stack(
                [torch.stack(
                    [DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                     DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                     DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
                     DefaultConst.DEFAULT_KERNEL_ALL]
                )]
            )
        ):
        """
        多通道卷积
        @param image: 输入图像集合或者图像
        @param kernels: 卷积核集合 
        """
        ## 获得输入通道以及输出通道等基本信息
        img_height, img_width, channel_in = image.shape
        channel_out, ker_cha_in, ker_height, ker_width = kernels.shape
        ## 检查通道是否符合要求
        assert ker_cha_in == channel_in, "Kernel单核输入通道数量与图像输入通道(信号路数)不一致"
        assert ker_height == ker_width, "Kernel单核高度和宽度不一致"

        ## 拆分出每一个通道的单独的 tensor
        ## 最终图像结果
        result_image = torch.zeros_like(image)

        ## 拆分每一个通道，然后单独处理kernel核
        for channel in range(channel_in):
            ## 获取单独通道
            single_channel_image = image[..., channel]
            single_channel_image = single_channel_image
            ## 对单通道做一次卷积
            single_convolution_result = Convolution.get_convolution_layer_one_normalization(
                single_channel_image,
                kernel=kernels[0, channel]
            )
            ## 替换算出的通道
            single_convolution_result = single_convolution_result
            result_image[:, :, channel] = single_convolution_result

        Debug_System.debug_log("多通道卷积", f"多通道卷积结果: {result_image}")

        return result_image

    """卷积计算，多通道单图片带权重计算"""
    def get_convolution_multi_channel_grey(
            ## 输入的原图像(这里原本是多通道的图像输入，当然这里直接用一个图输入了，单通道)
            image: torch.tensor,
            ## 4个通道各自的核，当然可以随便选，选哪个都行
            kernels: torch.tensor = torch.stack(
                [DefaultConst.DEFAULT_KERNEL_SOBEL_X,
                 DefaultConst.DEFAULT_KERNEL_SOBEL_Y,
                 DefaultConst.KERNEL_GAUSSIAN_3x3,
                 DefaultConst.DEFAULT_KERNEL_ALL
                 ]
            ),
            ## 权重(也是直接写好的，当然可以随便选，选哪个都行)
            weights: torch.tensor = torch.tensor(
                [0.3, 0.7, 1.0, 1.0]
            ).float().cuda()
    ):
        """
        多通道卷积，单通道输出融合，带权重
        @param image: 输入图像矩阵
        @param kernels: 对应类型的kernel核
        @param weight: 通道对应权重
        当然这里输出的就是单通道，所有通道融合到同一个位置，出灰度图
        """
        ## 获得输入通道以及输出通道等基本信息
        img_height, img_width, channel_in = image.shape
        ker_cha_in, ker_height, ker_width = kernels.shape
        weight_channel = weights.shape[0]
        ## 检查通道是否符合要求
        assert ker_cha_in == channel_in, "Kernel单核输入通道数量与图像输入通道(信号路数)不一致"
        assert ker_height == ker_width, "Kernel单核高度和宽度不一致"
        assert weight_channel == channel_in, "权重通道数量与图像输入通道不一致"
        ## 单通道结果函数(也就是全部核融合到同一个像素点)
        result_image = torch.zeros(img_height, img_width).float().cuda()
        
        ## 拆分每一个通道，然后单独处理kernel核
        for channel in range(channel_in):
            ## 获取单独通道
            single_channel_image = image[..., channel]
            single_channel_image = single_channel_image
            ## 对单通道做一次卷积
            single_convolution_result = Convolution.get_convolution_layer_one_normalization(
                single_channel_image,
                kernel=kernels[channel]
            )
            ## 替换算出的通道(直接按照权重加到对应的像素点上)
            single_convolution_result = single_convolution_result
            result_image[:, :] += weights[channel] * single_convolution_result

        ## 结果再次归一化处理(这个就是上文数学库的那个归一化函数，这里直接写了)
        result_min = result_image.min()
        result_max = result_image.max()
        result_image = (result_image - result_min) / (result_max - result_min)

        return result_image


    """第二层卷积计算，多通道"""
    def get_convolution_layer_second(picture_mask: torch.tensor):
        pass