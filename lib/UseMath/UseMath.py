""" 这里是提供神经处理的数学库 """
## 系统头
import torch
import numpy

class Use_Math():
    """ 反正就是用来提供数学库的，想算什么集中在这里"""
    pass
    ## 均值计算(目前看起来好像并不需要)

    ## 归一化处理(返回无负数的归一结果)
    def normalize_matrix_by_image(origin_matrix: torch.tensor) -> torch.tensor:
        """ 根据 255 图像归一,不带负数，最小值减法归一化"""
        ## 归一化处理卷积
        result_min_num = origin_matrix.min()
        result_max_num = origin_matrix.max()
        normalization_matrix = (origin_matrix - result_min_num) / (result_max_num - result_min_num)
        ## 返回归一处理后的矩阵
        return normalization_matrix

    ## 归一化处理(返回有负数的归一结果)
    def normalize_matrix_minus_by_image(origin_matrix: torch.tensor) -> torch.tensor:
        """ 根据 255 图像归一,带负数，最小值减法，2x-1"""
        ## 归一化处理卷积
        result_min_num = origin_matrix.min()
        result_max_num = origin_matrix.max()
        normalization_matrix = (origin_matrix - result_min_num) / (result_max_num - result_min_num)
        normalization_matrix = 2 * normalization_matrix - 1
        ## 返回归一处理后的矩阵
        return normalization_matrix

    ## z-socre处理(返回带负数的 Z-socre )
    def matrix_by_z(origin_matrix: torch.tensor) -> torch.tensor:
        """ 归一化返回带负数的 z-s 归一"""
        #numpy_image: numpy.array = origin_matrix.cpu().numpy()
        ## 取均值
        mean_torch: torch.tensor = origin_matrix.mean()
        ## 取标准差
        sigma_torch = origin_matrix.std()
       
        ## 计算归一化结果
        matrix: torch.tensor = (origin_matrix - mean_torch) / sigma_torch
        matrix.cuda()

        return matrix

    ## z-socre处理(返回归一化后的，不带负数)
    def normalize_matrix_by_z(origin_matrix: torch.tensor) -> torch.tensor:
        """z-score处理，返回归一不带负数"""
        matrix = Use_Math.matrix_by_z(origin_matrix)
        ## 归一处理
        normalization_matrix = Use_Math.normalize_matrix_by_image(matrix).cuda()

        return normalization_matrix
        