""" 这里是提供神经处理的数学库 """
## 系统头
import torch
import numpy

class Use_Math():
    """ 反正就是用来提供数学库的，想算什么集中在这里"""
    pass
    ## 均值计算(目前看起来好像并不需要)

    ## 归一化处理(返回无负数的归一结果)
    @staticmethod
    def normalize_matrix_by_image(origin_matrix: torch.tensor) -> torch.tensor:
        """ 根据 255 图像归一,不带负数，最小值减法归一化"""
        ## 归一化处理卷积
        result_min_num = origin_matrix.min()
        result_max_num = origin_matrix.max()
        normalization_matrix = (origin_matrix - result_min_num) / (result_max_num - result_min_num)
        ## 返回归一处理后的矩阵
        return normalization_matrix

    ## 归一化处理(返回有负数的归一结果)
    @staticmethod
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
    @staticmethod
    def matrix_by_z(origin_matrix: torch.tensor) -> torch.tensor:
        """ 归一化返回带负数的 z-s 归一"""
        #numpy_image: numpy.array = origin_matrix.cpu().numpy()
        ## 取均值
        mean_torch: torch.tensor = origin_matrix.mean()
        ## 取标准差
        sigma_torch = origin_matrix.std()
       
        ## 计算归一化结果(防止除0爆炸)
        matrix: torch.tensor = (origin_matrix - mean_torch) / (sigma_torch + 1e-8)
        matrix = matrix.cuda()

        return matrix

    ## z-socre处理(返回归一化后的，不带负数)
    @staticmethod
    def normalize_matrix_by_z(origin_matrix: torch.tensor) -> torch.tensor:
        """z-score处理，返回归一不带负数"""
        matrix = Use_Math.matrix_by_z(origin_matrix)
        ## 归一处理
        normalization_matrix = Use_Math.normalize_matrix_by_image(matrix).cuda()

        return normalization_matrix

    ## 手动矩阵梯度(loss与matrix)[未验证]
    @staticmethod
    def derivative_cal(
            softmax_matrix: torch.tensor,
            label: torch.tensor
        ):
        """ 手动矩阵梯度计算: 标量 ~ 矩阵 """
        size: int = softmax_matrix.shape[0]
        ## 数学推导出的最后简要结果(看不懂，但是结果这样写的)
        onehot = torch.zeros_like(softmax_matrix)
        onehot[torch.arange(size), label] = 1
        gard_logits_manual = (softmax_matrix - onehot) / size
        ## 返回梯度矩阵
        return gard_logits_manual

    ## 损失精度计算
    @staticmethod
    def loss_cal(logits: torch.tensor, label):
        """计算精度损失，需要标签""" 
        ## 用 logsumexp 防止 inf 爆炸
        logsum = torch.logsumexp(logits, dim=1)
        ## 对比计算返回loss
        selected_logit = logits[torch.arange(logits.shape[0]), label]
        loss = (-selected_logit + logsum).mean()      
        return loss
        
    ## 线性 Linear 处理(需要传入图像)(随机生成新的W)
    @staticmethod
    def linear(in_mask: torch.tensor, in_dim: int, out_dim: int) -> tuple:
        """ 线性 linear 生成 W + D， 返回元组"""
        ## 获得节点数量
        mask_length = in_mask.shape[0]
        ## 构建 W 特征矩阵(随机矩阵)
        feature_matrix: torch.tensor = torch.randn(
            in_dim, 
            out_dim, 
            requires_grad=True,
            device="cuda:0"
        ) * (1 / in_dim**0.5)
        ## 构建偏置
        offset: torch.tensor = torch.zeros(out_dim, device="cuda:0")

        ## y 特征值
        feature: torch.tensor = in_mask @ feature_matrix + offset
        ## 返回随机生成的 W + D 和 y
        return (feature, feature_matrix, offset)
        
        
    ## 线性 Linear 处理(自传参)
    @staticmethod
    def linear_self(
        in_mask: torch.tensor,
        feature_matrix: torch.tensor,
        offset: torch.tensor = torch.tensor([0]).float().cuda()
        ) -> torch.tensor:
        """ ## 线性 Linear 处理(自传参)"""
        ## 直接算出特征
        feature = in_mask @ feature_matrix + offset
        return feature

    ## 线性 Linear 处理，带维度控制
    @staticmethod
    def linear_self_dim(
        in_mask: torch.tensor,
        feature_matrix: torch.tensor,
        in_dim, out_dim,
        offset: torch.tensor = torch.tensor([0]).float().cuda()
        ) -> torch.tensor:
        """线性 Linear 处理，带维度控制"""
        ## 先获取处理后的Linear
        feature = in_mask @ feature_matrix + offset
        ## 行列转置
        feature = feature.reshape(feature.shape[0], 1)

        ## 维度控制
        W_cls = torch.randn(
            in_dim, 
            out_dim, 
            requires_grad=True, 
            device='cuda'
            ) * 0.01
        b_cls = torch.zeros(
            out_dim, 
            device='cuda',
            requires_grad=True
            )

        ## 计算需求维度
        logits = feature @ W_cls + b_cls
        return logits

    ## 线性第一层随机
    @staticmethod
    def linear_self_score(
        feature: torch.tensor,
        in_dim: int, out_dim: int,
        offset: torch.tensor = torch.tensor([0]).float().cuda()
        ) -> tuple:
        """ 这里是第一层随机器，对每一层计算"""

        ## 随机生成核并展开
        randn_kernel: torch.tensor = torch.randn(
            in_dim * out_dim,
            1, 
            requires_grad=True
            ).float().cuda()
        score_result =  feature @ randn_kernel + offset
        ## 返回第一层打分结果
        return (score_result, randn_kernel, score_result)

    ## 线性第一层随机(自定义核[展平核])
    @staticmethod
    def linear_self_score_kernel_flatten(
        feature: torch.tensor,
        custom_kernel: torch.tensor,
        offset: torch.tensor = torch.tensor([0]).float().cuda()
        ) -> tuple:
        """ 这里是第一层随机器，对每一层计算，自定义展平核,直接返回结果"""
    
        score_result =  feature @ custom_kernel + offset
        ## 返回第一层打分结果
        return score_result

    ## 生成标准概率
    @staticmethod
    def generate_standard_pro(matrix: torch.tensor) -> torch.tensor:
        """返回训练用的标准图像概率"""
        ## softmax计算
        matrix_max = matrix.max(dim=1, keepdim=True).values
        exp = torch.exp(matrix - matrix_max)
        probability = exp / exp.sum(dim=1, keepdim=True)
        return probability

    ## 生成标准标签(硬标签)
    @staticmethod
    def generate_standard_label(matrix: torch.tensor) -> torch.tensor:
        """传入概率生成标签"""
        ## 标签构造
        label_result = torch.argmax(matrix, dim=1)
        return label_result