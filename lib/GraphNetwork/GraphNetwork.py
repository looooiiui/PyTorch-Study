""" GNN(图神经网络) 库"""
## 系统库
import torch
## 自定义库
from lib.UseMath.UseMath import Use_Math
from debug_system.debug_system import Debug_System

## 固定节点大小(patch)
DEFAULT_PATCH_NODE_SIZE: int = 4

## Kernel 核(sobel_x): 默认值模拟值 4x4 打分核
DEFAULT_KERNEL_SOBEL_X: torch.tensor = torch.tensor(
    [[-1, 0, 0, 1],
    [-2, 0, 0, 2],
    [-2, 0, 0, 1],
    [-1, 0, 0, 1]]
).float().cuda()
class Graph_Network():
    ## 获得 GNN 处理图像(不带 knn)，使用cnn输入
    def get_patch_gnn_matrix(
            cnn_mask: torch.tensor, 
            node_size: int = DEFAULT_PATCH_NODE_SIZE
            ) -> torch.tensor:
        """获得Patch节点重排GNN"""
        ## CNN 梯度图分割节点(patch token)
        rearr_matrix: torch.tensor = cnn_mask.unfold(
            dimension=0, 
            size=node_size,
            step=node_size
            ).unfold(
                dimension=1,
                size=node_size,
                step=node_size
            )
        ## 重排列，摊平 4x4
        flatten_matrix: torch.tensor = rearr_matrix.flatten(2)
        ## 将所有像素平摊
        height_f: int = flatten_matrix.shape[0]
        width_f: int = flatten_matrix.shape[1]
        ## 平摊到一维像素
        tokens = flatten_matrix.reshape(
            height_f * width_f,
            node_size * node_size
            )
        for i in range(100):
            """初始化执行一次随机权重"""
            ## 第一层变换
            score_result_one = Graph_Network.linear_self_score(tokens, node_size, node_size)
            ## 第二层
            score_result_second = Graph_Network.linear(score_result_one[0], 1, 2)
            ## 获得第二次的变换
            logits = score_result_second[0]
            ## softmax计算
            second_max = score_result_second[0].max(dim=1, keepdim=True)[0]
            exp_second = torch.exp(score_result_second[0] - second_max)
            probability = exp_second / exp_second.sum(dim=1, keepdim=True)

            ## 交叉计算损失 loss
            ## 先计算标准实例(生成标签)
            ## 标准kernel的生成标签计算
            standard_label = Graph_Network.linear_self_dim(
                tokens, 
                DEFAULT_KERNEL_SOBEL_X.reshape(node_size * node_size),
                in_dim=1, out_dim=2
                )
            ## 获得标签
            standard_pro = Graph_Network.generate_standard_pro(standard_label)
            label = Graph_Network.generate_standard_label(standard_pro)

            ## 用 logsumexp 防止 inf 爆炸
            logsum = torch.logsumexp(logits, dim=1)
            selected_logit = logits[torch.arange(logits.shape[0]), label]
            loss = (-selected_logit + logsum).mean()

        Debug_System.debug_log("GNN Patch", "训练执行结束")

        
        
    ## 线性 Linear 处理(需要传入图像)(随机生成新的W)
    def linear(in_mask: torch.tensor, in_dim: int, out_dim: int) -> tuple:
        """ 线性 linear 生成 W + D， 返回元组"""
        ## 获得节点数量
        mask_length = in_mask.shape[0]
        ## 构建 W 特征矩阵(随机矩阵)
        feature_matrix: torch.tensor = torch.randn(
            in_dim, 
            out_dim, 
            device="cuda:0"
        ) * (1 / in_dim**0.5)
        ## 构建偏置
        offset: torch.tensor = torch.zeros(out_dim, device="cuda:0")

        ## y 特征值
        feature: torch.tensor = in_mask @ feature_matrix + offset
        ## 返回随机生成的 W + D 和 y
        return (feature, feature_matrix, offset)
        
        
    ## 线性 Linear 处理(自传参)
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
        W_cls = torch.randn(in_dim, out_dim, device='cuda') * 0.01
        b_cls = torch.zeros(out_dim, device='cuda')

        ## 计算需求维度
        logits = feature @ W_cls + b_cls
        return logits

    ## 线性第一层随机
    def linear_self_score(
        feature: torch.tensor,
        in_dim: int, out_dim: int,
        offset: torch.tensor = torch.tensor([0]).float().cuda()
        ) -> tuple:
        """ 这里是第一层随机器，对每一层计算"""

        ## 随机生成核并展开
        randn_kernel: torch.tensor = torch.randn(in_dim * out_dim, 1).float().cuda()
        score_result =  feature @ randn_kernel + offset
        ## 返回第一层打分结果
        return (score_result, randn_kernel, score_result)

    ## 生成标准概率
    def generate_standard_pro(matrix: torch.tensor) -> torch.tensor:
        """返回训练用的标准图像概率"""
        ## softmax计算
        matrix_max = matrix.max(dim=1, keepdim=True).values
        exp = torch.exp(matrix - matrix_max)
        probability = exp / exp.sum(dim=1, keepdim=True)
        return probability

    ## 生成标准标签(硬标签)
    def generate_standard_label(matrix: torch.tensor) -> torch.tensor:
        """传入概率生成标签"""
        ## 标签构造
        label_result = torch.argmax(matrix, dim=1)
        return label_result

    ## 打分器，这里简单的先用 kernel 竖线核直接去打分