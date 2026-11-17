""" Trainer(训练) 库"""
## 系统库
import torch
## 自定义库
from lib.UseMath.UseMath import Use_Math
from debug_system.debug_system import Debug_System

## 固定节点大小(patch)
DEFAULT_PATCH_NODE_SIZE: int = 4
## 损失梯度前进距离
DEFAULT_FRONT_DISTANCE: float = 1

## Kernel 核(sobel_x): 默认值模拟值 4x4 打分核
DEFAULT_KERNEL_SOBEL_X: torch.tensor = torch.tensor(
    [[-1, 0, 0, 1],
    [-2, 0, 0, 2],
    [-2, 0, 0, 1],
    [-1, 0, 0, 1]]
).float().cuda()
class Trainer():
    ## 初始训练器
    def train_original(
            cnn_mask: torch.tensor, 
            node_size: int = DEFAULT_PATCH_NODE_SIZE,
            train_time: int = 10000
            ) -> torch.tensor:
        """获得Patch节点重排"""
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
        """初始化执行一次随机权重"""
        ## 第一层变换
        score_result_one = Trainer.linear_self_score(tokens, node_size, node_size)
        ## 第二层
        score_result_second = Trainer.linear(score_result_one[0], 1, 2)
        ## 获得第二次的变换
        logits = score_result_second[0]
        ## softmax计算
        second_max = logits.max(dim=1, keepdim=True)[0]
        exp_second = torch.exp(logits - second_max)
        probability = exp_second / exp_second.sum(dim=1, keepdim=True)

        ## 交叉计算损失 loss
        ## 先计算标准实例(生成标签)
        ## 标准kernel的生成标签计算
        standard_label = Trainer.linear_self_dim(
            tokens, 
            DEFAULT_KERNEL_SOBEL_X.reshape(node_size * node_size),
            in_dim=1, out_dim=2
            )
        ## 获得标签
        standard_pro = Trainer.generate_standard_pro(standard_label)
        label = Trainer.generate_standard_label(standard_pro)

        ## 这里第一层计算反向传播梯度(后续用于训练)
        feature_one: torch.tensor = score_result_one[1]
        feature_second: torch.tensor = score_result_second[1]
        # hand = Trainer.derivative_cal(score_result_one[1], label)
        ## 梯度训练(去除图记录)[先算W]
        ## 训练(按照次数)
        for current_time in range(train_time):
            ## 一轮重新向前, 不然这个 torch 会改不了W也没有图路径
            logits = Trainer.linear_self_score_kernel_flatten(tokens, feature_one)
            logits = Trainer.linear_self(logits, feature_second)
            ## 损失度计算
            loss = Trainer.loss_cal(logits, label)
    
            ## 这里计算反向传播梯度
            derivative_matrix_one, derivative_matrix_second = torch.autograd.grad(
                loss, 
                inputs=[feature_one, feature_second],
                )

            ## 更新数值
            with torch.no_grad():
                feature_one -= derivative_matrix_one * DEFAULT_FRONT_DISTANCE
                feature_second -= derivative_matrix_second * DEFAULT_FRONT_DISTANCE

            Debug_System.debug_log("训练器", f"当前训练loss: {loss}")

        Debug_System.debug_log("训练器", f"训练结果W: {feature_one.reshape(4, 4)}")
        Debug_System.debug_log("训练器", "训练执行结束")

        ## 临时: 返回特征矩阵
        return_kernel = feature_one.reshape(4, 4).detach()
        return return_kernel

    ## 手动矩阵梯度(loss与matrix)[未验证]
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
    def loss_cal(logits: torch.tensor, label):
        """计算精度损失，需要标签""" 
        ## 用 logsumexp 防止 inf 爆炸
        logsum = torch.logsumexp(logits, dim=1)
        ## 对比计算返回loss
        selected_logit = logits[torch.arange(logits.shape[0]), label]
        loss = (-selected_logit + logsum).mean()      
        return loss
        
    ## 线性 Linear 处理(需要传入图像)(随机生成新的W)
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