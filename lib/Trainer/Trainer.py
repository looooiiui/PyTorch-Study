""" Trainer(训练) 库"""
## 系统库
import torch
## 自定义库
from lib.DefaultConst.DefaultConst      import DefaultConst
from lib.UseMath.UseMath                import Use_Math
from debug_system.debug_system          import Debug_System

## 固定节点大小(patch)
DEFAULT_PATCH_NODE_SIZE: int = 4
## 损失梯度前进距离
DEFAULT_FRONT_DISTANCE: float = 1

## 训练器主类
class Trainer():
    """ 训练器，用于训练模型 """
    ## 初始训练器
    def train_original(
            cnn_mask: torch.tensor, 
            node_size: int = DEFAULT_PATCH_NODE_SIZE,
            train_time: int = 10000
            ) -> torch.tensor:
        """基础图像训练器"""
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
        score_result_one = Use_Math.linear_self_score(tokens, node_size, node_size)
        ## 第二层
        score_result_second = Use_Math.linear(score_result_one[0], 1, 2)
        ## 获得第二次的变换
        logits = score_result_second[0]
        ## softmax计算
        second_max = logits.max(dim=1, keepdim=True)[0]
        exp_second = torch.exp(logits - second_max)
        probability = exp_second / exp_second.sum(dim=1, keepdim=True)

        ## 交叉计算损失 loss
        ## 先计算标准实例(生成标签)
        ## 标准kernel的生成标签计算
        standard_label = Use_Math.linear_self_dim(
            tokens, 
            DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4.reshape(node_size * node_size),
            in_dim=1, out_dim=2
            )
        ## 获得标签
        standard_pro = Use_Math.generate_standard_pro(standard_label)
        label = Use_Math.generate_standard_label(standard_pro)

        ## 这里第一层计算反向传播梯度(后续用于训练)
        feature_one: torch.tensor = score_result_one[1]
        feature_second: torch.tensor = score_result_second[1]
        # hand = Use_Math.derivative_cal(score_result_one[1], label)
        ## 梯度训练(去除图记录)[先算W]
        ## 训练(按照次数)
        for current_time in range(train_time):
            ## 一轮重新向前, 不然这个 torch 会改不了W也没有图路径
            logits = Use_Math.linear_self_score_kernel_flatten(tokens, feature_one)
            logits = Use_Math.linear_self(logits, feature_second)
            ## 损失度计算
            loss = Use_Math.loss_cal(logits, label)
    
            ## 这里计算反向传播梯度
            derivative_matrix_one, derivative_matrix_second = torch.autograd.grad(
                loss, 
                inputs=[feature_one, feature_second],
                )

            ## 更新数值
            with torch.no_grad():
                feature_one -= derivative_matrix_one * DEFAULT_FRONT_DISTANCE
                feature_second -= derivative_matrix_second * DEFAULT_FRONT_DISTANCE
                
            Debug_System.debug_log("训练器", f"当前训练loss: {loss.item()}")

        Debug_System.debug_log("训练器", f"训练结果W1: \n{feature_one.reshape(4, 4)}")
        Debug_System.debug_log("训练器", f"训练结果W2: \n{feature_second}")
        Debug_System.debug_log("训练器", "训练执行结束")

        ## 临时: 返回特征矩阵
        return_kernel = feature_one.reshape(4, 4).detach()
        return return_kernel


    ## 打分器，这里简单的先用 kernel 竖线核直接去打分