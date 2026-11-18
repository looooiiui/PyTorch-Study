""" GNN 图像类型处理库 """
## 导入外置库
import torch
## 自定义库导入
from lib.UseMath.UseMath                import Use_Math
from lib.DefaultConst.DefaultConst      import DefaultConst
from debug_system.debug_system          import Debug_System

## 默认数据
## 基础节点范围
DEFAULT_NODE_SIZE: int = 4
## 基础节点连接范围
DEFAULT_NODE_CONNECT_RANGE: int = 5
## 基础学习率
DEFAULT_FRONT_DISTANCE = 1e-1

## GNN 主要类
class Graph_Network():
    """GNN 主要实现类"""
    def gnn_handle(
            cnn_mask: torch.tensor,
            standard_mask: torch.tensor,
            train_time: int = 10000,
            node_size: int = DEFAULT_NODE_SIZE
        ):
        """ 返回GNN处理图像,输入需要学习的图，标准图，节点划分的大小 """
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
        
        ## KNN 建图，邻接矩阵
        ## 展平向量节点 [h*w, node_size**2]
        flatten_matrix: torch.tensor = rearr_matrix.flatten(2)
        # height_flatten, width_flatten, node_len = flatten_matrix.shape
        # flatten_matrix = flatten_matrix.reshape(height_flatten * width_flatten, node_len)
        ## 边矩阵构建
        edge_index = Graph_Network.knn_edge_windows_general(flatten_matrix)
        ## 初始特征，使用训练器的CNN第一层初始化特征
        ## 展平矩阵送入X生成器
        flatten_rearr_matrix: torch.tensor = rearr_matrix.flatten(2)
        flatten_rearr_matrix = flatten_rearr_matrix.flatten(0, 1)
        original_feature = Use_Math.linear_self(
            flatten_rearr_matrix,
            DefaultConst.DEFAULT_KERNEL_SOBEL_X_4x4.flatten(0)
            )
        
        ## 归一原特征 X (这里是 mean()与std() 相近与归一函数)
        original_feature = Use_Math.matrix_by_z(original_feature)
        ## 固定特征(首先处理原图像edge_index，方便与X相乘)
        src_node, tar_node = edge_index
        ## 取出 X 特征中源节点的特征
        message = original_feature[src_node]
        ## 累加
        out = torch.zeros_like(original_feature)
        out = out.scatter_add(
            dim=0,
            index=tar_node.expand_as(message),
            src=message
            ).reshape(out.shape[0], 1)
        
        ## 随机初始化训练特征W
        ## 第一层W特征
        randn_generate: tuple = Use_Math.linear(out, 1, 16)
        ## 第二层概率预测
        randn_generate_second: tuple = Use_Math.linear(randn_generate[0], 16, 2)
        probability: torch.tensor = Use_Math.generate_standard_pro(randn_generate_second[0])
        ## 标准图标签生成
        rearr_standard: torch.tensor = standard_mask.unfold(
            dimension=0, 
            size=node_size,
            step=node_size
            ).unfold(
                dimension=1,
                size=node_size,
                step=node_size
            )
        ## 展平标签图到[N, 16]
        flatten_standard = rearr_standard.flatten(2).flatten(0, 1)
        ## 展平标签图到[N]
        flatten_label = flatten_standard.any(dim=1).long()
        ## 获得随机生成的两层 W
        feature_one = randn_generate[1]
        feature_second = randn_generate_second[1]

        ## 梯度训练(去除图记录)[先算W]
        ## 训练(按照次数)
        for current_time in range(train_time):
            ## 一轮重新向前, 不然这个 torch 会改不了W也没有图路径
            logits = Use_Math.linear_self_score_kernel_flatten(out, feature_one)
            logits = Use_Math.linear_self(logits, feature_second)
            ## 损失度计算
            loss = Use_Math.loss_cal(logits, flatten_label)
    
            ## 这里计算反向传播梯度
            derivative_matrix_one, derivative_matrix_second = torch.autograd.grad(
                loss, 
                inputs=[feature_one, feature_second],
                )

            ## 更新数值
            with torch.no_grad():
                feature_one -= derivative_matrix_one * DEFAULT_FRONT_DISTANCE
                feature_second -= derivative_matrix_second * DEFAULT_FRONT_DISTANCE
                
            Debug_System.debug_log("GNN(KNN)不归一", f"当前训练loss: {loss.item()}")

        Debug_System.debug_log("GNN(KNN)不归一训练器", f"训练结果W1: \n{feature_one.reshape(4, 4)}")
        Debug_System.debug_log("GNN(KNN)不归一", f"训练结果W2: \n{feature_second}")
        Debug_System.debug_log("GNN(KNN)不归一", "训练执行结束")

        ## 临时返回第一层 W
        result_feature_one = feature_one.detach().cpu().squeeze()
        result_feature_second = feature_second.detach().cpu().squeeze()
        return (result_feature_one, result_feature_second)

    ## 计算向量之间的欧式距离，输入: matrix.size() = [N, 1]
    ## 废弃，过于庞大
    def Euc_Distance_cal_edge_index(matrix: torch.tensor):
        """ 计算向量之间的欧式距离， 返回edge_index """
        ## 获得节点数量
        node_size: int = matrix.shape[0]
        ## 获取节点维度
        node_pos_size: int = matrix.shape[1]
        ## 获得节点距离平方
        normalize_square = (matrix**2).sum(dim=1, keepdim=True)

    ## 计算向量之间的欧式距离，输入: [H, W, size]
    def knn_edge_windows_general(
            matrix: torch.tensor,
            max_select: int = 12,
            connect_max_dis: int = DEFAULT_NODE_CONNECT_RANGE,
            device: str = "cuda:0"
        ) -> torch.tensor:
        """ 计算节点之间的欧式距离并返回 connect_max_dis**2 edge_index """
        node_size_height:   int   = matrix.shape[0]
        node_size_width:    int   = matrix.shape[1]
        node_size_dim:      int   = matrix.shape[2]

        ## 放到GPU中(虽然说可能输入的时候就已经在里面了)
        matrix = matrix.to(device)
        ## 展平所有节点，为后续候选建立候选特征
        flatten_matrix = matrix.reshape(-1, node_size_dim)

        ## 设置偏移矩阵(这里直接是矩阵，不压扁)
        offset_normal_dis   = connect_max_dis // 2
        offset_in           = -offset_normal_dis
        offset_out          = offset_normal_dis

        ## 偏移矩阵
        ## 偏移矩阵
        offset: list = []
        for offset_h in range(offset_in, offset_out + 1):
            for offset_w in range(offset_in, offset_out +1):
                ## 不包含自身位置
                if offset_w == 0 and offset_h == 0:
                    continue
                ## 窗口内添加对应偏移
                offset.append((offset_h, offset_w))
        ## torch.tensor 建立高度与宽度偏移(这里是为了建立坐标系的)
        distance_h: torch.tensor = torch.tensor([o[0] for o in offset]).cuda()
        distance_w: torch.tensor = torch.tensor([o[1] for o in offset]).cuda()

        ## 网格坐标(直接根据全图大小建立全图尺寸)
        height_grid, width_grid = torch.meshgrid(
            torch.arange(node_size_height, device=device),
            torch.arange(node_size_width, device=device),
            indexing="ij"
        )

        node_id_grid = height_grid * node_size_width + width_grid   
        ## 原版本内存占用过大
        # ## 全局网格加上坐标偏移(候选位置)=[h, w, +select_pos(单个节点候选位置是一个矩阵)]
        # ## 这里是所有可能的坐标偏移，带负数
        # select_height = height_grid.unsqueeze(-1) + distance_h.unsqueeze(0).unsqueeze(0)
        # select_width = width_grid.unsqueeze(-1) + distance_w.unsqueeze(0).unsqueeze(0) 

        # ## 窗口掩码(去除不合常理的位置)[四个条件同时成立]
        # valid_mask = (select_height >= 0) & (select_height < node_size_height) & (select_width >= 0) & (select_width < node_size_width)
        # ## 候选ID，反应一维中的位置坐标(这里由于是矩阵，所以比较大)
        # candidate_id = select_height * node_size_width + select_width
        # ## 候选平摊状态
        # candidate_id_flag = candidate_id.reshape(-1)
        
        ## 最终计算结果放这里
        result_distance         = []
        result_candidate_id     = []
        result_mask             = []

        ## 全通道单独计算
        for offset_h, offset_w in offset:
            ## 全局坐标(加上偏移坐标,每次循环只加一次，单次循环)
            node_height = height_grid + offset_h
            node_width = width_grid + offset_w 

            ## 窗口掩码
            valid = (node_height >= 0) & (node_height < node_size_height) & (node_width >= 0) & (node_width < node_size_width)
            ## 候选 ID(单个维度)
            candidate_id = node_height * node_size_width + node_width
            ## 初始化向量特征(先全部用 inf 填充)
            current_distance = torch.full(
                (node_size_height, node_size_width), 
                float("inf"),
                device=device,
                )
            ## 合法位置选择(用valid)
            valid_id = candidate_id[valid]
            valid_feature = flatten_matrix[valid_id]
            ## 拿到中心位置(合法原矩阵位置)
            center_valid_feature = matrix[valid]
            ## 欧几里得距离，求最近 K 个节点
            distance = torch.norm(center_valid_feature - valid_feature, p=2, dim=1)
            ## 有效节点加入距离计算
            current_distance[valid] = distance
            ## 维度加入总维度
            result_distance.append(current_distance)
            result_candidate_id.append(candidate_id)
            result_mask.append(valid)

        ## 最终需要构建 edge_index 表格
        ## 堆叠周围范围内的算出的距离结果
        result_distance = torch.stack(result_distance, dim=-1)
        result_candidate_id = torch.stack(result_candidate_id, dim=-1)
        result_mask = torch.stack(result_mask, dim=-1)

        ## 平铺处理获得 edge_index
        ## 获得最大的要求的 max_select 个邻居的值和位置
        top_max_value, top_max_index = torch.topk(
            result_distance, 
            k=max_select, 
            largest=False
        )
        ## 拿到符合要求的邻居(索引)
        select_candidate_id = torch.gather(
            result_candidate_id, 
            dim=-1, 
            index=top_max_index
        )
        ## 拿到原图对应的邻居坐标(中心坐标)
        source_id = node_id_grid.unsqueeze(-1).expand(
            node_size_height,
            node_size_width,
            max_select
            )
        ## 摊平拿到源和距离和有效边(也就是对应源和目的),摊平方便后续构建 edge_index
        ## 这里取出对应的最小的数的索引即可(一定要一一对应)
        source          = source_id.reshape(-1)
        dist            = select_candidate_id.reshape(-1)
        valid_edge      = torch.gather(result_mask, dim=-1, index=top_max_index)

        ## 构建edge_index(有效边展平取值)
        source  = source[valid_edge.reshape(-1)]
        dist    = dist[valid_edge.reshape(-1)]
        ## 构建edge_index
        edge_index = torch.stack([source, dist], dim=0)

        return edge_index


        
