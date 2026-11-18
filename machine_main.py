'''
测试 PyTorch 的GPU使用
用于测试机器学习的脚本
'''
## 外置库
import torch
import PIL
import matplotlib.pyplot as plt

## 自定义库
from image_handle.image_handle          import Image_Handle
from image_handle.image_handle          import Image_Kind
from lib.convolution.convolution        import Convolution
from lib.DefaultConst.DefaultConst      import DefaultConst
from lib.TestNetwork.TestNetwork        import TestNetwork
from lib.Graph_Network.Graph_Network    import Graph_Network
from lib.Trainer.Trainer                import Trainer
from debug_system.debug_system          import Debug_System

## 结果+其余模拟变量
matrix_cal_result: torch.tensor

## 程序入口，目前程序较小，未被使用
if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_image: torch.tensor = Image_Handle.load_training_gray_image("train_image.png", device, Image_Kind.Gray)
    gnn_standard_image: torch.tensor = Image_Handle.load_training_gray_image("standard_image.png", device, Image_Kind.Gray)
    ## 测试区
    train_feature: torch.tensor = Convolution.get_cnn_layer_minus(train_image)
    ## 获得 Trainer 处理
    # train_feature = Trainer.train_original(train_image)
    # result_feature = Convolution.get_convolution_layer_one_normalization(train_image, train_feature)
    # Image_Handle.convert_tensor_to_image(result_feature)
    gnn_result = Graph_Network.gnn_handle(train_feature, gnn_standard_image)

    ## GNN 简要测试区
    ## 折线可视化(feature_one_w)
    plt.figure(1)
    plt.plot(gnn_result[0], marker="o")
    plt.title("W: single channer input→16 channer output")
    plt.xlabel("hidden channel index")
    plt.ylabel("weight value")
    plt.grid(True)
    
    ## 折线可视化(feature_second_w)
    plt.figure(2)
    plt.plot(gnn_result[1], marker="o")
    plt.title("W: single channer input→16 channer probability(two pro)")
    plt.xlabel("probability index")
    plt.ylabel("probability")
    plt.grid(True)
    plt.show()
    Debug_System.debug_log("主控", "结束程序")
