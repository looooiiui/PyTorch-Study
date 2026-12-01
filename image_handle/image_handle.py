"""
这里是提供给模型训练的图形工具库
主要提供读取的图像的矩阵，灰度图等
"""
## 系统os库用于文件路径处理
import os
## numpy库用于转化torch.tensor为普通numpy.array，才可以重新图形化并输出；同时也是中间转换 PIL矩阵到 Tensor的工具
import numpy
## 这个是torch库，最后输出的矩阵类型是 torch.tensor
import torch
## 图像库，用于读取图像
from PIL import Image
## 这个是用来获取当前脚本的路径的
from pathlib import Path
## 枚举类型，用来确认读取图像的类型是灰度图还是RGB图
from enum import Enum
## 自定义库(调试库)
from debug_system.debug_system import Debug_System 

## 当前python绝对路径
THIS_FILE = Path(__file__).resolve()
SCRIPT_DIR = THIS_FILE.parent
PROJECT_ROOT = SCRIPT_DIR.parent
## 文件默认读取路径
DEFAULT_PICTURE_PATH: str = os.path.join(PROJECT_ROOT, "train_image")
## 默认归一化:硬数值归一值，也就是给图像归一化到0-1之间的数值
DEFAULT_NORMALIZATION: int = 255

"""图像类型枚举"""
class Image_Kind(Enum):
    RGBNormal = 0
    Gray = 1

class Image_Handle:
    """目前看起来图形库好像不需要什么属性"""
    def __init__(self):
        pass

    """返回读取文件矩阵"""
    def load_training_gray_image(file_name: str, device: torch.device, kind: Image_Kind) -> torch.tensor:
        image: Image
        ## 根据类型先判断转化类型
        if kind == Image_Kind.RGBNormal:
            ## 是RGB图直接读取
            image = Image.open(os.path.join(DEFAULT_PICTURE_PATH, file_name))
        elif kind == Image_Kind.Gray:
             ## 如果是灰度图则转化为灰度图
             image = Image.open(os.path.join(DEFAULT_PICTURE_PATH, file_name)).convert("L")
             
        ## 先将图像转换为numpy数组才能给torch.tensor处理
        image_numpy = numpy.array(image)
        ## 归一化获得的矩阵
        image_tensor = torch.tensor(image_numpy, dtype=torch.float32)/DEFAULT_NORMALIZATION
        ## 搬运数据到设备上
        image_tensor = image_tensor.to(device)
        return image_tensor

    """将矩阵图像重新处理回图像，用于可视化训练结果"""
    def convert_tensor_to_image(in_tensor: torch.tensor):
        ## 判空
        if in_tensor == None:
            Debug_System.debug_log("图像处理", "当前转换图像为空")
            return
            
        ## 设备类型
        image_device: torch.device = in_tensor.device

        ## 转化图像(这里是将矩阵转化为图像，注意这里的矩阵是归一化后的矩阵，所以需要乘以255，而且是用cpu设备的tensor转换为numpy数组才能转化为图像，GPU设备的tensor不能直接转化为numpy)
        image_output = Image.fromarray((in_tensor.numpy() if image_device.type=="cpu" else in_tensor.cpu().numpy() * 255).astype("uint8"))
        ## 保存处理后的图像
        image_output.save("feature_out.png")
        Debug_System.debug_log("图像处理器", "转化矩阵到图像完成")