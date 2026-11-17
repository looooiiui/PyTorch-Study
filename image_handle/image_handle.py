"""
这里是提供给模型训练的图形工具库
主要提供读取的图像的矩阵，灰度图等
"""
import os
import numpy
import torch
import numpy
from PIL import Image
from pathlib import Path
from enum import Enum
## 自定义库
from debug_system.debug_system import Debug_System 

## 当前python绝对路径
THIS_FILE = Path(__file__).resolve()
SCRIPT_DIR = THIS_FILE.parent
PROJECT_ROOT = SCRIPT_DIR.parent
## 文件默认读取路径
DEFAULT_PICTURE_PATH: str = os.path.join(PROJECT_ROOT, "train_image")
## 默认归一化:硬数值归一值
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
        ## 感觉类型先判断转化类型
        if kind == Image_Kind.RGBNormal:
            image = Image.open(os.path.join(DEFAULT_PICTURE_PATH, file_name))
        elif kind == Image_Kind.Gray:
             image = Image.open(os.path.join(DEFAULT_PICTURE_PATH, file_name)).convert("L")
             
        ## 先转换为数组才能给torch.tensor处理
        image_numpy = numpy.array(image)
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

        ## 转化图像
        image_output = Image.fromarray((in_tensor.numpy() if image_device.type=="cpu" else in_tensor.cpu().numpy() * 255).astype("uint8"))
        image_output.save("feature_out.png")
        Debug_System.debug_log("图像处理器", "转化矩阵到图像完成")