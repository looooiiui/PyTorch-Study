"""这里是调试系统(简要)"""
## 系统库
from enum import Enum

class Debug_System:
    ## 调试类型
    class Debug_Kind(Enum):
        LOG = 1
        DEBUG = 2
        ERROR = 3

    ## 调试映射表
    debug_map = {
        Debug_Kind.LOG      : "普通日志",
        Debug_Kind.DEBUG    : "调试日志",
        Debug_Kind.ERROR    : "错误日志"
    }

    ## 调试选项
    debug_enable        = True
    is_debug: bool      = True
    is_log: bool        = True
    is_error: bool      = True
    ## 调试(没什么分类)
    def debug_log(location: str, message, kind: Debug_Kind = Debug_Kind.LOG):
        """
        检查调试状态
        检查各个调试类型
        """
        if not Debug_System.debug_enable:
            return
        if kind == Debug_System.Debug_Kind.LOG:
            ## 普通调试终止
            if not Debug_System.is_log:
                return
        if kind == Debug_System.Debug_Kind.DEBUG:
            ## 调试类型调试终止
            if not Debug_System.is_debug:
                return
        if kind == Debug_System.Debug_Kind.ERROR:
            ## 错误类型调试终止
            if not Debug_System.is_error:
                return

        ## 调试类型前置
        console_front: str = f"[ {Debug_System.debug_map[kind]} ]"
        """调试"""
        source_kind: str = f"[ {location} ]"
        debug_message: str = f"{console_front}{source_kind}: {message}"
        print(debug_message)
    