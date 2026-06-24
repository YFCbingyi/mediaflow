"""统一日志工具模块。

提供 MediaFlow 项目中所有模块的统一日志配置和获取函数。
所有模块应通过 get_logger(__name__) 获取 logger 实例，确保日志名称一致。
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger 实例。

    自动按模块名命名 logger，方便定位日志来源。
    日志级别由全局配置或 CLI 的 --verbose 参数控制。

    Args:
        name: 模块名，通常传入 __name__

    Returns:
        配置好的 Logger 实例
    """
    return logging.getLogger(name)


def setup_logging(verbose: bool = False) -> None:
    """配置全局日志输出。

    设置统一的日志格式和输出目标。verbose=True 时输出 DEBUG 级别日志。

    Args:
        verbose: 是否开启详细日志（DEBUG 级别）
    """
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    # 避免重复添加 handler
    if not root_logger.handlers:
        root_logger.addHandler(handler)
    else:
        root_logger.handlers[0].setLevel(level)
        root_logger.handlers[0].setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
