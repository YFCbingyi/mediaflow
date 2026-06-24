"""文件工具模块。

提供文件存在性校验、格式校验、批量文件查找、输出目录创建等工具函数。
"""

import glob as _glob
import logging
import os
from typing import List

from src.utils.config import config

logger = logging.getLogger(__name__)


def validate_file_exists(filepath: str) -> bool:
    """校验文件是否存在。

    Args:
        filepath: 文件路径

    Returns:
        文件存在时返回 True

    Raises:
        FileNotFoundError: 文件不存在时抛出包含路径的中文异常
    """
    if not os.path.exists(filepath):
        logger.debug(f"文件不存在：{filepath}")
        raise FileNotFoundError(f"文件不存在，请检查路径是否正确：{filepath}")
    if not os.path.isfile(filepath):
        logger.debug(f"路径不是有效文件：{filepath}")
        raise FileNotFoundError(f"路径不是有效的文件：{filepath}")
    return True


def validate_file_format(filepath: str, allowed_formats: set | None = None) -> bool:
    """校验文件格式是否在白名单中。

    如果未指定 allowed_formats，则使用全局配置中的全部支持格式。
    支持的文件扩展名不区分大小写。

    Args:
        filepath: 文件路径
        allowed_formats: 允许的格式集合（扩展名不含前导点），为 None 时使用全局配置

    Returns:
        格式在白名单中时返回 True

    Raises:
        ValueError: 格式不在白名单中时抛出包含支持格式列表的中文异常
    """
    ext = get_file_format(filepath)
    if allowed_formats is None:
        allowed_formats = config.all_formats

    if ext not in allowed_formats:
        supported_list = ", ".join(sorted(allowed_formats))
        logger.warning(f"不支持的文件格式：.{ext}，允许的格式：{supported_list}")
        raise ValueError(
            f"不支持的文件格式：.{ext}，当前仅支持以下格式：{supported_list}"
        )
    logger.debug(f"文件格式校验通过：.{ext}")
    return True


def get_files_by_glob(pattern: str) -> List[str]:
    """通过 glob 模式获取文件列表。

    支持通配符：*（任意字符）、?（单个字符）、[abc]（字符集）。
    Windows 平台自动处理路径分隔符。

    Args:
        pattern: glob 匹配模式

    Returns:
        匹配的文件路径列表（按字母排序）

    Raises:
        FileNotFoundError: 没有匹配到任何文件时抛出
    """
    # 统一使用正斜杠处理路径
    normalized_pattern = pattern.replace("\\", "/")
    files = _glob.glob(normalized_pattern, recursive=True)

    # 过滤出文件（排除目录）
    files = [f for f in files if os.path.isfile(f)]

    if not files:
        logger.debug(f"glob 模式未匹配到任何文件：{pattern}")
        raise FileNotFoundError(f"未找到匹配的文件，请检查模式是否正确：{pattern}")

    logger.debug(f"glob 模式 '{pattern}' 匹配到 {len(files)} 个文件")
    return sorted(files)


def ensure_output_dir(filepath: str, output_dir: str | None = None) -> str:
    """确保输出目录存在，并返回输出目录路径。

    默认输出策略：在原文件同级创建 output/ 目录（与 config.py 默认配置一致）。
    如果指定了 output_dir，则使用指定目录。

    Args:
        filepath: 源文件路径
        output_dir: 自定义输出目录（可选）

    Returns:
        输出目录的绝对路径

    Raises:
        OSError: 目录创建失败时抛出
    """
    if output_dir is not None:
        out_dir = os.path.abspath(output_dir)
    else:
        # 默认在原文件同级创建 output/ 目录
        source_dir = os.path.dirname(os.path.abspath(filepath))
        out_dir = os.path.join(source_dir, config.default_output_dir_name)

    os.makedirs(out_dir, exist_ok=True)
    logger.debug(f"输出目录已确认：{out_dir}")
    return out_dir


def get_file_format(filepath: str) -> str:
    """从文件扩展名获取格式。

    去除前导点号并转为小写。
    如果文件没有扩展名，返回空字符串。

    Args:
        filepath: 文件路径

    Returns:
        文件格式（小写，不含前导点），如 "mp4"、"srt"
    """
    _, ext = os.path.splitext(filepath)
    return ext.lower().lstrip(".")


def get_output_path(filepath: str, target_format: str, output_dir: str | None = None) -> str:
    """生成输出文件路径。

    基于源文件路径和目标格式，自动生成输出文件的完整路径。
    输出文件名与源文件同名（仅替换扩展名）。

    Args:
        filepath: 源文件路径
        target_format: 目标格式（不含前导点）
        output_dir: 自定义输出目录（可选），为 None 时使用默认输出目录

    Returns:
        输出文件的完整路径

    Raises:
        OSError: 输出目录创建失败时抛出
    """
    out_dir = ensure_output_dir(filepath, output_dir)
    basename = os.path.splitext(os.path.basename(filepath))[0]
    return os.path.join(out_dir, f"{basename}.{target_format.lower()}")
