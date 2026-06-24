"""时间解析工具模块。

提供时间字符串与秒/毫秒之间的双向转换功能，支持多种时间格式输入。
主要用于字幕文件时间戳（SRT、ASS 格式）和 FFmpeg 时间参数的处理。
"""

import logging
import re
from typing import Union

logger = logging.getLogger(__name__)


# ============================================================
# 时间格式正则表达式
# ============================================================

# HH:MM:SS.mmm 格式（时分秒毫秒）
_PATTERN_HHMMSS_MS = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)\.(?P<ms>\d{1,3})$"
)

# MM:SS.mmm 格式（分秒毫秒）
_PATTERN_MMSS_MS = re.compile(
    r"^(?P<m>\d{1,2}):(?P<s>[0-5]\d)\.(?P<ms>\d{1,3})$"
)

# SS.mmm 格式（秒毫秒）
_PATTERN_SS_MS = re.compile(
    r"^(?P<s>\d{1,2})\.(?P<ms>\d{1,3})$"
)

# HH:MM:SS 格式（时分秒，无毫秒）
_PATTERN_HHMMSS = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)$"
)

# MM:SS 格式（分秒，无毫秒）
_PATTERN_MMSS = re.compile(
    r"^(?P<m>\d{1,2}):(?P<s>[0-5]\d)$"
)

# SRT 时间戳格式：HH:MM:SS,mmm
_PATTERN_SRT = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)[,](?P<ms>\d{1,3})$"
)

# ASS 时间戳格式：H:MM:SS.cc（百分秒）
_PATTERN_ASS = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)\.(?P<cs>\d{1,2})$"
)


def _extract_number(value: str, length: int = 3) -> int:
    """将数字字符串按指定长度提取为整数。

    用于处理毫秒数："5" → 500、"50" → 500、"500" → 500

    Args:
        value: 数字字符串
        length: 目标长度（位数）

    Returns:
        补齐到指定长度的整数值
    """
    return int(value.ljust(length, "0")[:length])


def parse_time_to_seconds(time_str: Union[str, int, float]) -> float:
    """将时间字符串转换为秒（浮点数）。

    支持多种输入格式：
    - "HH:MM:SS.mmm"：时分秒毫秒，如 "00:01:30.500" → 90.5
    - "MM:SS.mmm"：分秒毫秒，如 "01:30.500" → 90.5
    - "SS.mmm"：秒毫秒，如 "90.500" → 90.5
    - "HH:MM:SS"：时分秒，如 "00:01:30" → 90.0
    - "MM:SS"：分秒，如 "01:30" → 90.0
    - "HH:MM:SS,mmm"：SRT 格式，如 "00:01:30,500" → 90.5
    - "H:MM:SS.cc"：ASS 格式，如 "0:01:30.50" → 90.5
    - 纯数字字符串或数值：如 "90.5" → 90.5

    Args:
        time_str: 时间字符串或数值

    Returns:
        转换后的秒数（浮点数）

    Raises:
        ValueError: 无法解析的时间格式时抛出
    """
    # 如果已经是数字，直接返回
    if isinstance(time_str, (int, float)):
        return float(time_str)

    time_str = time_str.strip()

    # 尝试匹配纯数字（整数或小数）
    try:
        return float(time_str)
    except ValueError:
        pass

    # 尝试匹配 ASS 格式：H:MM:SS.cc
    match = _PATTERN_ASS.match(time_str)
    if match:
        h = int(match.group("h"))
        m = int(match.group("m"))
        s = int(match.group("s"))
        cs = int(match.group("cs").ljust(2, "0")[:2])
        return h * 3600 + m * 60 + s + cs / 100

    # 尝试匹配 SRT 格式：HH:MM:SS,mmm
    match = _PATTERN_SRT.match(time_str)
    if match:
        h = int(match.group("h"))
        m = int(match.group("m"))
        s = int(match.group("s"))
        ms = _extract_number(match.group("ms"), 3)
        return h * 3600 + m * 60 + s + ms / 1000

    # 尝试匹配 HH:MM:SS.mmm
    match = _PATTERN_HHMMSS_MS.match(time_str)
    if match:
        h = int(match.group("h"))
        m = int(match.group("m"))
        s = int(match.group("s"))
        ms = _extract_number(match.group("ms"), 3)
        return h * 3600 + m * 60 + s + ms / 1000

    # 尝试匹配 MM:SS.mmm
    match = _PATTERN_MMSS_MS.match(time_str)
    if match:
        m = int(match.group("m"))
        s = int(match.group("s"))
        ms = _extract_number(match.group("ms"), 3)
        return m * 60 + s + ms / 1000

    # 尝试匹配 SS.mmm
    match = _PATTERN_SS_MS.match(time_str)
    if match:
        s = int(match.group("s"))
        ms = _extract_number(match.group("ms"), 3)
        return s + ms / 1000

    # 尝试匹配 HH:MM:SS
    match = _PATTERN_HHMMSS.match(time_str)
    if match:
        h = int(match.group("h"))
        m = int(match.group("m"))
        s = int(match.group("s"))
        return h * 3600 + m * 60 + s

    # 尝试匹配 MM:SS
    match = _PATTERN_MMSS.match(time_str)
    if match:
        m = int(match.group("m"))
        s = int(match.group("s"))
        return m * 60 + s

    logger.warning(f"无法解析的时间格式：'{time_str}'")
    raise ValueError(
        f"无法解析的时间格式：'{time_str}'，请使用以下格式之一：\n"
        "  - HH:MM:SS.mmm（如 00:01:30.500）\n"
        "  - MM:SS.mmm（如 01:30.500）\n"
        "  - HH:MM:SS（如 00:01:30）\n"
        "  - MM:SS（如 01:30）\n"
        "  - HH:MM:SS,mmm（SRT 格式，如 00:01:30,500）\n"
        "  - H:MM:SS.cc（ASS 格式，如 0:01:30.50）\n"
        "  - 纯数字秒数（如 90.5）"
    )


def parse_time_to_ms(time_str: Union[str, int, float]) -> int:
    """将时间字符串转换为毫秒（整数）。

    支持与 parse_time_to_seconds 相同的输入格式。

    Args:
        time_str: 时间字符串或数值

    Returns:
        转换后的毫秒数（整数，四舍五入）

    Raises:
        ValueError: 无法解析的时间格式时抛出
    """
    seconds = parse_time_to_seconds(time_str)
    return round(seconds * 1000)


def seconds_to_srt_time(seconds: Union[int, float]) -> str:
    """将秒转换为 SRT 字幕时间戳格式。

    SRT 时间戳格式为：HH:MM:SS,mmm
    例如：90.5 秒 → "00:01:30,500"

    Args:
        seconds: 秒数

    Returns:
        SRT 格式的时间戳字符串

    Raises:
        ValueError: 秒数为负数时抛出
    """
    if seconds < 0:
        logger.warning(f"秒数为负数：{seconds}")
        raise ValueError(f"秒数不能为负数：{seconds}")

    total_ms = round(seconds * 1000)
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def seconds_to_ass_time(seconds: Union[int, float]) -> str:
    """将秒转换为 ASS 字幕时间戳格式。

    ASS 时间戳格式为：H:MM:SS.cc
    其中 cc 为百分秒（厘秒，1/100 秒）
    例如：90.5 秒 → "0:01:30.50"

    Args:
        seconds: 秒数

    Returns:
        ASS 格式的时间戳字符串

    Raises:
        ValueError: 秒数为负数时抛出
    """
    if seconds < 0:
        logger.warning(f"秒数为负数：{seconds}")
        raise ValueError(f"秒数不能为负数：{seconds}")

    total_cs = round(seconds * 100)
    h = total_cs // 360000
    m = (total_cs % 360000) // 6000
    s = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
