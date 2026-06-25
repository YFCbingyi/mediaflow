"""视频字幕模块。

提供给视频添加字幕的功能，支持硬字幕（嵌入视频流）和软字幕（独立轨道）两种模式。
支持 SRT、ASS、LRC 三种字幕格式输入。
"""

import os
import re
import subprocess
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from src.core.ffmpeg_base import get_ffmpeg_path, get_ffprobe_path, FFmpegError
from src.utils.config import config
from src.utils.file_helper import (
    validate_file_exists,
    validate_file_format,
    get_output_path,
    get_file_format,
    ensure_output_dir,
)
from src.utils.logger import get_logger
from src.utils.time_parser import parse_time_to_seconds, seconds_to_srt_time, seconds_to_ass_time

logger = get_logger(__name__)

# ============================================================
# 常量定义
# ============================================================

# 颜色名称到 ASS 颜色代码的映射表
_COLOR_MAP: Dict[str, str] = {
    "white": "&H00FFFFFF",
    "black": "&H00000000",
    "red": "&H000000FF",
    "blue": "&H00FF0000",
    "green": "&H0000FF00",
    "yellow": "&H0000FFFF",
    "cyan": "&H00FFFF00",
    "magenta": "&H00FF00FF",
    "gray": "&H00808080",
    "grey": "&H00808080",
    "orange": "&H0000A5FF",
    "purple": "&H00800080",
    "brown": "&H002A2AA5",
    "pink": "&H00C0C0FF",
}

# ASS 样式对齐方式映射（bottom=2 底部居中，top=8 顶部居中，middle=5 中间居中）
_POSITION_MAP: Dict[str, int] = {
    "bottom": 2,
    "top": 8,
    "middle": 5,
}

# 支持的字幕模式
_SUPPORTED_MODES = ("hard", "hard-cuda", "soft")

# FFmpeg 执行超时时间（秒）
_FFMPEG_TIMEOUT = 7200


# ============================================================
# LRC 字幕解析与转换
# ============================================================

def _parse_lrc(lrc_path: str) -> List[tuple]:
    """解析 LRC 歌词文件为时间戳和文本列表。

    Args:
        lrc_path: LRC 文件路径

    Returns:
        按时间排序的 [(时间秒, 文本), ...] 列表

    Raises:
        ValueError: LRC 文件格式错误或内容为空时抛出
    """
    # LRC 时间标签格式：[MM:SS.xx] 或 [MM:SS.xxx]
    pattern = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[\.:](\d{1,3}))?\](.*)")

    entries: List[tuple] = []
    with open(lrc_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            match = pattern.match(line)
            if match:
                minutes = int(match.group(1))
                seconds_val = int(match.group(2))
                frac_raw = match.group(3) or "0"
                # 补足或截断到 3 位百分秒
                frac = frac_raw.ljust(3, "0")[:3]
                total_seconds = minutes * 60 + seconds_val + int(frac) / 1000
                text = match.group(4).strip()
                if text:
                    entries.append((total_seconds, text))

    if not entries:
        raise ValueError(f"无法解析 LRC 文件：{lrc_path}，未找到有效歌词条目")

    entries.sort(key=lambda x: x[0])
    return entries


def _lrc_to_srt(lrc_path: str, srt_path: str) -> str:
    """将 LRC 字幕文件转换为 SRT 格式。

    LRC 歌词格式没有明确的结束时间，按顺序取下一句的开始时间作为当前句的结束时间，
    最后一句的持续时间为 5 秒。

    Args:
        lrc_path: LRC 文件路径
        srt_path: 输出 SRT 文件路径

    Returns:
        生成的 SRT 文件路径
    """
    entries = _parse_lrc(lrc_path)

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, (start_time, text) in enumerate(entries, 1):
            # 获取结束时间：下一句的开始时间，或当前时间 + 5 秒
            if i < len(entries):
                end_time = entries[i][0]
            else:
                end_time = start_time + 5.0

            f.write(f"{i}\n")
            f.write(
                f"{seconds_to_srt_time(start_time)} --> "
                f"{seconds_to_srt_time(end_time)}\n"
            )
            f.write(f"{text}\n\n")

    return srt_path


# ============================================================
# 辅助函数
# ============================================================

def _color_to_ass(color_name: str) -> str:
    """将颜色名称或十六进制颜色转换为 ASS 颜色格式。

    支持的颜色名称：white, black, red, blue, green, yellow, cyan, magenta,
    gray, grey, orange, purple, brown, pink。
    也支持 #RRGGBB 或 #AARRGGBB 格式的十六进制颜色。

    Args:
        color_name: 颜色名称或十六进制颜色字符串

    Returns:
        ASS 格式的颜色代码（如 "&H00FFFFFF"）
    """
    lower = color_name.lower().lstrip("#")

    # 尝试从预定义映射表查找
    if lower in _COLOR_MAP:
        return _COLOR_MAP[lower]

    # 尝试解析六位十六进制颜色（RGB → BGR）
    if re.match(r"^[0-9a-f]{6}$", lower):
        r, g, b = lower[0:2], lower[2:4], lower[4:6]
        return f"&H00{b}{g}{r}"

    # 尝试解析八位十六进制颜色（AARRGGBB → AABBGGRR）
    if re.match(r"^[0-9a-f]{8}$", lower):
        aa, r, g, b = lower[0:2], lower[2:4], lower[4:6], lower[6:8]
        return f"&H{aa}{b}{g}{r}"

    # 默认返回白色
    return _COLOR_MAP["white"]


def _escape_filter_path(filepath: str) -> str:
    """转义文件路径中的 FFmpeg filter 特殊字符。

    在 FFmpeg filter graph 中，以下字符为特殊字符，需要用反斜杠转义：
    : , ; = [ ]

    在 Windows 上，绝对路径的盘符冒号（如 E:）会被 FFmpeg 的 subtitles filter
    误解析为选项分隔符。解决方法是将路径转换为当前工作目录的相对路径，
    以避免盘符冒号。

    Args:
        filepath: 原始文件路径

    Returns:
        转义后的文件路径字符串
    """
    # Windows 绝对路径（如 E:\xxx）存在盘符冒号问题，
    # 转换为相对路径避免冒号被 FFmpeg 误解析
    path_obj = Path(filepath)
    if path_obj.is_absolute() and os.name == "nt":
        try:
            rel = os.path.relpath(filepath)
            path = rel.replace("\\", "/")
        except ValueError:
            # 跨驱动器回退：盘符无法转为相对路径
            path = filepath.replace("\\", "/")
    else:
        path = filepath.replace("\\", "/")

    # 转义 filter 特殊字符
    for ch in (":", ",", ";", "=", "[", "]"):
        path = path.replace(ch, f"\\{ch}")
    return path


def _build_subtitles_filter_str(
    subtitle_path: str,
    font_name: str,
    font_size: int,
    font_color: str,
    font_outline: str,
    position: str,
    wrap_style: int = 0,
    video_width: int = 0,
    video_height: int = 0,
) -> str:
    """构建 FFmpeg ass filter 字符串。

    先将 SRT 转换为 ASS（样式写入 ASS 头），再用 ass filter 渲染，
    避免 subtitles filter + force_style 导致的重复渲染问题。

    为避免 Windows 跨盘符路径中的冒号被 FFmpeg filter 解析器误处理，
    将临时 ASS 文件生成在当前工作目录的 .mediaflow_temp 下,
    使用无特殊字符的简短文件名，并用相对路径传递。

    Args:
        subtitle_path: 字幕文件路径
        font_name: 字体名称
        font_size: 字号
        font_color: 字体颜色
        font_outline: 描边颜色
        position: 位置（bottom/top/middle）
        wrap_style: ASS 自动折行模式
        video_width: 视频宽度（像素）
        video_height: 视频高度（像素）

    Returns:
        FFmpeg video filter 字符串
    """
    alignment = _POSITION_MAP.get(position, 2)

    # 在 CWD 下创建临时目录，避免跨盘符路径中的冒号被 FFmpeg 误解
    temp_dir = os.path.join(os.getcwd(), ".mediaflow_temp")
    os.makedirs(temp_dir, exist_ok=True)

    # 用 hash 生成简短文件名，避免中文/空格等特殊字符
    import hashlib
    stem = hashlib.md5(subtitle_path.encode("utf-8")).hexdigest()[:12]
    ass_path = os.path.join(temp_dir, f"{stem}.ass")

    _srt_to_ass(
        srt_path=subtitle_path,
        ass_path=ass_path,
        font_name=font_name,
        font_size=font_size,
        font_color=font_color,
        font_outline=font_outline,
        alignment=alignment,
        wrap_style=wrap_style,
        video_width=video_width,
        video_height=video_height,
    )

    # 使用相对路径（避免盘符冒号）
    rel_path = os.path.relpath(ass_path).replace("\\", "/")
    escaped = _escape_filter_path(rel_path)
    if video_width > 0 and video_height > 0:
        return f"ass={escaped}:original_size={video_width}x{video_height}"
    return f"ass={escaped}"


def _get_output_format(output_path: str) -> str:
    """获取输出文件的容器格式。

    Args:
        output_path: 输出文件路径

    Returns:
        文件格式（小写，不含前导点），如果无法识别返回 "mp4"
    """
    fmt = get_file_format(output_path)
    return fmt if fmt else "mp4"


def _detect_video_width(video_path: str) -> int:
    """使用 ffprobe 检测视频宽度（像素）。

    Args:
        video_path: 视频文件路径

    Returns:
        视频宽度（像素），检测失败时返回 0（不设置 PlayResX）
    """
    try:
        ffprobe_path = get_ffprobe_path()
        cmd = [
            ffprobe_path,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        logger.debug(f"检测视频宽度：{' '.join(cmd)}")
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0 and result.stdout.strip():
            width = int(result.stdout.strip())
            logger.debug(f"视频宽度检测结果：{width}")
            return width
        logger.warning(f"视频宽度检测失败，ffprobe 返回：{result.stderr.strip()}")
    except (FFmpegError, ValueError, subprocess.TimeoutExpired, OSError) as e:
        logger.warning(f"视频宽度检测异常：{e}")

    return 0


def _detect_video_height(video_path: str) -> int:
    """使用 ffprobe 检测视频高度（像素）。

    Args:
        video_path: 视频文件路径

    Returns:
        视频高度（像素），检测失败时返回 0
    """
    try:
        ffprobe_path = get_ffprobe_path()
        cmd = [
            ffprobe_path,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=height",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        logger.debug(f"检测视频高度：{' '.join(cmd)}")
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0 and result.stdout.strip():
            height = int(result.stdout.strip())
            logger.debug(f"视频高度检测结果：{height}")
            return height
        logger.warning(f"视频高度检测失败，ffprobe 返回：{result.stderr.strip()}")
    except (FFmpegError, ValueError, subprocess.TimeoutExpired, OSError) as e:
        logger.warning(f"视频高度检测异常：{e}")

    return 0


def _srt_to_ass(
    srt_path: str,
    ass_path: str,
    font_name: str,
    font_size: int,
    font_color: str,
    font_outline: str,
    alignment: int,
    wrap_style: int = 0,
    video_width: int = 0,
    video_height: int = 0,
) -> str:
    """将 SRT 字幕文件转换为 ASS 格式，样式参数直接写入 ASS 头。

    避免使用 FFmpeg subtitles filter 的 force_style 导致的重复渲染问题。

    Args:
        srt_path: SRT 字幕文件路径
        ass_path: 输出的 ASS 文件路径
        font_name: 字体名称
        font_size: 字号
        font_color: 字体颜色
        font_outline: 描边颜色
        alignment: ASS 对齐方式（2=底部居中，5=中间居中，8=顶部居中）
        wrap_style: ASS 自动折行模式
        video_width: 视频宽度（像素），0 时使用 1920
        video_height: 视频高度（像素），0 时使用 1080

    Returns:
        生成的 ASS 文件路径
    """
    # 默认分辨率
    if video_width <= 0:
        video_width = 1920
        logger.debug(f"未检测到视频宽度，使用默认值：{video_width}")
    if video_height <= 0:
        video_height = 1080
        logger.debug(f"未检测到视频高度，使用默认值：{video_height}")

    # 转换颜色为 ASS 格式
    primary_colour = _color_to_ass(font_color)
    outline_colour = _color_to_ass(font_outline)

    logger.info(
        f"转换字幕样式：{srt_path} → {ass_path}，"
        f"字体={font_name}，字号={font_size}，颜色={primary_colour}，"
        f"描边={outline_colour}，对齐={alignment}，"
        f"折行模式={wrap_style}，分辨率={video_width}x{video_height}"
    )

    # 写入 ASS 文件头
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("; Generated by MediaFlow\n")
        f.write("ScriptType: v4.00+\n")
        f.write(f"PlayResX: {video_width}\n")
        f.write(f"PlayResY: {video_height}\n")
        f.write(f"WrapStyle: {wrap_style}\n")
        f.write("ScaledBorderAndShadow: yes\n")
        f.write("\n")
        f.write("[V4+ Styles]\n")
        f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
        f.write(f"Style: Default,{font_name},{font_size},{primary_colour},&H00000000,{outline_colour},&H00000000,0,0,0,0,100,100,0,0,1,2,0,{alignment},10,10,10,1\n")
        f.write("\n")
        f.write("[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

        # 解析 SRT 并写入事件
        _append_srt_events_to_ass(f, srt_path, font_size, video_width)

    return ass_path


def _append_srt_events_to_ass(ass_file, srt_path: str, font_size: int = 60, video_width: int = 0) -> None:
    """解析 SRT 文件并将字幕事件写入已打开的 ASS 文件。

    Args:
        ass_file: 已打开的 ASS 文件对象（[Events] 头已写入）
        srt_path: SRT 文件路径
        font_size: 字号，用于计算折行字符数
        video_width: 视频宽度（像素），用于计算折行字符数
    """
    # SRT 时间戳正则：HH:MM:SS,mmm --> HH:MM:SS,mmm
    time_pattern = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})"
    )

    # 计算中文字符每行最大字符数
    # 留白系数 0.85，中文宽度约 1.2 倍 font_size，加上两侧 MarginL/MarginR=10 的边距
    if video_width > 0 and font_size > 0:
        char_width = font_size * 1.2
        usable_width = video_width * 0.85 - 20  # 20 像素用于两侧 Margin
        max_chars_per_line = max(10, int(usable_width / char_width))
    else:
        max_chars_per_line = 30

    logger.debug(f"折行参数：视频宽度={video_width}，字号={font_size}，每行最多={max_chars_per_line} 个中文字符")

    with open(srt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # 跳过空行和序号行
        if not line or line.isdigit():
            i += 1
            continue

        # 匹配时间戳行
        match = time_pattern.match(line)
        if match:
            start_srt, end_srt = match.group(1), match.group(2)

            # 转换时间格式：SRT (HH:MM:SS,mmm) → ASS (H:MM:SS.cc)
            start_sec = parse_time_to_seconds(start_srt)
            end_sec = parse_time_to_seconds(end_srt)
            start_ass = seconds_to_ass_time(start_sec)
            end_ass = seconds_to_ass_time(end_sec)

            # 收集字幕文本（可能有多行）
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() and not time_pattern.match(lines[i].strip()):
                text_lines.append(lines[i].strip())
                i += 1

            # 对没有空格的连续文本（如中文）按宽度计算每行字符数来插入换行
            wrapped_lines = []
            for line in text_lines:
                if " " not in line and len(line) > max_chars_per_line:
                    for j in range(0, len(line), max_chars_per_line):
                        wrapped_lines.append(line[j:j + max_chars_per_line])
                else:
                    wrapped_lines.append(line)

            text = "\\N".join(wrapped_lines)
            # 转义 ASS 特殊字符
            text = text.replace("{", "\\{").replace("}", "\\}")

            logger.debug(f"[ASS 折行] {start_ass} --> {end_ass} | {text}")

            ass_file.write(f"Dialogue: 0,{start_ass},{end_ass},Default,,0,0,0,,{text}\n")
        else:
            i += 1


# 支持的 ASS WrapStyle 值
_SUPPORTED_WRAP_STYLES = {0, 1, 2, 3}


def _cleanup_temp_ass(subtitle_path: str) -> None:
    """清理硬字幕模式下在 .mediaflow_temp/ 下生成的临时 ASS 文件。

    Args:
        subtitle_path: 原始字幕文件路径（用于推导 ASS 文件路径）
    """
    if not subtitle_path:
        return
    temp_dir = os.path.join(os.getcwd(), ".mediaflow_temp")
    import hashlib
    stem = hashlib.md5(subtitle_path.encode("utf-8")).hexdigest()[:12]
    ass_path = os.path.join(temp_dir, f"{stem}.ass")
    try:
        if os.path.exists(ass_path):
            os.unlink(ass_path)
    except OSError:
        pass


# ============================================================
# 主类
# ============================================================

class SubtitleAdder:
    """视频字幕添加器。

    支持给视频添加硬字幕（嵌入画面）或软字幕（独立轨道）。
    支持 SRT、ASS、LRC 三种字幕格式输入。

    三种字幕模式：
    - "hard"：硬字幕，使用 CPU（libx264）编码嵌入视频画面
    - "hard-cuda"：硬字幕，使用 NVIDIA GPU（h264_nvenc）加速编码
    - "soft"：软字幕，字幕作为独立轨道封装，不修改画面

    Attributes:
        video_path: 视频文件路径
        subtitle_path: 字幕文件路径
        mode: 字幕模式，"hard"、"hard-cuda" 或 "soft"
        font_name: 字体名称
        font_size: 字号
        font_color: 字体颜色
        font_outline: 描边颜色
        position: 字幕位置
        output_path: 输出路径
        nvenc_preset: NVIDIA NVENC 编码预设（仅 hard-cuda 模式有效）
    """

    def __init__(
        self,
        video_path: str,
        subtitle_path: str,
        mode: str = "hard",
        font_name: str = "Microsoft YaHei",
        font_size: int = 60,
        font_color: str = "white",
        font_outline: str = "black",
        position: str = "bottom",
        output_path: Optional[str] = None,
        nvenc_preset: str = "p4",
        wrap_style: int = 0,
    ):
        """初始化字幕添加器。

        Args:
            video_path: 视频文件路径
            subtitle_path: 字幕文件路径（支持 SRT/ASS/LRC 格式）
            mode: 字幕模式，"hard"（硬字幕CPU）、"hard-cuda"（硬字幕GPU加速）或 "soft"（软字幕），默认 "hard"
            font_name: 字体名称，默认 "Microsoft YaHei"（微软雅黑）
            font_size: 字号，默认 60
            font_color: 字体颜色，默认 "white"
            font_outline: 描边颜色，默认 "black"
            position: 字幕位置，默认 "bottom"（底部居中）
            output_path: 输出路径（可选，默认自动生成）
            nvenc_preset: NVENC 编码预设，默认 "p4"，可选 p1~p7（p1 最快，p7 最慢质量最好）
            wrap_style: ASS 自动折行模式，0=智能折行，1=仅 \\N 换行，2=不折行，3=同 0 但折行宽度更大

        Raises:
            ValueError: 参数校验失败时抛出中文异常
            FileNotFoundError: 文件不存在时抛出中文异常
        """
        # 校验字幕模式
        if mode not in _SUPPORTED_MODES:
            modes_str = "、".join(_SUPPORTED_MODES)
            raise ValueError(
                f"不支持的字幕模式：'{mode}'，仅支持 {modes_str}"
            )

        # 校验位置参数
        if position not in _POSITION_MAP:
            positions_str = "、".join(_POSITION_MAP.keys())
            raise ValueError(
                f"不支持的字幕位置：'{position}'，仅支持：{positions_str}"
            )

        # 校验字号
        if font_size < 1 or font_size > 200:
            raise ValueError(f"字号超出有效范围（1-200）：{font_size}")

        # 校验折行模式
        if wrap_style not in _SUPPORTED_WRAP_STYLES:
            raise ValueError(
                f"不支持的折行模式：{wrap_style}，仅支持：{', '.join(str(s) for s in sorted(_SUPPORTED_WRAP_STYLES))}"
            )

        self.video_path = video_path
        self.subtitle_path = subtitle_path
        self.mode = mode
        self.font_name = font_name
        self.font_size = font_size
        self.font_color = font_color
        self.font_outline = font_outline
        self.position = position
        self.output_path = output_path
        self.nvenc_preset = nvenc_preset
        self.wrap_style = wrap_style

        logger.info(
            f"初始化字幕添加器：视频={video_path}，字幕={subtitle_path}，"
            f"模式={mode}，字体={font_name}/{font_size}，"
            f"位置={position}，NVENC预设={nvenc_preset}，折行模式={wrap_style}"
        )

    # ----------------------------------------------------------
    # 内部校验
    # ----------------------------------------------------------

    def _validate(self) -> None:
        """校验视频和字幕文件的合法性和格式。

        Raises:
            FileNotFoundError: 文件不存在时抛出
            ValueError: 文件格式不支持时抛出
        """
        # 校验视频文件
        logger.debug(f"校验视频文件：{self.video_path}")
        validate_file_exists(self.video_path)
        validate_file_format(self.video_path, config.video_formats)

        # 校验字幕文件
        logger.debug(f"校验字幕文件：{self.subtitle_path}")
        validate_file_exists(self.subtitle_path)
        validate_file_format(self.subtitle_path, config.subtitle_formats)

        logger.debug("文件校验通过")

    # ----------------------------------------------------------
    # LRC 格式预处理
    # ----------------------------------------------------------

    def _prepare_subtitle(self) -> str:
        """预处理字幕文件，确保字幕为 FFmpeg 原生支持的格式。

        LRC 格式需要先转换为 SRT，SRT 和 ASS 可直接使用。

        Returns:
            实际使用的字幕文件路径
        """
        ext = get_file_format(self.subtitle_path)
        if ext == "lrc":
            # 在输出目录生成临时 SRT 文件
            srt_path = get_output_path(self.subtitle_path, "srt")
            return _lrc_to_srt(self.subtitle_path, srt_path)
        return self.subtitle_path

    # ----------------------------------------------------------
    # 核心执行逻辑
    # ----------------------------------------------------------

    def _run_single(self) -> dict:
        """执行单个视频的字幕添加。

        Returns:
            dict: {"success": True/False, "output_path": "...", "message": "..."}
        """
        logger.info(f"开始处理：{self.video_path}")
        try:
            # 1. 前置校验
            self._validate()

            # 2. 预处理字幕（LRC → SRT）
            actual_subtitle = self._prepare_subtitle()
            logger.debug(f"实际使用的字幕文件：{actual_subtitle}")

            # 3. 确定输出路径
            video_format = get_file_format(self.video_path)
            if self.output_path:
                output = self.output_path
                logger.debug(f"使用指定的输出路径：{output}")
            else:
                output = get_output_path(self.video_path, video_format)
                logger.debug(f"自动生成的输出路径：{output}")

            # 4. 确保输出目录存在
            output_dir = os.path.dirname(os.path.abspath(output))
            os.makedirs(output_dir, exist_ok=True)
            logger.debug(f"输出目录已确认：{output_dir}")

            # 5. 获取 FFmpeg 路径
            ffmpeg_path = get_ffmpeg_path()
            logger.debug(f"FFmpeg 路径：{ffmpeg_path}")

            # 6. 检测视频分辨率（用于字幕自动折行 + ASS PlayResX/Y）
            video_width = _detect_video_width(self.video_path)
            video_height = _detect_video_height(self.video_path)
            logger.debug(f"视频分辨率：{video_width}x{video_height}")

            # 7. 构建 FFmpeg 命令
            output_ext = _get_output_format(output)

            if self.mode == "hard":
                cmd = self._build_hard_cmd(ffmpeg_path, actual_subtitle, output, video_width, video_height)
            elif self.mode == "hard-cuda":
                cmd = self._build_hard_cuda_cmd(ffmpeg_path, actual_subtitle, output, video_width, video_height)
            else:
                cmd = self._build_soft_cmd(ffmpeg_path, actual_subtitle, output)

            logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

            # 8. 执行 FFmpeg
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=_FFMPEG_TIMEOUT,
            )

            if result.returncode != 0:
                stderr_text = result.stderr.decode("utf-8", errors="replace")
                logger.debug(f"FFmpeg 完整错误输出：\n{stderr_text}")
                # 过滤掉 FFmpeg 版本/配置等噪音行，只保留实际错误
                lines = stderr_text.splitlines()
                error_lines = [
                    line for line in lines
                    if not line.startswith("ffmpeg version")
                    and not line.startswith("  built with")
                    and not line.startswith("  configuration")
                    and not line.startswith("  lib")
                    and "copyright" not in line.lower()
                ]
                error_detail = "\n".join(error_lines).strip() or stderr_text[:2000]
                return {
                    "success": False,
                    "output_path": "",
                    "message": f"FFmpeg 执行失败（退出码 {result.returncode}）：{error_detail}",
                }

            logger.debug(f"FFmpeg 执行完成，退出码：{result.returncode}")

            return {
                "success": True,
                "output_path": os.path.abspath(output),
                "message": f"字幕添加成功，输出文件：{os.path.abspath(output)}",
            }

        except FileNotFoundError as e:
            return {"success": False, "output_path": "", "message": str(e)}
        except ValueError as e:
            return {"success": False, "output_path": "", "message": str(e)}
        except FFmpegError as e:
            return {"success": False, "output_path": "", "message": str(e)}
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "output_path": "",
                "message": "FFmpeg 执行超时（超过 2 小时），请检查视频文件是否过大或系统资源是否充足",
            }
        except Exception as e:
            return {
                "success": False,
                "output_path": "",
                "message": f"添加字幕时发生未知错误：{str(e)}",
            }
        finally:
            # 清理硬字幕模式下生成的临时 ASS 文件
            if self.mode in ("hard", "hard-cuda"):
                _cleanup_temp_ass(actual_subtitle)

    def _build_hard_cmd(
        self, ffmpeg_path: str, subtitle: str, output: str,
        video_width: int = 0, video_height: int = 0,
    ) -> List[str]:
        """构建硬字幕模式的 FFmpeg 命令。

        使用 ass video filter 将字幕嵌入视频画面。
        先将 SRT 转为 ASS 样式文件，再通过 ass filter 渲染。

        Args:
            ffmpeg_path: FFmpeg 可执行文件路径
            subtitle: 字幕文件路径
            output: 输出文件路径
            video_width: 视频宽度（像素），用于自动折行
            video_height: 视频高度（像素），用于 ASS PlayResY

        Returns:
            FFmpeg 命令行参数列表
        """
        filter_str = _build_subtitles_filter_str(
            subtitle,
            self.font_name,
            self.font_size,
            self.font_color,
            self.font_outline,
            self.position,
            wrap_style=self.wrap_style,
            video_width=video_width,
            video_height=video_height,
        )
        # 确保宽高为偶数（h264_nvenc / libx264 不支持奇数宽高）
        filter_str += ",scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=bilinear"
        return [
            ffmpeg_path,
            "-i", self.video_path,
            "-vf", filter_str,
            "-map", "0:v",
            "-map", "0:a",
            "-c:v", "libx264",
            "-crf", "23",
            "-preset", "fast",
            "-c:a", "copy",
            "-y",
            output,
        ]

    def _build_hard_cuda_cmd(
        self, ffmpeg_path: str, subtitle: str, output: str,
        video_width: int = 0, video_height: int = 0,
    ) -> List[str]:
        """构建硬字幕 CUDA 加速模式的 FFmpeg 命令。

        使用 NVIDIA GPU（h264_nvenc）硬件编码加速。
        注意：不额外使用 -hwaccel cuda，避免字幕滤镜与 GPU 解码冲突。

        Args:
            ffmpeg_path: FFmpeg 可执行文件路径
            subtitle: 字幕文件路径
            output: 输出文件路径
            video_width: 视频宽度（像素），用于自动折行
            video_height: 视频高度（像素），用于 ASS PlayResY

        Returns:
            FFmpeg 命令行参数列表
        """
        filter_str = _build_subtitles_filter_str(
            subtitle,
            self.font_name,
            self.font_size,
            self.font_color,
            self.font_outline,
            self.position,
            wrap_style=self.wrap_style,
            video_width=video_width,
            video_height=video_height,
        )
        # 确保宽高为偶数（h264_nvenc 不支持奇数宽高）
        filter_str += ",scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=bilinear"
        return [
            ffmpeg_path,
            "-i", self.video_path,
            "-vf", filter_str,
            "-map", "0:v",
            "-map", "0:a",
            "-c:a", "copy",
            "-c:v", "h264_nvenc",
            "-preset", self.nvenc_preset,
            "-y",
            output,
        ]

    def _build_soft_cmd(
        self, ffmpeg_path: str, subtitle: str, output: str
    ) -> List[str]:
        """构建软字幕模式的 FFmpeg 命令。

        将字幕作为独立轨道封装到视频文件中，不修改视频画面。
        MP4 容器使用 mov_text 编码器，MKV 容器使用 srt 编码器。

        Args:
            ffmpeg_path: FFmpeg 可执行文件路径
            subtitle: 字幕文件路径
            output: 输出文件路径

        Returns:
            FFmpeg 命令行参数列表
        """
        output_ext = _get_output_format(output)

        # 根据输出格式选择字幕编码器
        if output_ext == "mp4":
            subtitle_codec = "mov_text"
        elif output_ext == "mkv":
            subtitle_codec = "srt"
        else:
            subtitle_codec = "mov_text"

        return [
            ffmpeg_path,
            "-i", self.video_path,
            "-i", subtitle,
            "-c:v", "copy",
            "-c:a", "copy",
            "-c:s", subtitle_codec,
            "-map", "0:v",
            "-map", "0:a",
            "-map", "1:s",
            "-y",
            output,
        ]

    # ----------------------------------------------------------
    # 公共接口
    # ----------------------------------------------------------

    def run(self) -> dict:
        """执行单个视频的字幕添加。

        自动完成文件校验、字幕格式转换（如 LRC → SRT）、
        FFmpeg 调用和结果返回。

        Returns:
            dict: {
                "success": True/False,
                "output_path": "输出文件路径",
                "message": "结果描述信息"
            }
        """
        logger.info("开始执行字幕添加任务")
        result = self._run_single()
        if result["success"]:
            logger.info(f"字幕添加成功：{result['output_path']}")
        else:
            logger.warning(f"字幕添加失败：{result['message']}")
        return result

    @classmethod
    def run_batch(cls, file_list: List[dict]) -> List[dict]:
        """批量处理多个视频的字幕添加。

        遍历任务列表，逐个执行字幕添加操作。
        每个任务的失败不会影响其他任务的执行。

        Args:
            file_list: 任务字典列表，每个字典包含：
                - video_path (str): 视频文件路径
                - subtitle_path (str): 字幕文件路径
                - mode (str, optional): 字幕模式，默认 "hard"
                - font_name (str, optional): 字体名称，默认 "Microsoft YaHei"
                - font_size (int, optional): 字号，默认 60
                - font_color (str, optional): 字体颜色，默认 "white"
                - font_outline (str, optional): 描边颜色，默认 "black"
                - position (str, optional): 位置，默认 "bottom"
                - output_path (str, optional): 输出路径
                - nvenc_preset (str, optional): NVENC 编码预设，默认 "p4"
                - wrap_style (int, optional): 自动折行模式，默认 0

        Returns:
            list[dict]: 每个任务执行结果的字典列表，包含：
                - success: True/False
                - output_path: 输出文件路径
                - message: 结果描述
                - input: 原始任务参数（便于追踪）
        """
        total = len(file_list)
        logger.info(f"开始批量字幕添加，共 {total} 个任务")
        results: List[dict] = []
        for i, task in enumerate(file_list, 1):
            video_path = task.get("video_path", "")
            logger.info(f"[{i}/{total}] 处理：{video_path}")
            try:
                adder = cls(
                    video_path=task["video_path"],
                    subtitle_path=task["subtitle_path"],
                    mode=task.get("mode", "hard"),
                    font_name=task.get("font_name", "Microsoft YaHei"),
                    font_size=task.get("font_size", 60),
                    font_color=task.get("font_color", "white"),
                    font_outline=task.get("font_outline", "black"),
                    position=task.get("position", "bottom"),
                    output_path=task.get("output_path"),
                    nvenc_preset=task.get("nvenc_preset", "p4"),
                    wrap_style=task.get("wrap_style", 0),
                )
                result = adder.run()
                result["input"] = {
                    "video_path": task["video_path"],
                    "subtitle_path": task["subtitle_path"],
                }
                results.append(result)
            except Exception as e:
                results.append({
                    "success": False,
                    "output_path": "",
                    "message": f"批量处理任务初始化失败：{str(e)}",
                    "input": {
                        "video_path": task.get("video_path", ""),
                        "subtitle_path": task.get("subtitle_path", ""),
                    },
                })
        success_count = sum(1 for r in results if r.get("success"))
        logger.info(f"批量处理完成：成功 {success_count}/{total}")
        return results
