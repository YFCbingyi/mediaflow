"""视频字幕模块。

提供给视频添加字幕的功能，支持硬字幕（嵌入视频流）和软字幕（独立轨道）两种模式。
支持 SRT、ASS、LRC 三种字幕格式输入。
"""

import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from src.core.ffmpeg_base import get_ffmpeg_path, FFmpegError
from src.utils.config import config
from src.utils.file_helper import (
    validate_file_exists,
    validate_file_format,
    get_output_path,
    get_file_format,
    ensure_output_dir,
)
from src.utils.time_parser import parse_time_to_seconds, seconds_to_srt_time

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
) -> str:
    """构建 FFmpeg subtitles filter 字符串。

    Args:
        subtitle_path: 字幕文件路径
        font_name: 字体名称
        font_size: 字号
        font_color: 字体颜色
        font_outline: 描边颜色
        position: 位置（bottom/top/middle）

    Returns:
        FFmpeg video filter 字符串
    """
    filter_path = _escape_filter_path(subtitle_path)

    ass_color = _color_to_ass(font_color)
    ass_outline = _color_to_ass(font_outline)
    alignment = _POSITION_MAP.get(position, 2)

    style_parts = [
        f"FontName={font_name}",
        f"FontSize={font_size}",
        f"PrimaryColour={ass_color}",
        f"OutlineColour={ass_outline}",
        f"Alignment={alignment}",
    ]
    force_style = ",".join(style_parts)

    return f"subtitles={filter_path}:force_style='{force_style}'"


def _get_output_format(output_path: str) -> str:
    """获取输出文件的容器格式。

    Args:
        output_path: 输出文件路径

    Returns:
        文件格式（小写，不含前导点），如果无法识别返回 "mp4"
    """
    fmt = get_file_format(output_path)
    return fmt if fmt else "mp4"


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
        font_size: int = 24,
        font_color: str = "white",
        font_outline: str = "black",
        position: str = "bottom",
        output_path: Optional[str] = None,
        nvenc_preset: str = "p4",
    ):
        """初始化字幕添加器。

        Args:
            video_path: 视频文件路径
            subtitle_path: 字幕文件路径（支持 SRT/ASS/LRC 格式）
            mode: 字幕模式，"hard"（硬字幕CPU）、"hard-cuda"（硬字幕GPU加速）或 "soft"（软字幕），默认 "hard"
            font_name: 字体名称，默认 "Microsoft YaHei"（微软雅黑）
            font_size: 字号，默认 24
            font_color: 字体颜色，默认 "white"
            font_outline: 描边颜色，默认 "black"
            position: 字幕位置，默认 "bottom"（底部居中）
            output_path: 输出路径（可选，默认自动生成）
            nvenc_preset: NVENC 编码预设，默认 "p4"，可选 p1~p7（p1 最快，p7 最慢质量最好）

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
        validate_file_exists(self.video_path)
        validate_file_format(self.video_path, config.video_formats)

        # 校验字幕文件
        validate_file_exists(self.subtitle_path)
        validate_file_format(self.subtitle_path, config.subtitle_formats)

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
        try:
            # 1. 前置校验
            self._validate()

            # 2. 预处理字幕（LRC → SRT）
            actual_subtitle = self._prepare_subtitle()

            # 3. 确定输出路径
            video_format = get_file_format(self.video_path)
            if self.output_path:
                output = self.output_path
            else:
                output = get_output_path(self.video_path, video_format)

            # 4. 确保输出目录存在
            output_dir = os.path.dirname(os.path.abspath(output))
            os.makedirs(output_dir, exist_ok=True)

            # 5. 获取 FFmpeg 路径
            ffmpeg_path = get_ffmpeg_path()

            # 6. 构建 FFmpeg 命令
            output_ext = _get_output_format(output)

            if self.mode == "hard":
                cmd = self._build_hard_cmd(ffmpeg_path, actual_subtitle, output)
            elif self.mode == "hard-cuda":
                cmd = self._build_hard_cuda_cmd(ffmpeg_path, actual_subtitle, output)
            else:
                cmd = self._build_soft_cmd(ffmpeg_path, actual_subtitle, output)

            # 7. 执行 FFmpeg
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=_FFMPEG_TIMEOUT,
            )

            if result.returncode != 0:
                error_detail = result.stderr.decode("utf-8", errors="replace")[:500]
                return {
                    "success": False,
                    "output_path": "",
                    "message": f"FFmpeg 执行失败（退出码 {result.returncode}）：{error_detail}",
                }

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

    def _build_hard_cmd(
        self, ffmpeg_path: str, subtitle: str, output: str
    ) -> List[str]:
        """构建硬字幕模式的 FFmpeg 命令。

        使用 subtitles video filter 将字幕嵌入视频画面。
        支持通过 force_style 参数自定义字体样式。

        Args:
            ffmpeg_path: FFmpeg 可执行文件路径
            subtitle: 字幕文件路径
            output: 输出文件路径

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
        )
        return [
            ffmpeg_path,
            "-i", self.video_path,
            "-vf", filter_str,
            "-c:v", "libx264",
            "-crf", "23",
            "-preset", "fast",
            "-c:a", "copy",
            "-y",
            output,
        ]

    def _build_hard_cuda_cmd(
        self, ffmpeg_path: str, subtitle: str, output: str
    ) -> List[str]:
        """构建硬字幕 CUDA 加速模式的 FFmpeg 命令。

        使用 NVIDIA GPU（h264_nvenc）硬件编码加速。
        注意：不额外使用 -hwaccel cuda，避免字幕滤镜与 GPU 解码冲突。

        Args:
            ffmpeg_path: FFmpeg 可执行文件路径
            subtitle: 字幕文件路径
            output: 输出文件路径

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
        )
        return [
            ffmpeg_path,
            "-i", self.video_path,
            "-vf", filter_str,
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
        return self._run_single()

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
                - font_size (int, optional): 字号，默认 24
                - font_color (str, optional): 字体颜色，默认 "white"
                - font_outline (str, optional): 描边颜色，默认 "black"
                - position (str, optional): 位置，默认 "bottom"
                - output_path (str, optional): 输出路径

        Returns:
            list[dict]: 每个任务执行结果的字典列表，包含：
                - success: True/False
                - output_path: 输出文件路径
                - message: 结果描述
                - input: 原始任务参数（便于追踪）
        """
        results: List[dict] = []
        for task in file_list:
            try:
                adder = cls(
                    video_path=task["video_path"],
                    subtitle_path=task["subtitle_path"],
                    mode=task.get("mode", "hard"),
                    font_name=task.get("font_name", "Microsoft YaHei"),
                    font_size=task.get("font_size", 24),
                    font_color=task.get("font_color", "white"),
                    font_outline=task.get("font_outline", "black"),
                    position=task.get("position", "bottom"),
                    output_path=task.get("output_path"),
                    nvenc_preset=task.get("nvenc_preset", "p4"),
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
        return results
