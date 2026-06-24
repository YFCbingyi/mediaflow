"""音频格式转换模块。

支持 MP3/WAV/FLAC/M4A/OGG/AAC 六种主流音频格式互转。
提供无损/有损模式切换，支持自定义采样率、比特率、声道数。
"""

import logging
import os
import subprocess
from typing import Callable, Dict, List, Optional

from src.core.ffmpeg_base import FFmpegError, get_ffmpeg_path
from src.utils.file_helper import (
    ensure_output_dir,
    get_file_format,
    get_output_path,
    validate_file_exists,
    validate_file_format,
)
from src.utils.config import config

logger = logging.getLogger(__name__)

# 支持的音频目标格式
AUDIO_TARGET_FORMATS: set = {"mp3", "wav", "flac", "m4a", "ogg", "aac"}

# 格式 → 编码器映射
FORMAT_CODEC_MAP: Dict[str, str] = {
    "mp3": "libmp3lame",
    "wav": "pcm_s16le",
    "flac": "flac",
    "m4a": "aac",
    "ogg": "libvorbis",
    "aac": "aac",
}

# 有损格式默认比特率
DEFAULT_BITRATE_MAP: Dict[str, str] = {
    "mp3": "320k",
    "m4a": "256k",
    "aac": "256k",
    "ogg": "192k",
}


def _get_codec(format_name: str) -> str:
    """获取目标格式对应的 FFmpeg 音频编码器名称。

    Args:
        format_name: 目标格式（不含前导点）

    Returns:
        编码器名称

    Raises:
        ValueError: 不支持的格式
    """
    codec = FORMAT_CODEC_MAP.get(format_name)
    if codec is None:
        raise ValueError(f"不支持的目标音频格式：{format_name}")
    return codec


def _get_default_bitrate(format_name: str) -> Optional[str]:
    """获取有损格式的默认比特率。

    Args:
        format_name: 目标格式

    Returns:
        比特率字符串（如 "320k"），无损格式返回 None
    """
    return DEFAULT_BITRATE_MAP.get(format_name)


def _is_lossless_format(format_name: str) -> bool:
    """判断目标格式是否为原生无损格式。

    Args:
        format_name: 目标格式

    Returns:
        是否为原生无损格式（WAV/FLAC）
    """
    return format_name in ("wav", "flac")


class AudioConvertError(RuntimeError):
    """音频转换异常类。

    当 FFmpeg 执行出错或转换失败时抛出。
    """

    def __init__(self, message: str, original_error: Exception | None = None):
        super().__init__(message)
        self.original_error = original_error


class AudioConverter:
    """音频格式转换器。

    支持 MP3/WAV/FLAC/M4A/OGG/AAC 六大主流格式互转，
    提供无损/有损模式切换，可自定义采样率、比特率、声道数等参数。

    Attributes:
        ffmpeg_path: FFmpeg 可执行文件路径
    """

    def __init__(self):
        """初始化音频转换器。

        Raises:
            FFmpegError: FFmpeg 未安装时抛出
        """
        self.ffmpeg_path = get_ffmpeg_path()

    def run(
        self,
        audio_path: str,
        target_format: str,
        lossless: bool = False,
        sample_rate: Optional[int] = None,
        bitrate: Optional[str] = None,
        channels: Optional[int] = None,
        output_path: Optional[str] = None,
    ) -> Dict:
        """执行单个音频转换。

        Args:
            audio_path: 音频文件路径
            target_format: 目标格式（mp3/wav/flac/m4a/ogg/aac）
            lossless: 是否使用无损模式，默认 False
            sample_rate: 采样率（可选，如 44100）
            bitrate: 比特率（可选，如 "320k"）
            channels: 声道数（可选，1 或 2）
            output_path: 输出路径（可选，默认自动生成）

        Returns:
            dict: {
                "success": True/False,
                "output_path": "...",
                "format": "...",
                "message": "..."
            }

        Raises:
            AudioConvertError: 转换参数或执行出错时抛出
        """
        # 校验目标格式
        target_format = target_format.lower().lstrip(".")
        if target_format not in AUDIO_TARGET_FORMATS:
            supported = ", ".join(sorted(AUDIO_TARGET_FORMATS))
            raise ValueError(
                f"不支持的目标音频格式：{target_format}，"
                f"当前仅支持以下格式：{supported}"
            )

        # 校验输入文件存在性
        validate_file_exists(audio_path)

        # 校验输入文件是音频格式
        input_ext = get_file_format(audio_path)
        if not config.is_audio_format(input_ext) and not config.is_supported_format(input_ext):
            raise ValueError(f"输入文件不是受支持的音频格式：.{input_ext}")

        # 生成输出路径
        if output_path is None:
            output_path = get_output_path(audio_path, target_format)

        # 确保输出目录存在
        ensure_output_dir(audio_path, os.path.dirname(output_path))

        # 构建 FFmpeg 命令
        cmd = self._build_command(
            input_path=audio_path,
            output_path=output_path,
            target_format=target_format,
            lossless=lossless,
            sample_rate=sample_rate,
            bitrate=bitrate,
            channels=channels,
        )
        logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

        # 执行转换
        logger.info(f"开始转换音频：{audio_path} -> {target_format}")
        logger.debug(f"转换参数：lossless={lossless}, sample_rate={sample_rate}, bitrate={bitrate}, channels={channels}")
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                timeout=3600,  # 1 小时超时
            )

            if result.returncode != 0:
                error_msg = result.stderr.strip() or "未知错误"
                logger.warning(f"转换失败：{error_msg}")
                raise AudioConvertError(
                    f"音频转换失败：{error_msg}"
                )

            msg = f"转换成功：{os.path.basename(audio_path)} → {os.path.basename(output_path)}"
            logger.info(msg)
            return {
                "success": True,
                "output_path": os.path.abspath(output_path),
                "format": target_format,
                "message": msg,
            }

        except subprocess.TimeoutExpired:
            raise AudioConvertError("音频转换超时（超过 1 小时）")
        except FileNotFoundError as e:
            raise AudioConvertError(f"FFmpeg 执行文件未找到：{e}")

    def run_batch(
        self,
        file_list: List[str],
        target_format: str,
        lossless: bool = False,
        sample_rate: Optional[int] = None,
        bitrate: Optional[str] = None,
        channels: Optional[int] = None,
        output_dir: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Dict]:
        """批量转换音频文件。

        Args:
            file_list: 音频文件路径列表
            target_format: 目标格式
            lossless: 是否使用无损模式
            sample_rate: 采样率（可选）
            bitrate: 比特率（可选）
            channels: 声道数（可选）
            output_dir: 输出目录（可选，默认各自使用源文件同级 output/）
            progress_callback: 进度回调函数，参数为 (当前序号, 总数, 当前文件路径)

        Returns:
            list[dict]: 每个文件的转换结果字典列表
        """
        results = []
        total = len(file_list)
        logger.info(f"批量转换音频，共 {total} 个文件")

        for index, audio_path in enumerate(file_list, start=1):
            if progress_callback:
                progress_callback(index, total, audio_path)

            # 生成该文件的输出路径
            file_output = None
            if output_dir:
                basename = os.path.splitext(os.path.basename(audio_path))[0]
                file_output = os.path.join(
                    output_dir, f"{basename}.{target_format.lower()}"
                )

            try:
                result = self.run(
                    audio_path=audio_path,
                    target_format=target_format,
                    lossless=lossless,
                    sample_rate=sample_rate,
                    bitrate=bitrate,
                    channels=channels,
                    output_path=file_output,
                )
            except (FileNotFoundError, ValueError, AudioConvertError, FFmpegError) as e:
                result = {
                    "success": False,
                    "output_path": None,
                    "format": target_format,
                    "message": f"转换失败 [{os.path.basename(audio_path)}]：{str(e)}",
                }

            results.append(result)

        return results

    def _build_command(
        self,
        input_path: str,
        output_path: str,
        target_format: str,
        lossless: bool,
        sample_rate: Optional[int],
        bitrate: Optional[str],
        channels: Optional[int],
    ) -> List[str]:
        """构建 FFmpeg 转换命令。

        Args:
            input_path: 输入文件路径
            output_path: 输出文件路径
            target_format: 目标格式
            lossless: 是否无损
            sample_rate: 采样率
            bitrate: 比特率
            channels: 声道数

        Returns:
            FFmpeg 命令行参数列表
        """
        codec = _get_codec(target_format)
        cmd = [self.ffmpeg_path, "-i", input_path, "-acodec", codec]

        # 配置比特率 / 质量
        if lossless and _is_lossless_format(target_format):
            # 原生无损格式（WAV/FLAC）：不设比特率，保持无损
            pass
        elif lossless:
            # 有损格式但请求无损模式：使用最高质量
            cmd.extend(["-q:a", "0"])
        else:
            # 正常有损模式：使用指定比特率或默认值
            out_bitrate = bitrate or _get_default_bitrate(target_format)
            if out_bitrate:
                cmd.extend(["-b:a", out_bitrate])

        # 采样率
        if sample_rate is not None:
            cmd.extend(["-ar", str(sample_rate)])

        # 声道数
        if channels is not None:
            if channels not in (1, 2):
                raise ValueError(f"声道数仅支持 1（单声道）或 2（立体声），收到：{channels}")
            cmd.extend(["-ac", str(channels)])

        # 覆盖输出文件
        cmd.append("-y")
        cmd.append(output_path)

        return cmd
