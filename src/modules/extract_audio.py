"""音频提取模块。

提供从视频文件中提取音频轨道的能力，支持 MP3/WAV/FLAC/AAC 四种输出格式。
支持无损模式剥离（源编码与目标格式一致时直接复制）和自定义音频质量参数。
"""

import logging
import os
import subprocess
from typing import List

logger = logging.getLogger(__name__)

from src.core.ffmpeg_base import get_ffmpeg_path, get_ffprobe_path, FFmpegError
from src.utils.file_helper import (
    validate_file_exists,
    ensure_output_dir,
    get_output_path,
)


# 支持的音频输出格式集合
SUPPORTED_AUDIO_FORMATS = {"mp3", "wav", "flac", "aac"}

# 目标格式对应的音频编码器
AUDIO_ENCODING_MAP = {
    "mp3": "libmp3lame",
    "wav": "pcm_s16le",
    "flac": "flac",
    "aac": "aac",
}

# 各格式下支持无损复制的源音频编码集合
# 当源视频音频编码命中对应集合时，使用 -c copy 直接复制，避免二次编码
LOSSLESS_CODECS = {
    "mp3": {"mp3", "libmp3lame"},
    "wav": {"pcm_s16le", "pcm_u8"},
    "flac": {"flac"},
    "aac": {"aac"},
}


def _detect_audio_codec(video_path: str) -> str | None:
    """检测视频文件中第一个音频流的编码格式。

    Args:
        video_path: 视频文件路径

    Returns:
        音频编码名称（如 "aac"、"mp3"），若文件中没有音频流则返回 None

    Raises:
        FFmpegError: ffprobe 执行失败或返回非零退出码时抛出
    """
    ffprobe_path = get_ffprobe_path()
    cmd = [
        ffprobe_path,
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            raise FFmpegError(
                f"ffprobe 检测音频编码失败：{result.stderr.strip()}"
            )
        codec = result.stdout.strip()
        return codec if codec else None
    except subprocess.TimeoutExpired as e:
        raise FFmpegError("ffprobe 检测音频编码超时", original_error=e)


def run(
    video_path: str,
    audio_format: str = "mp3",
    bitrate: str | None = None,
    output_path: str | None = None,
) -> dict:
    """从视频文件中提取音频轨道。

    支持 MP3/WAV/FLAC/AAC 四种输出格式。
    当源视频音频编码与目标格式一致时，自动使用无损复制模式（-c copy），避免二次编码。
    提取的音频时长与原始视频完全一致。

    Args:
        video_path: 视频文件路径
        audio_format: 目标音频格式，默认为 "mp3"（支持 mp3/wav/flac/aac）
        bitrate: 音频比特率（可选，如 "192k"），仅对 MP3 和 AAC 格式生效
        output_path: 输出路径（可选），不指定时自动在源文件同级 output/ 目录生成

    Returns:
        包含提取结果的字典：
        {
            "success": True/False,
            "output_path": "输出文件路径",
            "format": "目标格式",
            "message": "处理结果描述"
        }
    """
    audio_format = audio_format.lower()

    logger.info(f"开始提取音频：{video_path} -> {audio_format}")

    # ================================================================
    # 1. 参数校验
    # ================================================================
    try:
        validate_file_exists(video_path)
    except FileNotFoundError as e:
        return {
            "success": False,
            "output_path": "",
            "format": audio_format,
            "message": str(e),
        }

    if audio_format not in SUPPORTED_AUDIO_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_FORMATS))
        return {
            "success": False,
            "output_path": "",
            "format": audio_format,
            "message": f"不支持的音频格式：{audio_format}，当前仅支持：{supported}",
        }

    # ================================================================
    # 2. 准备输出路径
    # ================================================================
    if output_path is None:
        output_path = get_output_path(video_path, audio_format)
    else:
        # 自定义输出路径时，确保其父目录存在
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

    # ================================================================
    # 3. 检测源音频编码，判断是否可无损复制
    # ================================================================
    ffmpeg_path = get_ffmpeg_path()
    use_copy = False

    source_codec = None
    probe_ok = False
    try:
        source_codec = _detect_audio_codec(video_path)
        probe_ok = True
    except FFmpegError:
        # ffprobe 失败时降级为编码模式，不中断整个流程
        pass

    # 源文件不含音频轨道：提前返回明确提示，避免 ffmpeg 报 "no stream"
    if probe_ok and source_codec is None:
        result_dict = {
            "success": False,
            "output_path": "",
            "format": audio_format,
            "message": "该视频文件不包含音频轨道，无法提取音频",
        }
        logger.warning(result_dict["message"])
        return result_dict

    if source_codec is not None:
        lossless_set = LOSSLESS_CODECS.get(audio_format, set())
        if source_codec.lower() in lossless_set:
            use_copy = True
            logger.debug(f"源音频编码 {source_codec} 与目标格式 {audio_format} 匹配，使用无损复制")

    # ================================================================
    # 4. 构建 FFmpeg 命令
    # ================================================================
    cmd = [ffmpeg_path, "-i", video_path, "-vn"]

    if use_copy:
        # 无损复制模式：不重新编码，直接复制音频流
        cmd.extend(["-c:a", "copy"])
    else:
        encoder = AUDIO_ENCODING_MAP.get(audio_format, "libmp3lame")
        cmd.extend(["-c:a", encoder])
        # 比特率仅对 MP3 和 AAC 格式生效，且仅在编码模式下有意义
        if bitrate is not None and audio_format in ("mp3", "aac"):
            cmd.extend(["-b:a", bitrate])

    cmd.extend(["-y", output_path])

    logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

    # ================================================================
    # 5. 执行 FFmpeg
    # ================================================================
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            error_msg = result.stderr.strip()
            result_dict = {
                "success": False,
                "output_path": output_path,
                "format": audio_format,
                "message": f"音频提取失败：{error_msg}",
            }
            logger.warning(result_dict["message"])
            return result_dict

        mode = "无损复制" if use_copy else "编码"
        result_dict = {
            "success": True,
            "output_path": output_path,
            "format": audio_format,
            "message": f"音频提取成功（{mode}模式），输出文件：{output_path}",
        }
        logger.info(result_dict["message"])
        return result_dict
    except subprocess.TimeoutExpired:
        result_dict = {
            "success": False,
            "output_path": output_path,
            "format": audio_format,
            "message": "音频提取超时",
        }
        logger.warning(result_dict["message"])
        return result_dict
    except FFmpegError as e:
        result_dict = {
            "success": False,
            "output_path": output_path,
            "format": audio_format,
            "message": f"FFmpeg 执行失败：{e}",
        }
        logger.warning(result_dict["message"])
        return result_dict


def run_batch(file_list: List[str], **kwargs) -> List[dict]:
    """批量从视频文件中提取音频轨道。

    对文件列表中的每个视频依次执行音频提取，每个文件的处理结果独立返回。
    支持传入与 run() 相同的可选参数（audio_format, bitrate, output_path 等）。
    注意：output_path 在批处理中会被每个文件共享，通常建议在批处理中不传 output_path，
    让系统自动为每个文件生成独立的输出路径。

    Args:
        file_list: 视频文件路径列表
        **kwargs: 传递给 run() 的额外参数

    Returns:
        每个文件提取结果的字典列表，顺序与输入 file_list 一致
    """
    logger.info(f"批量提取音频，共 {len(file_list)} 个文件")
    results: List[dict] = []
    for video_path in file_list:
        result = run(video_path, **kwargs)
        results.append(result)
    return results


def extract_audio_for_whisper(video_path: str, output_path: str | None = None) -> str:
    """从视频中提取符合 Whisper 输入的音频（16kHz 单声道 WAV）。

    直接使用 FFmpeg 以 -ac 1 -ar 16000 参数提取，不依赖 pydub。

    Args:
        video_path: 视频文件路径
        output_path: 输出路径（可选），不指定时自动在视频文件同级 output/ 目录
                     生成 "{视频文件名}_whisper.wav"

    Returns:
        输出文件的完整路径

    Raises:
        RuntimeError: 执行失败时抛出，包含中文错误信息
    """
    logger.info(f"开始提取 Whisper 音频：{video_path}")
    logger.debug("提取参数：单声道 16kHz PCM WAV")

    # 1. 校验输入文件
    try:
        validate_file_exists(video_path)
    except FileNotFoundError as e:
        raise RuntimeError(f"输入视频文件不存在：{video_path}") from e

    # 2. 准备输出路径
    if output_path is None:
        out_dir = ensure_output_dir(video_path)
        basename = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(out_dir, f"{basename}_whisper.wav")
    else:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

    # 2.1 提前检测是否含音频轨道，无声视频无需走 ffmpeg
    try:
        if _detect_audio_codec(video_path) is None:
            raise RuntimeError("该视频文件不包含音频轨道，无法进行语音识别")
    except FFmpegError:
        # ffprobe 失败时仍尝试 ffmpeg，由后续步骤兜底
        pass

    # 3. 构建 FFmpeg 命令
    ffmpeg_path = get_ffmpeg_path()
    cmd = [
        ffmpeg_path,
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-y",
        output_path,
    ]

    logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

    # 4. 执行 FFmpeg
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            error_msg = result.stderr.strip()
            raise RuntimeError(f"Whisper 音频提取失败：{error_msg}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Whisper 音频提取超时")
    except OSError as e:
        raise RuntimeError(f"FFmpeg 执行失败：{e}")

    logger.info(f"Whisper 音频提取完成：{output_path}")
    return output_path
