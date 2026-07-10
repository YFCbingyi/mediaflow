"""视频格式转换模块。

提供视频格式转换功能，支持主流视频格式（MP4/MOV/MKV/FLV/AVI/WebM）双向互转。
内置 3 套预设模板（short_video / hd / economy），支持自定义分辨率、帧率、码率参数。
"""

import logging
import os
import subprocess
from typing import Dict, List, Optional

from src.core.ffmpeg_base import check_nvenc_support, get_ffmpeg_path, FFmpegError
from src.utils.config import config
from src.utils.file_helper import (
    ensure_output_dir,
    get_file_format,
    get_output_path,
    validate_file_exists,
)

logger = logging.getLogger(__name__)

# 本模块支持的转换格式
SUPPORTED_SOURCE_FORMATS: set = {"mp4", "mov", "mkv", "flv", "avi", "webm"}
SUPPORTED_TARGET_FORMATS: set = {"mp4", "mov", "mkv", "flv", "avi", "webm"}

# ---------------------------------------------------------------------------
# 预设模板
# ---------------------------------------------------------------------------
_PRESETS: Dict[str, Dict] = {
    "short_video": {
        "resolution": "1080x1920",
        "frame_rate": 30,
        "bitrate": "2M",
        "description": "短视频预设：1080x1920, 30fps, 2Mbps，适合竖屏短视频平台",
    },
    "hd": {
        "resolution": "1920x1080",
        "frame_rate": 24,
        "bitrate": "4M",
        "description": "高清预设：1920x1080, 24fps, 4Mbps，适合本地存储",
    },
    "economy": {
        "resolution": "854x480",
        "frame_rate": 24,
        "bitrate": "1M",
        "description": "省流量预设：854x480, 24fps, 1Mbps，适合网络传输",
    },
}

# libx265 编码器可用性缓存
_libx265_available: Optional[bool] = None


# ---------------------------------------------------------------------------
# 编码器查询
# ---------------------------------------------------------------------------
def _get_video_codec(target_format: str) -> str:
    """根据目标格式返回推荐的视频编码器。"""
    codec_map = {
        "mp4": "libx264",
        "mov": "libx264",
        "mkv": "libx265",
        "flv": "libx264",
        "avi": "libx264",
        "webm": "libvpx",
    }
    return codec_map.get(target_format, "libx264")


def _get_audio_codec(target_format: str) -> str:
    """根据目标格式返回推荐的音频编码器。"""
    codec_map = {
        "mp4": "aac",
        "mov": "aac",
        "mkv": "aac",
        "flv": "aac",
        "avi": "aac",
        "webm": "libopus",
    }
    return codec_map.get(target_format, "aac")


def _check_libx265_support(ffmpeg_path: str) -> bool:
    """检查 FFmpeg 是否支持 libx265 编码器（结果会被缓存）。"""
    global _libx265_available
    if _libx265_available is not None:
        return _libx265_available
    try:
        result = subprocess.run(
            [ffmpeg_path, "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            text=True, encoding="utf-8", errors="replace",
        )
        _libx265_available = "libx265" in result.stdout
    except (subprocess.TimeoutExpired, OSError):
        _libx265_available = False
    logger.debug(f"libx265 编码器可用性检测结果：{_libx265_available}")
    return _libx265_available


# ---------------------------------------------------------------------------
# FFmpeg 命令行构建
# ---------------------------------------------------------------------------
def _build_ffmpeg_args(
    ffmpeg_path: str,
    input_path: str,
    output_path: str,
    target_format: str,
    resolution: Optional[str] = None,
    frame_rate: Optional[int] = None,
    bitrate: Optional[str] = None,
) -> List[str]:
    """构建 FFmpeg 命令行参数列表。"""
    video_codec = _get_video_codec(target_format)
    audio_codec = _get_audio_codec(target_format)

    # MKV 默认 libx265，若不支持则降级为 libx264
    if video_codec == "libx265" and not _check_libx265_support(ffmpeg_path):
        video_codec = "libx264"

    # libx264 编码时自动检测并使用 NVENC 硬件加速
    if video_codec == "libx264" and check_nvenc_support():
        video_codec = "h264_nvenc"

    cmd = [ffmpeg_path, "-i", input_path]

    # 视频编码
    cmd.extend(["-c:v", video_codec])

    if resolution:
        cmd.extend(["-s", resolution])
    if frame_rate:
        cmd.extend(["-r", str(frame_rate)])
    if bitrate:
        cmd.extend(["-b:v", bitrate])
    elif target_format == "webm":
        # libvpx (VP8) 默认比特率仅 200k，画质很差；
        # 改用恒定质量模式（-crf 10 + -b:v 0）保持与之前相当画质且大幅提升速度
        cmd.extend(["-crf", "10", "-b:v", "0"])

    # 音频编码
    cmd.extend(["-c:a", audio_codec])

    # 覆盖输出文件
    cmd.append("-y")
    cmd.append(output_path)

    return cmd


# ---------------------------------------------------------------------------
# 公开方法
# ---------------------------------------------------------------------------
def get_presets() -> Dict[str, dict]:
    """获取预设模板字典。

    Returns:
        预设模板字典，键为模板名称，值为模板参数字典（含 description）
    """
    return dict(_PRESETS)


def run(
    video_path: str,
    target_format: str,
    preset: Optional[str] = None,
    resolution: Optional[str] = None,
    frame_rate: Optional[int] = None,
    bitrate: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict:
    """执行单个视频格式转换。

    Args:
        video_path:      视频文件路径
        target_format:   目标格式（如 "mp4"、"mkv"、"mov"）
        preset:          预设模板名称，可选 "short_video"/"hd"/"economy"
        resolution:      自定义分辨率（可选，如 "1920x1080"）
        frame_rate:      自定义帧率（可选，如 30）
        bitrate:         自定义视频码率（可选，如 "2M"）
        output_path:     输出路径（可选，默认自动生成）

    Returns:
        dict: {"success": bool, "output_path": str, "format": str, "message": str}
    """
    # 提前声明，供异常处理分支使用
    resolved_output = ""

    try:
        # ---- 1. 校验源文件存在 ----
        validate_file_exists(video_path)

        # ---- 2. 校验源格式 ----
        source_format = get_file_format(video_path)
        if source_format not in SUPPORTED_SOURCE_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_SOURCE_FORMATS))
            return {
                "success": False,
                "output_path": "",
                "format": target_format,
                "message": f"不支持的源视频格式：.{source_format}，本模块仅支持：{supported}",
            }

        # ---- 3. 标准化目标格式并校验 ----
        target_format = target_format.lower().lstrip(".")
        if target_format not in SUPPORTED_TARGET_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_TARGET_FORMATS))
            return {
                "success": False,
                "output_path": "",
                "format": target_format,
                "message": f"不支持的目标视频格式：.{target_format}，本模块仅支持：{supported}",
            }

        # ---- 4. 校验预设模板名称 ----
        if preset is not None and preset not in _PRESETS:
            preset_names = ", ".join(sorted(_PRESETS.keys()))
            return {
                "success": False,
                "output_path": "",
                "format": target_format,
                "message": f"无效的预设模板名称：'{preset}'，可选预设：{preset_names}",
            }

        # ---- 5. 合并预设参数与自定义参数（自定义优先） ----
        effective_resolution = resolution
        effective_frame_rate = frame_rate
        effective_bitrate = bitrate

        if preset is not None:
            p = _PRESETS[preset]
            if effective_resolution is None:
                effective_resolution = p["resolution"]
            if effective_frame_rate is None:
                effective_frame_rate = p["frame_rate"]
            if effective_bitrate is None:
                effective_bitrate = p["bitrate"]

        # ---- 6. 确定输出路径 ----
        if output_path is None:
            resolved_output = get_output_path(video_path, target_format)
        else:
            resolved_output = os.path.abspath(output_path)
            out_dir = os.path.dirname(resolved_output)
            ensure_output_dir(video_path, out_dir)

        # ---- 7. 获取 FFmpeg 并构建命令 ----
        ffmpeg_path = get_ffmpeg_path()
        cmd = _build_ffmpeg_args(
            ffmpeg_path=ffmpeg_path,
            input_path=os.path.abspath(video_path),
            output_path=resolved_output,
            target_format=target_format,
            resolution=effective_resolution,
            frame_rate=effective_frame_rate,
            bitrate=effective_bitrate,
        )

        logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

        # ---- 8. 执行转换 ----
        logger.info(f"开始转换视频：{video_path} -> {target_format}")
        logger.debug(f"转换参数：preset={preset}, resolution={effective_resolution}, bitrate={effective_bitrate}")
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3600,
            text=True, encoding="utf-8", errors="replace",
        )

        if proc.returncode != 0:
            error_detail = proc.stderr.strip() or f"FFmpeg 退出码：{proc.returncode}"
            result = {
                "success": False,
                "output_path": resolved_output,
                "format": target_format,
                "message": f"视频转换失败：{error_detail}",
            }
            logger.warning(result["message"])
            return result

        result = {
            "success": True,
            "output_path": resolved_output,
            "format": target_format,
            "message": f"视频转换成功：{os.path.basename(video_path)} -> {os.path.basename(resolved_output)}",
        }
        logger.info(result["message"])
        return result

    except FileNotFoundError:
        return {
            "success": False,
            "output_path": "",
            "format": target_format,
            "message": f"文件不存在：{video_path}",
        }
    except FFmpegError as e:
        return {
            "success": False,
            "output_path": "",
            "format": target_format,
            "message": str(e),
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "output_path": resolved_output,
            "format": target_format,
            "message": "视频转换超时（超过 1 小时）",
        }
    except Exception as e:
        return {
            "success": False,
            "output_path": resolved_output,
            "format": target_format,
            "message": f"视频转换过程出现异常：{str(e)}",
        }


def run_batch(file_list: List[str], **kwargs) -> List[Dict]:
    """批量执行视频格式转换。

    对 file_list 中的每个视频文件依次调用 :func:`run`。
    除 ``file_list`` 外的所有参数通过 ``**kwargs`` 透传（如 target_format、preset 等）。

    Args:
        file_list:  视频文件路径列表
        **kwargs:   传递给 :func:`run` 的额外参数

    Returns:
        每个文件转换结果的字典列表，顺序与输入一致
    """
    results: List[Dict] = []
    for video_path in file_list:
        result = run(video_path, **kwargs)
        results.append(result)
    return results
