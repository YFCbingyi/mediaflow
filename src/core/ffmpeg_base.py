"""FFmpeg 基础初始化与全局配置模块。

提供 FFmpeg 可执行文件检测、路径获取、可用性检查等功能。
支持 Windows（.exe 后缀检测）、macOS、Linux 三大平台。
"""

import logging
import os
import platform
import shutil
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)


class FFmpegError(RuntimeError):
    """FFmpeg 相关异常类。

    当 FFmpeg/FFprobe 不可用、执行出错或返回非零退出码时抛出。
    """

    def __init__(self, message: str, original_error: Exception | None = None):
        super().__init__(message)
        self.original_error = original_error


def _get_executable_name(base_name: str) -> str:
    """根据当前平台返回可执行文件名。

    Args:
        base_name: 基础名称（如 "ffmpeg"）

    Returns:
        带平台后缀的可执行文件名（Windows 下加 .exe）
    """
    if platform.system() == "Windows":
        return f"{base_name}.exe"
    return base_name


def get_ffmpeg_path() -> str:
    """检测并返回 FFmpeg 可执行文件的完整路径。

    使用 shutil.which 在系统 PATH 中查找 FFmpeg。
    支持 Windows（自动添加 .exe 后缀）、macOS、Linux。

    Returns:
        FFmpeg 可执行文件的绝对路径

    Raises:
        FFmpegError: 当 FFmpeg 未安装或不在系统 PATH 中时抛出
    """
    ffmpeg_name = _get_executable_name("ffmpeg")
    ffmpeg_path = shutil.which(ffmpeg_name)

    if ffmpeg_path is None:
        logger.warning("未在系统 PATH 中找到 FFmpeg 可执行文件")
        raise FFmpegError(
            "未找到 FFmpeg，请确保已安装 FFmpeg 并将其所在目录添加到系统环境变量 PATH 中。\n"
            "下载地址：https://ffmpeg.org/download.html"
        )

    ffmpeg_path = os.path.abspath(ffmpeg_path)
    logger.debug(f"FFmpeg 路径已检测：{ffmpeg_path}")
    return ffmpeg_path


def get_ffprobe_path() -> str:
    """检测并返回 FFprobe 可执行文件的完整路径。

    使用 shutil.which 在系统 PATH 中查找 FFprobe。
    通常 FFprobe 与 FFmpeg 在同一目录下。

    Returns:
        FFprobe 可执行文件的绝对路径

    Raises:
        FFmpegError: 当 FFprobe 未安装或不在系统 PATH 中时抛出
    """
    ffprobe_name = _get_executable_name("ffprobe")
    ffprobe_path = shutil.which(ffprobe_name)

    if ffprobe_path is None:
        logger.warning("未在系统 PATH 中找到 FFprobe 可执行文件")
        raise FFmpegError(
            "未找到 FFprobe，请确保已安装 FFmpeg（包含 ffprobe）并将其所在目录添加到系统环境变量 PATH 中。\n"
            "下载地址：https://ffmpeg.org/download.html"
        )

    ffprobe_path = os.path.abspath(ffprobe_path)
    logger.debug(f"FFprobe 路径已检测：{ffprobe_path}")
    return ffprobe_path


def check_ffmpeg() -> bool:
    """检查 FFmpeg 是否可用。

    尝试通过 subprocess 运行 "ffmpeg -version" 来验证 FFmpeg 可执行文件
    不仅能被找到，还能正常执行。

    Returns:
        True 表示 FFmpeg 可用，False 表示不可用
    """
    try:
        ffmpeg_path = get_ffmpeg_path()
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if result.returncode == 0:
            logger.debug("FFmpeg 可用性检查通过")
        return result.returncode == 0
    except (FFmpegError, FileNotFoundError, subprocess.TimeoutExpired):
        return False
    except OSError:
        return False


def check_ffprobe() -> bool:
    """检查 FFprobe 是否可用。

    尝试通过 subprocess 运行 "ffprobe -version" 来验证 FFprobe 可执行文件
    不仅能被找到，还能正常执行。

    Returns:
        True 表示 FFprobe 可用，False 表示不可用
    """
    try:
        ffprobe_path = get_ffprobe_path()
        result = subprocess.run(
            [ffprobe_path, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if result.returncode == 0:
            logger.debug("FFprobe 可用性检查通过")
        return result.returncode == 0
    except (FFmpegError, FileNotFoundError, subprocess.TimeoutExpired):
        return False
    except OSError:
        return False


# NVENC 编码器可用性缓存
_nvenc_available: Optional[bool] = None


def check_nvenc_support() -> bool:
    """检查 FFmpeg 是否支持 h264_nvenc 编码器（结果会被缓存）。

    不仅检查编码器是否编译进 FFmpeg，还会验证 CUDA 运行时库是否可用。
    在 Docker 等无 GPU 环境下，即使 FFmpeg 编译了 nvenc 支持也无法使用。

    Returns:
        支持时返回 True
    """
    global _nvenc_available
    if _nvenc_available is not None:
        return _nvenc_available
    try:
        ffmpeg_path = get_ffmpeg_path()
        result = subprocess.run(
            [ffmpeg_path, "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            text=True, encoding="utf-8", errors="replace",
        )
        if "h264_nvenc" not in result.stdout:
            _nvenc_available = False
        else:
            # 编码器存在，但还需要验证 CUDA 运行时库是否可用
            import ctypes
            try:
                ctypes.CDLL("libcuda.so.1")
                _nvenc_available = True
            except OSError:
                logger.info("h264_nvenc 编码器已编译，但 CUDA 运行时库不可用（无 GPU），将使用软件编码")
                _nvenc_available = False
    except (FFmpegError, FileNotFoundError, subprocess.TimeoutExpired):
        _nvenc_available = False
    except OSError:
        _nvenc_available = False
    logger.debug(f"h264_nvenc 编码器可用性：{_nvenc_available}")
    return _nvenc_available


def get_ffmpeg_version() -> str:
    """获取 FFmpeg 版本信息。

    Returns:
        FFmpeg 版本字符串（仅第一行）

    Raises:
        FFmpegError: 当 FFmpeg 不可用时抛出
    """
    ffmpeg_path = get_ffmpeg_path()
    try:
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0:
            version = result.stdout.split("\n")[0].strip()
            logger.debug(f"FFmpeg 版本：{version}")
            return version
        raise FFmpegError(f"FFmpeg 返回非零退出码：{result.returncode}")
    except subprocess.TimeoutExpired as e:
        raise FFmpegError("FFmpeg 版本检测超时", original_error=e)
