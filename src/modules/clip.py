"""视频截取模块。

提供基于时间戳的视频片段精准截取功能，支持无损剪辑和重新编码两种模式。
"""

import logging
import os
import subprocess
from typing import List, Optional, Union

from src.core.ffmpeg_base import check_nvenc_support, get_ffmpeg_path, get_ffprobe_path, FFmpegError
from src.utils.config import config
from src.utils.file_helper import ensure_output_dir, validate_file_exists
from src.utils.time_parser import parse_time_to_seconds

logger = logging.getLogger(__name__)


def get_duration(video_path: str) -> float:
    """获取视频文件的总时长（秒）。

    使用 ffprobe 读取视频文件的 format.duration 信息。

    Args:
        video_path: 视频文件路径

    Returns:
        视频时长（秒，浮点数）

    Raises:
        FileNotFoundError: 视频文件不存在时抛出
        FFmpegError: ffprobe 执行失败或返回无效时长时抛出
    """
    validate_file_exists(video_path)
    ffprobe_path = get_ffprobe_path()

    try:
        result = subprocess.run(
            [ffprobe_path, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", video_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            text=True, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        raise FFmpegError("获取视频时长超时", original_error=e)
    except OSError as e:
        raise FFmpegError(f"ffprobe 执行失败：{e}", original_error=e)

    if result.returncode != 0:
        raise FFmpegError(
            f"ffprobe 获取时长失败：{result.stderr.strip()}"
        )

    stdout = result.stdout.strip()
    try:
        duration = float(stdout)
    except ValueError:
        raise FFmpegError(f"ffprobe 返回的时长无效：{stdout}")

    if duration < 0:
        raise FFmpegError(f"视频时长无效（负数）：{duration}")

    logger.debug(f"视频时长：{duration} 秒")
    return duration


def run(
    video_path: str,
    start_time: Union[str, int, float],
    end_time: Union[str, int, float],
    lossless: bool = True,
    output_path: Optional[str] = None,
) -> dict:
    """执行单个视频片段的截取。

    支持两种截取模式：
    - 无损剪辑（lossless=True）：使用 -c copy 直接复制流，速度快且不损失画质
    - 精确剪辑（lossless=False）：重新编码，可实现精确到帧的截取

    Args:
        video_path: 视频文件路径
        start_time: 开始时间，支持 "HH:MM:SS.mmm" 格式字符串或秒数
        end_time: 结束时间，支持 "HH:MM:SS.mmm" 格式字符串或秒数
        lossless: 是否使用无损剪辑模式，默认 True
        output_path: 输出文件路径（可选），未指定时自动在输出目录生成

    Returns:
        dict: 包含以下字段的字典：
            - success (bool): 是否成功
            - output_path (str): 输出文件路径
            - duration (float): 截取片段时长（秒）
            - message (str): 结果描述信息

    Raises:
        FileNotFoundError: 视频文件不存在时抛出
        ValueError: 时间参数无效时抛出（如开始时间 < 0、结束时间 ≤ 开始时间）
        FFmpegError: ffmpeg/ffprobe 执行失败时抛出
    """
    # ============================================================
    # 1. 校验视频文件存在性
    # ============================================================
    validate_file_exists(video_path)

    # ============================================================
    # 2. 校验文件格式（仅支持视频格式）
    # ============================================================
    ext = os.path.splitext(video_path)[1].lower().lstrip(".")
    if ext not in config.video_formats:
        raise ValueError(
            f"不支持的文件格式：.{ext}，"
            f"仅支持视频格式：{'、'.join(sorted(config.video_formats))}"
        )

    # ============================================================
    # 3. 解析时间参数为秒
    # ============================================================
    start_sec = parse_time_to_seconds(start_time)
    end_sec = parse_time_to_seconds(end_time)

    # ============================================================
    # 4. 获取视频总时长
    # ============================================================
    total_duration = get_duration(video_path)

    # ============================================================
    # 5. 校验时间参数
    # ============================================================
    if start_sec < 0:
        raise ValueError(f"开始时间不能为负数：{start_sec}")

    if start_sec > total_duration:
        raise ValueError(
            f"开始时间（{start_sec:.3f}秒）超出视频总时长（{total_duration:.3f}秒）"
        )

    if end_sec > total_duration:
        end_sec = total_duration

    if end_sec <= start_sec:
        raise ValueError(
            f"结束时间（{end_sec:.3f}秒）必须大于开始时间（{start_sec:.3f}秒）"
        )

    # ============================================================
    # 6. 确定输出路径
    # ============================================================
    if output_path is None:
        output_dir = ensure_output_dir(video_path)
        basename = os.path.splitext(os.path.basename(video_path))[0]
        source_ext = os.path.splitext(video_path)[1]
        output_path = os.path.join(output_dir, f"{basename}_clip{source_ext}")

    # 确保输出目录存在
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    # ============================================================
    # 7. 构建 ffmpeg 命令
    # ============================================================
    ffmpeg_path = get_ffmpeg_path()

    if lossless:
        # 无损剪辑：输入侧快速定位 + 流复制 + 保留原始时间戳
        cmd = [
            ffmpeg_path,
            "-ss", str(start_sec),
            "-to", str(end_sec),
            "-i", video_path,
            "-c", "copy",
            "-copyts",
            "-y",
            output_path,
        ]
    else:
        # 精确剪辑：输出侧精确定位 + 重新编码
        video_codec = "h264_nvenc" if check_nvenc_support() else "libx264"
        cmd = [
            ffmpeg_path,
            "-i", video_path,
            "-ss", str(start_sec),
            "-to", str(end_sec),
            "-c:v", video_codec,
            "-c:a", "aac",
            "-y",
            output_path,
        ]

    logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

    # ============================================================
    # 8. 执行 ffmpeg 命令
    # ============================================================
    try:
        proc_result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3600,
            text=True, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        return {
            "success": False,
            "output_path": output_path,
            "duration": end_sec - start_sec,
            "message": f"视频截取超时：{e}",
        }
    except OSError as e:
        return {
            "success": False,
            "output_path": output_path,
            "duration": end_sec - start_sec,
            "message": f"ffmpeg 执行失败：{e}",
        }

    if proc_result.returncode != 0:
        result = {
            "success": False,
            "output_path": output_path,
            "duration": end_sec - start_sec,
            "message": f"视频截取失败：{proc_result.stderr.strip()}",
        }
        logger.warning(result["message"])
        return result

    result = {
        "success": True,
        "output_path": os.path.abspath(output_path),
        "duration": end_sec - start_sec,
        "message": "视频截取成功",
    }
    logger.info(result["message"])
    return result


def run_batch(
    file_list: List[str],
    start_time: Union[str, int, float],
    end_time: Union[str, int, float],
    lossless: bool = True,
) -> List[dict]:
    """批量截取视频片段。

    对文件列表中的每个视频文件执行相同的截取操作。
    所有视频使用统一的开始时间和结束时间。

    Args:
        file_list: 视频文件路径列表
        start_time: 开始时间，支持 "HH:MM:SS.mmm" 格式字符串或秒数
        end_time: 结束时间，支持 "HH:MM:SS.mmm" 格式字符串或秒数
        lossless: 是否使用无损剪辑模式，默认 True

    Returns:
        List[dict]: 每个视频截取结果的字典列表，按输入顺序排列
    """
    results: List[dict] = []
    logger.info(f"批量截取视频，共 {len(file_list)} 个文件")
    for video_path in file_list:
        try:
            result = run(
                video_path=video_path,
                start_time=start_time,
                end_time=end_time,
                lossless=lossless,
            )
        except (FileNotFoundError, ValueError, FFmpegError) as e:
            result = {
                "success": False,
                "output_path": "",
                "duration": 0.0,
                "message": str(e),
            }
        results.append(result)
    return results
