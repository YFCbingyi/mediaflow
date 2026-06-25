"""视频合并模块。

支持将多个视频文件合并为一个，提供无损合并（流复制）和重新编码两种模式。
无损合并要求所有视频的编码参数一致，不一致时自动降级为重新编码。
"""

import logging
import os
import subprocess
import tempfile
from typing import Dict, List, Optional

from src.core.ffmpeg_base import check_nvenc_support, get_ffmpeg_path, get_ffprobe_path, FFmpegError
from src.utils.file_helper import (
    ensure_output_dir,
    get_file_format,
    validate_file_exists,
)

logger = logging.getLogger(__name__)

# 支持的输入格式
SUPPORTED_FORMATS: set = {"mp4", "mov", "mkv", "flv", "avi", "webm", "ts", "mts", "m2ts"}

# 默认输出格式
DEFAULT_OUTPUT_FORMAT = "mp4"


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _get_codec_info(ffprobe_path: str, video_path: str) -> Optional[Dict]:
    """获取视频文件的编码器信息，用于判断文件间编码参数是否一致。

    Args:
        ffprobe_path: ffprobe 可执行文件路径
        video_path: 视频文件路径

    Returns:
        包含编码参数和流顺序的字典，或 None
    """
    try:
        result = subprocess.run(
            [
                ffprobe_path, "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                video_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            return None

        import json
        data = json.loads(result.stdout)

        vcodec = None
        acodec = None
        width = None
        height = None
        pix_fmt = None
        has_b_frames = None
        level = None
        stream_types = []

        for stream in data.get("streams", []):
            codec_type = stream.get("codec_type")
            stream_types.append(codec_type)
            if codec_type == "video":
                vcodec = stream.get("codec_name")
                width = stream.get("width")
                height = stream.get("height")
                pix_fmt = stream.get("pix_fmt")
                has_b_frames = stream.get("has_b_frames")
                level = stream.get("level")
            elif codec_type == "audio":
                acodec = stream.get("codec_name")

        return {
            "vcodec": vcodec,
            "acodec": acodec,
            "width": width,
            "height": height,
            "pix_fmt": pix_fmt,
            "has_b_frames": has_b_frames,
            "level": level,
            "stream_types": stream_types,
        }
    except Exception:
        logger.debug(f"获取编码信息失败：{video_path}", exc_info=True)
        return None


def _check_codec_consistency(file_list: List[str]) -> bool:
    """检查所有视频文件的编码参数是否一致（无损合并的前提条件）。

    校验项：编码器、分辨率、像素格式、B帧、流顺序。
    任意一项不一致时返回 False，触发重新编码降级。

    Args:
        file_list: 视频文件路径列表

    Returns:
        编码参数一致时返回 True
    """
    ffprobe_path = get_ffprobe_path()
    first_info = _get_codec_info(ffprobe_path, file_list[0])
    if first_info is None:
        return False

    for file_path in file_list[1:]:
        info = _get_codec_info(ffprobe_path, file_path)
        if info is None:
            return False
        # 对比关键编码参数
        for key in ("vcodec", "acodec", "width", "height", "pix_fmt",
                     "has_b_frames", "level", "stream_types"):
            if info.get(key) != first_info.get(key):
                logger.debug(
                    f"编码参数不一致（{key}）：{file_list[0]}={first_info.get(key)}, "
                    f"{file_path}={info.get(key)}"
                )
                return False

    return True


def _create_concat_file(file_list: List[str]) -> str:
    """为 concat demuxer 创建文件列表文件。

    将所有视频文件路径写入一个临时文本文件中，每行格式：
    file '/path/to/video.mp4'

    Args:
        file_list: 视频文件路径列表

    Returns:
        临时文件路径，调用方负责删除
    """
    fd, temp_path = tempfile.mkstemp(suffix=".txt", prefix="mediaflow_concat_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for file_path in file_list:
            # concat demuxer 要求路径用单引号包裹，且路径中的单引号需转义
            escaped = file_path.replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
    logger.debug(f"合并文件列表已生成：{temp_path}，共 {len(file_list)} 个文件")
    return temp_path


def _get_output_format(file_paths: List[str], output_path: Optional[str]) -> str:
    """确定输出格式。

    Args:
        file_paths: 输入视频路径列表
        output_path: 用户指定的输出路径（可选）

    Returns:
        输出格式（小写，无前导点）
    """
    if output_path:
        return get_file_format(output_path)
    # 以第一个视频的格式为准
    return get_file_format(file_paths[0]) or DEFAULT_OUTPUT_FORMAT


# ---------------------------------------------------------------------------
# 公开方法
# ---------------------------------------------------------------------------

def run(
    file_list: List[str],
    output_path: Optional[str] = None,
    codec: Optional[str] = None,
    lossless: bool = True,
    speed: str = "fast",
) -> Dict:
    """执行视频合并操作。

    将多个视频文件合并为一个。默认尝试无损合并（流复制），
    当视频编码参数不一致时自动降级为重新编码。

    Args:
        file_list:   视频文件路径列表（至少 2 个）
        output_path: 输出文件路径（可选，默认自动生成）
        codec:       视频编码器（可选，如 libx264/h264_nvenc 等），仅在重新编码时生效
        lossless:    是否优先尝试无损合并（流复制），默认 True
        speed:       重新编码速度预设（fast / balanced / best），默认 fast

    Returns:
        dict: {"success": bool, "output_path": str, "message": str, "mode": str}
    """
    resolved_output = ""

    try:
        # ============================================================
        # 1. 参数校验
        # ============================================================
        if len(file_list) < 2:
            return {
                "success": False,
                "output_path": "",
                "message": "至少需要 2 个视频文件才能进行合并",
            }

        # 校验所有文件存在且格式支持
        for file_path in file_list:
            validate_file_exists(file_path)
            ext = get_file_format(file_path)
            if ext not in SUPPORTED_FORMATS:
                supported = ", ".join(sorted(SUPPORTED_FORMATS))
                return {
                    "success": False,
                    "output_path": "",
                    "message": f"不支持的文件格式：.{ext}，本模块仅支持：{supported}",
                }

        # ============================================================
        # 2. 确定输出路径
        # ============================================================
        output_format = _get_output_format(file_list, output_path)
        if output_path:
            resolved_output = os.path.abspath(output_path)
        else:
            # 与第一个视频同目录，文件名取前两个文件名的缩写
            first_stem = os.path.splitext(os.path.basename(file_list[0]))[0]
            last_stem = os.path.splitext(os.path.basename(file_list[-1]))[0]
            output_dir = ensure_output_dir(file_list[0], None)
            resolved_output = os.path.join(
                output_dir,
                f"merge_{first_stem}_{last_stem}.{output_format}",
            )

        ensure_output_dir(resolved_output)

        # ============================================================
        # 3. 构建并执行 FFmpeg 命令
        # ============================================================
        ffmpeg_path = get_ffmpeg_path()
        ffprobe_path = get_ffprobe_path()

        # 判断是否可以使用无损合并
        can_lossless = lossless and _check_codec_consistency(file_list)

        if can_lossless:
            logger.info("视频编码参数一致，使用无损合并模式")
            concat_file = _create_concat_file(file_list)
            try:
                cmd = [
                    ffmpeg_path,
                    "-f", "concat",
                    "-safe", "0",
                    "-i", concat_file,
                    "-c", "copy",
                    "-y",
                    resolved_output,
                ]
                logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=7200,
                    text=True, encoding="utf-8", errors="replace",
                )

                if proc.returncode != 0:
                    # 无损合并失败，自动降级为重新编码
                    logger.warning(
                        f"无损合并失败（退出码 {proc.returncode}），自动降级为重新编码"
                    )
                    logger.debug(f"无损合并 stderr：{proc.stderr.strip()[:500]}")
                    can_lossless = False
            finally:
                try:
                    os.unlink(concat_file)
                except OSError:
                    pass

        if not can_lossless:
            logger.info("使用重新编码模式合并视频")
            # 构建 concat filter 命令
            cmd = _build_remux_cmd(
                ffmpeg_path=ffmpeg_path,
                file_list=file_list,
                output_path=resolved_output,
                output_format=output_format,
                codec=codec,
                speed=speed,
            )
            logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=7200,
                text=True, encoding="utf-8", errors="replace",
            )

            if proc.returncode != 0:
                error_details = proc.stderr.strip() or f"FFmpeg 退出码：{proc.returncode}"
                result = {
                    "success": False,
                    "output_path": resolved_output,
                    "message": f"视频合并失败：{error_details}",
                }
                logger.warning(result["message"])
                return result

        result = {
            "success": True,
            "output_path": resolved_output,
            "message": f"视频合并成功，共合并 {len(file_list)} 个文件",
            "mode": "lossless" if can_lossless else "remux",
        }
        logger.info(result["message"])
        return result

    except FileNotFoundError as e:
        return {"success": False, "output_path": "", "message": str(e)}
    except FFmpegError as e:
        return {"success": False, "output_path": "", "message": str(e)}
    except Exception as e:
        return {
            "success": False,
            "output_path": resolved_output,
            "message": f"视频合并异常：{e}",
        }


def _build_remux_cmd(
    ffmpeg_path: str,
    file_list: List[str],
    output_path: str,
    output_format: str,
    codec: Optional[str] = None,
    speed: str = "fast",
) -> List[str]:
    """构建重新编码模式的 FFmpeg concat filter 命令。

    使用 concat video filter 合并多个视频（支持不同编码参数），
    所有视频流通过 concat 滤镜拼接。

    speed 预设：
      - fast:     优先 NVENC（快 5-10x），否则 libx264 preset=fast
      - balanced: libx264 preset=medium（默认平衡）
      - best:     libx264 preset=slow（画质最好）

    Args:
        ffmpeg_path: FFmpeg 可执行文件路径
        file_list:   视频文件路径列表
        output_path: 输出文件路径
        output_format: 输出格式
        codec:       视频编码器（可选），指定后覆盖 speed 预设
        speed:       编码速度预设（fast / balanced / best）

    Returns:
        FFmpeg 命令行参数列表
    """
    # 对每个输入文件使用 -i 参数
    cmd = [ffmpeg_path]
    for file_path in file_list:
        cmd.extend(["-i", file_path])

    # 构建 concat filter 字符串：concat=n=输入数量:v=1:a=1
    input_count = len(file_list)
    filter_str = f"concat=n={input_count}:v=1:a=1"

    # 确定编码器
    if codec:
        video_codec = codec
    elif speed == "fast" and check_nvenc_support():
        video_codec = "h264_nvenc"
    else:
        video_codec = _get_default_vcodec(output_format)

    audio_codec = _get_default_acodec(output_format)

    # 编码速度参数
    cmd.extend([
        "-filter_complex", filter_str,
        "-c:v", video_codec,
        "-c:a", audio_codec,
    ])

    if video_codec == "h264_nvenc":
        # NVENC 速度预设：p1=最快，p7=最慢但画质最好
        nvenc_presets = {"fast": "p1", "balanced": "p4", "best": "p7"}
        cmd.extend(["-preset", nvenc_presets.get(speed, "p1")])
    elif video_codec == "libx264":
        # libx264 速度预设
        x264_presets = {"fast": "fast", "balanced": "medium", "best": "slow"}
        cmd.extend(["-preset", x264_presets.get(speed, "fast")])

    cmd.extend(["-y", output_path])
    return cmd


def _get_default_vcodec(output_format: str) -> str:
    """根据输出格式返回默认视频编码器。"""
    codec_map = {
        "mp4": "libx264",
        "mov": "libx264",
        "mkv": "libx265",
        "flv": "libx264",
        "avi": "libx264",
        "webm": "libvpx-vp9",
    }
    return codec_map.get(output_format, "libx264")


def _get_default_acodec(output_format: str) -> str:
    """根据输出格式返回默认音频编码器。"""
    codec_map = {
        "mp4": "aac",
        "mov": "aac",
        "mkv": "aac",
        "flv": "aac",
        "avi": "aac",
        "webm": "libopus",
    }
    return codec_map.get(output_format, "aac")


def run_batch(batch_list: List[List[str]], **kwargs) -> List[Dict]:
    """批量执行视频合并任务。

    batch_list 的每个元素是一个文件路径列表（即一次合并任务的输入）。

    Args:
        batch_list: 合并任务列表，每个元素为视频文件路径列表
        **kwargs:   传递给 :func:`run` 的额外参数

    Returns:
        每个合并任务的结果字典列表
    """
    results: List[Dict] = []
    for files in batch_list:
        result = run(files, **kwargs)
        results.append(result)
    return results
