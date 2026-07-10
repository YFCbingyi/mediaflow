"""视频转 GIF 模块。

提供视频文件转换为 GIF 动图功能，支持自定义帧率、分辨率、
时间裁剪、循环次数，以及调色板优化（高质量输出）。
"""

import logging
import os
import subprocess
from typing import Dict, List, Optional, Union

from src.core.ffmpeg_base import get_ffmpeg_path, get_ffprobe_path, FFmpegError
from src.utils.file_helper import (
    ensure_output_dir,
    get_file_format,
    get_output_path,
    validate_file_exists,
)

logger = logging.getLogger(__name__)

# GIF 时长建议阈值（秒）
GIF_RECOMMENDED_MAX = 30   # 超过此值建议截取片段
GIF_WARN_MAX = 120         # 超过此值强烈警告


# ---------------------------------------------------------------------------
# FFmpeg 命令行构建
# ---------------------------------------------------------------------------

def _build_ffmpeg_args(
    ffmpeg_path: str,
    input_path: str,
    output_path: str,
    fps: int = 10,
    width: int = 800,
    start_time: Optional[Union[int, float]] = None,
    duration: Optional[Union[int, float]] = None,
    loop: int = 0,
    use_palette: bool = True,
) -> List[str]:
    """构建 FFmpeg 视频转 GIF 命令行参数列表。

    Args:
        ffmpeg_path: FFmpeg 可执行文件路径
        input_path: 输入视频路径
        output_path: 输出 GIF 路径
        fps: 输出帧率（默认 10）
        width: 输出宽度，高度按比例缩放（默认 800，-1 使用原宽）
        start_time: 开始裁剪时间（秒），None 时不裁剪
        duration: 持续时长（秒），None 时不裁剪
        loop: 循环次数，0 为无限循环（默认 0）
        use_palette: 是否使用调色板优化（默认 True，质量更好但稍慢）

    Returns:
        FFmpeg 命令行参数列表
    """
    cmd = [ffmpeg_path]

    # 时间裁剪
    if start_time is not None:
        cmd.extend(["-ss", str(start_time)])
    if duration is not None:
        cmd.extend(["-t", str(duration)])

    cmd.extend(["-i", input_path])

    # 构建 filter 链
    scale_filter = f"scale={width}:-1:flags=lanczos"

    if use_palette:
        # 调色板模式：生成高质量 GIF
        vf = f"fps={fps},{scale_filter},split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
    else:
        vf = f"fps={fps},{scale_filter}"

    cmd.extend(["-vf", vf])
    cmd.extend(["-loop", str(loop)])
    cmd.append("-y")  # 覆盖输出文件
    cmd.append(output_path)

    return cmd


def _get_video_duration(video_path: str) -> Optional[float]:
    """使用 ffprobe 获取视频时长（秒）。

    Args:
        video_path: 视频文件路径

    Returns:
        视频时长（秒），获取失败时返回 None
    """
    try:
        ffprobe_path = get_ffprobe_path()
        result = subprocess.run(
            [ffprobe_path, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=30, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0:
            return float(result.stdout.strip())
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 公开方法
# ---------------------------------------------------------------------------

def run(
    video_path: str,
    fps: int = 10,
    width: int = 800,
    start_time: Optional[Union[int, float]] = None,
    duration: Optional[Union[int, float]] = None,
    loop: int = 0,
    use_palette: bool = True,
    output_path: Optional[str] = None,
) -> Dict:
    """执行视频转 GIF。

    Args:
        video_path: 视频文件路径
        fps: 输出 GIF 帧率（默认 10）
        width: 输出宽度，高度按比例缩放（默认 800，-1 使用原宽）
        start_time: 开始裁剪时间（秒），None 时不裁剪
        duration: 持续时长（秒），None 时不裁剪
        loop: 循环次数，0 为无限循环（默认 0）
        use_palette: 是否使用调色板优化（默认 True）
        output_path: 输出文件路径（可选，默认自动生成）

    Returns:
        dict: {"success": bool, "output_path": str, "message": str}
    """
    resolved_output = ""

    try:
        # ---- 1. 校验源文件存在 ----
        validate_file_exists(video_path)

        # ---- 2. 校验源格式 ----
        source_format = get_file_format(video_path)
        supported = {"mp4", "mov", "mkv", "flv", "avi", "webm", "mts", "m2ts"}
        if source_format not in supported:
            return {
                "success": False,
                "output_path": "",
                "message": f"不支持的视频格式：.{source_format}，支持：{', '.join(sorted(supported))}",
            }

        # ---- 3. 检测视频时长，给出建议 ----
        video_duration = _get_video_duration(video_path)
        if video_duration is not None:
            if duration is not None:
                effective_duration = duration
            elif start_time is not None:
                effective_duration = video_duration - start_time
            else:
                effective_duration = video_duration

            if effective_duration > GIF_WARN_MAX:
                logger.warning(
                    f"视频时长 {video_duration:.0f} 秒（{video_duration/60:.0f} 分）"
                    f"，转 GIF 后文件会非常大且处理缓慢，"
                    f"强烈建议使用 --start-time / --duration 截取 10~30 秒片段"
                )
            elif effective_duration > GIF_RECOMMENDED_MAX and duration is None:
                logger.info(
                    f"视频时长 {video_duration:.0f} 秒，未指定截取时长（--duration），"
                    f"建议使用 --start-time / --duration 指定 10~30 秒片段，"
                    f"否则生成的 GIF 文件可能过大"
                )

        # ---- 4. 确定输出路径 ----
        if output_path is None:
            resolved_output = get_output_path(video_path, "gif")
        else:
            resolved_output = os.path.abspath(output_path)
            out_dir = os.path.dirname(resolved_output)
            ensure_output_dir(video_path, out_dir)

        # ---- 4. 获取 FFmpeg 并构建命令 ----
        ffmpeg_path = get_ffmpeg_path()
        cmd = _build_ffmpeg_args(
            ffmpeg_path=ffmpeg_path,
            input_path=os.path.abspath(video_path),
            output_path=resolved_output,
            fps=fps,
            width=width,
            start_time=start_time,
            duration=duration,
            loop=loop,
            use_palette=use_palette,
        )

        logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

        # ---- 5. 执行转换 ----
        logger.info(f"开始转换 GIF：{video_path}")
        logger.debug(
            f"GIF 参数：fps={fps}, width={width}, "
            f"start_time={start_time}, duration={duration}, "
            f"loop={loop}, use_palette={use_palette}"
        )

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
                "message": f"视频转 GIF 失败：{error_detail}",
            }
            logger.warning(result["message"])
            return result

        output_size = os.path.getsize(resolved_output)
        size_mb = output_size / (1024 * 1024)
        result = {
            "success": True,
            "output_path": resolved_output,
            "message": f"GIF 转换成功：{os.path.basename(resolved_output)}（{size_mb:.1f} MB）",
        }
        logger.info(result["message"])
        return result

    except FileNotFoundError:
        return {
            "success": False,
            "output_path": "",
            "message": f"文件不存在：{video_path}",
        }
    except FFmpegError as e:
        return {
            "success": False,
            "output_path": "",
            "message": str(e),
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "output_path": resolved_output,
            "message": "视频转 GIF 超时（超过 1 小时）",
        }
    except Exception as e:
        return {
            "success": False,
            "output_path": resolved_output,
            "message": f"视频转 GIF 出现异常：{str(e)}",
        }


def run_batch(file_list: List[str], **kwargs) -> List[Dict]:
    """批量执行视频转 GIF。

    对 file_list 中的每个视频文件依次调用 :func:`run`。
    除 ``file_list`` 外的所有参数通过 ``**kwargs`` 透传（如 fps、width 等）。

    Args:
        file_list: 视频文件路径列表
        **kwargs: 传递给 :func:`run` 的额外参数

    Returns:
        每个文件转换结果的字典列表，顺序与输入一致
    """
    results: List[Dict] = []
    for video_path in file_list:
        result = run(video_path, **kwargs)
        results.append(result)
    return results
