"""音视频合成模块。

支持将音频合成到底版视频中、替换视频音轨，以及使用空白画布生成视频。
提供单次合成（run）和批量合成（run_batch）两种调用方式。
"""

import logging
import os
import subprocess
from typing import Any

from src.core.ffmpeg_base import check_nvenc_support, get_ffmpeg_path, FFmpegError
from src.utils.file_helper import validate_file_exists, ensure_output_dir, get_output_path

logger = logging.getLogger(__name__)


def run(
    video_path: str | None = None,
    audio_path: str | None = None,
    offset: float = 0,
    mute_original: bool = False,
    output_format: str = "mp4",
    output_path: str | None = None,
    canvas_size: str = "1920x1080",
    canvas_duration: float | None = None,
) -> dict[str, Any]:
    """执行单次音视频合成。

    支持两种模式：
    - 有底版视频：将音频替换或混合到底版视频中
    - 无底版视频（空白画布）：使用 FFmpeg color filter 生成纯色视频并合成音频

    Args:
        video_path: 底版视频路径（可选，不提供则使用空白画布）
        audio_path: 音频文件路径
        offset: 音轨偏移值（秒，可为负数，默认 0）
        mute_original: 是否静音原视频音轨，默认 False
        output_format: 输出格式，默认 "mp4"
        output_path: 输出路径（可选）
        canvas_size: 空白画布尺寸（仅空白画布模式，默认 "1920x1080"）
        canvas_duration: 空白画布时长（秒，默认取音频时长）

    Returns:
        dict: {"success": True/False, "output_path": "...", "message": "..."}
    """
    try:
        # ============================================================
        # 参数校验
        # ============================================================
        if not audio_path:
            return {"success": False, "output_path": "", "message": "音频文件路径不能为空"}

        validate_file_exists(audio_path)

        has_video = video_path is not None
        if has_video:
            validate_file_exists(video_path)

        # ============================================================
        # 确定输出路径
        # ============================================================
        if output_path:
            final_output = output_path
        elif has_video:
            final_output = get_output_path(video_path, output_format)
        else:
            final_output = get_output_path(audio_path, output_format)

        ensure_output_dir(final_output)

        # ============================================================
        # 获取 FFmpeg 路径并构建命令
        # ============================================================
        logger.info(f"开始音视频合成：音频={audio_path}，视频={video_path or '空白画布'}")
        logger.debug(f"合成参数：offset={offset}, mute_original={mute_original}, format={output_format}")
        ffmpeg_path = get_ffmpeg_path()

        if has_video:
            cmd = _build_video_merge_cmd(
                ffmpeg_path, video_path, audio_path, offset,
                mute_original, final_output,
            )
        else:
            cmd = _build_blank_canvas_cmd(
                ffmpeg_path, audio_path, offset,
                canvas_size, canvas_duration, final_output,
            )

        logger.debug(f"FFmpeg 命令：{' '.join(cmd)}")

        # ============================================================
        # 执行 FFmpeg 命令
        # ============================================================
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip() or f"FFmpeg 返回非零退出码：{result.returncode}"
            res = {
                "success": False,
                "output_path": final_output,
                "message": f"音视频合成失败：{error_msg}",
            }
            logger.warning(res["message"])
            return res

        res = {
            "success": True,
            "output_path": final_output,
            "message": "音视频合成成功",
        }
        logger.info(res["message"])
        return res

    except FileNotFoundError as e:
        return {"success": False, "output_path": "", "message": str(e)}
    except FFmpegError as e:
        return {"success": False, "output_path": "", "message": str(e)}
    except Exception as e:
        return {
            "success": False,
            "output_path": "",
            "message": f"音视频合成异常：{e}",
        }


def _build_video_merge_cmd(
    ffmpeg_path: str,
    video_path: str,
    audio_path: str,
    offset: float,
    mute_original: bool,
    output_path: str,
) -> list[str]:
    """构建有底版视频的 FFmpeg 合成命令。

    支持音轨替换（mute_original=True）和音轨混合（mute_original=False）两种模式。
    音轨偏移通过 -itsoffset 实现。
    """
    cmd = [ffmpeg_path, "-i", video_path]

    if offset != 0:
        cmd.extend(["-itsoffset", str(offset)])
    cmd.extend(["-i", audio_path])

    if mute_original:
        # 音轨替换：丢弃原视频音频流，仅使用新音频
        cmd.extend([
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
        ])
    else:
        # 音轨混合：原视频音频与输入音频混合
        cmd.extend([
            "-c:v", "copy",
            "-c:a", "aac",
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2",
            "-map", "0:v:0",
            "-shortest",
        ])

    cmd.extend(["-y", output_path])
    return cmd


def _build_blank_canvas_cmd(
    ffmpeg_path: str,
    audio_path: str,
    offset: float,
    canvas_size: str,
    canvas_duration: float | None,
    output_path: str,
) -> list[str]:
    """构建空白画布模式的 FFmpeg 合成命令。

    使用 color 源滤镜生成纯色视频，通过 -shortest 自动适配音频时长。
    """
    color_spec = f"color=c=black:s={canvas_size}:r=30"
    if canvas_duration is not None:
        color_spec += f":d={canvas_duration}"

    cmd = [ffmpeg_path, "-f", "lavfi", "-i", color_spec]

    if offset != 0:
        cmd.extend(["-itsoffset", str(offset)])
    cmd.extend(["-i", audio_path])

    cmd.extend([
        "-c:v", "h264_nvenc" if check_nvenc_support() else "libx264",
        "-c:a", "aac",
        "-shortest",
        "-y", output_path,
    ])
    return cmd


def run_batch(file_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """批量执行音视频合成。

    file_list 中的每个字典应包含 run() 方法的参数，用于灵活支持多种批量场景：
    - 视频列表 + 单个音频：每条记录包含 video_path，共用同一 audio_path
    - 一对一配对：每条记录分别指定 video_path 和 audio_path

    Args:
        file_list: 参数列表，每个元素为 run() 的参数 dict

    Returns:
        list[dict]: 每个合成任务的结果字典列表
    """
    results: list[dict[str, Any]] = []
    for params in file_list:
        result = run(**params)
        results.append(result)
    return results
