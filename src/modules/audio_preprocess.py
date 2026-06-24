"""音频预处理模块。

提供音频/视频文件的预处理功能，包括声道转换、重采样、降噪、音量标准化和静音分割。
预处理管线按以下顺序执行：
  加载 → 单声道 + 重采样(16kHz) → (降噪) → (音量标准化) → (静音分割) → 导出 WAV
"""

import logging
import os
import subprocess

logger = logging.getLogger(__name__)

from pydub import AudioSegment
from pydub.silence import split_on_silence

from src.core.ffmpeg_base import get_ffmpeg_path, FFmpegError
from src.utils.file_helper import validate_file_exists, ensure_output_dir


def preprocess_audio(
    input_path: str,
    output_path: str | None = None,
    denoise: bool = False,
    highpass: int = 200,
    lowpass: int = 3000,
    normalize: bool = False,
    split_silence: bool = False,
) -> str:
    """对音频/视频文件进行预处理，输出 16kHz 单声道 WAV 文件。

    预处理管线按以下顺序执行：
      1. 加载音频/视频文件（pydub.AudioSegment.from_file）
      2. 声道转换（单声道）+ 重采样（16kHz）
      3. [可选] 降噪（FFmpeg highpass + lowpass 滤波）
      4. [可选] 音量标准化（FFmpeg loudnorm）
      5. [可选] 静音分割（pydub.split_on_silence，取最长片段）
      6. 导出为 WAV 文件

    Args:
        input_path: 输入音频/视频文件路径
        output_path: 输出 WAV 文件路径（可选）。不指定时自动在源文件同级 output/ 目录生成
        denoise: 是否启用降噪（highpass + lowpass 滤波），默认 False
        highpass: 高通滤波器频率（Hz），默认 200。仅在 denoise=True 时有效
        lowpass: 低通滤波器频率（Hz），默认 3000。仅在 denoise=True 时有效
        normalize: 是否启用音量标准化（loudnorm），默认 False
        split_silence: 是否启用静音分割（取最长片段），默认 False

    Returns:
        预处理后的 WAV 文件绝对路径

    Raises:
        FileNotFoundError: 输入文件不存在时抛出
        ValueError: 输入文件格式不支持或参数无效时抛出
        RuntimeError: FFmpeg 处理失败或 pydub 处理失败时抛出
    """
    logger.info(f"开始预处理音频：{input_path}")
    logger.debug(f"预处理参数：denoise={denoise}, normalize={normalize}, split_silence={split_silence}")

    # ================================================================
    # 1. 输入校验
    # ================================================================
    validate_file_exists(input_path)

    if highpass <= 0 or lowpass <= 0:
        raise ValueError("高通和低通滤波器频率必须大于 0")
    if highpass >= lowpass:
        raise ValueError(
            f"高通频率（{highpass}Hz）必须小于低通频率（{lowpass}Hz）"
        )

    supported_exts = {
        ".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a",
        ".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm",
    }
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in supported_exts:
        supported_list = ", ".join(sorted(supported_exts))
        raise ValueError(
            f"不支持的文件格式：{ext}，当前仅支持以下格式：{supported_list}"
        )

    # ================================================================
    # 2. 准备输出路径
    # ================================================================
    if output_path is None:
        out_dir = ensure_output_dir(input_path)
        basename = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(out_dir, f"{basename}_preprocessed.wav")
    else:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

    # ================================================================
    # 3. 加载音频/视频文件
    # ================================================================
    logger.debug("正在加载音频文件...")
    try:
        audio = AudioSegment.from_file(input_path)
    except Exception as e:
        raise RuntimeError(f"加载音频文件失败：{input_path}，错误：{e}")

    # ================================================================
    # 4. 单声道 + 重采样 16kHz
    # ================================================================
    logger.debug("转换声道为单声道并重采样至 16kHz")
    audio = audio.set_channels(1).set_frame_rate(16000)

    # ================================================================
    # 5. [可选] 降噪 - highpass + lowpass 滤波
    # ================================================================
    if denoise:
        logger.debug(f"应用降噪：highpass={highpass}Hz, lowpass={lowpass}Hz")
        audio = _apply_ffmpeg_filter(
            audio, out_dir, output_path,
            "降噪",
            f"highpass=f={highpass},lowpass=f={lowpass}",
        )

    # ================================================================
    # 6. [可选] 音量标准化 - loudnorm
    # ================================================================
    if normalize:
        logger.debug("应用音量标准化（loudnorm）")
        audio = _apply_ffmpeg_filter(
            audio, out_dir, output_path,
            "音量标准化",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        )

    # ================================================================
    # 7. [可选] 静音分割 - 取最长片段
    # ================================================================
    if split_silence:
        logger.debug("执行静音分割")
        try:
            segments = split_on_silence(
                audio,
                silence_thresh=-40,
                keep_silence=500,
                min_silence_len=500,
            )
            if not segments:
                raise RuntimeError("静音分割后未得到任何音频片段")
            # 取最长片段
            audio = max(segments, key=lambda seg: len(seg))
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"静音分割失败：{e}")

    # ================================================================
    # 8. 导出 WAV
    # ================================================================
    logger.debug("导出 WAV 文件...")
    try:
        audio.export(output_path, format="wav")
    except Exception as e:
        raise RuntimeError(f"导出 WAV 文件失败：{e}")

    logger.info(f"预处理完成：{output_path}")
    return os.path.abspath(output_path)


def _apply_ffmpeg_filter(
    audio: AudioSegment,
    temp_dir: str,
    output_name: str,
    step_name: str,
    filter_str: str,
) -> AudioSegment:
    """通过 FFmpeg 子进程对音频应用滤镜处理。

    将 pydub AudioSegment 先导出为临时 WAV 文件，调用 FFmpeg 应用滤镜，
    再将处理结果加载回 AudioSegment。

    Args:
        audio: 待处理的 AudioSegment 对象
        temp_dir: 临时文件存放目录
        output_name: 输出文件名（用于生成唯一临时文件名）
        step_name: 处理步骤名称（用于异常提示）
        filter_str: FFmpeg 滤镜参数字符串（-af 参数值）

    Returns:
        处理后的 AudioSegment 对象

    Raises:
        RuntimeError: FFmpeg 执行失败或超时时抛出
    """
    basename = os.path.basename(output_name)
    temp_input = os.path.join(temp_dir, f"__temp_{step_name}_input_{basename}")
    temp_output = os.path.join(temp_dir, f"__temp_{step_name}_output_{basename}")

    logger.debug(f"{step_name}：滤镜参数 -af {filter_str}")

    try:
        # 导出当前音频到临时文件
        audio.export(temp_input, format="wav")

        ffmpeg_path = get_ffmpeg_path()
        cmd = [
            ffmpeg_path,
            "-i", temp_input,
            "-af", filter_str,
            "-y", temp_output,
        ]
        subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3600,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        # 加载处理后的音频
        return AudioSegment.from_file(temp_output, format="wav")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{step_name}处理失败：{e.stderr.strip()}")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{step_name}处理超时")
    except FFmpegError as e:
        raise RuntimeError(f"{step_name}处理失败：{e}")
    except Exception as e:
        raise RuntimeError(f"{step_name}处理失败：{e}")
    finally:
        # 清理临时文件
        for f in [temp_input, temp_output]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
