"""MediaFlow 命令行入口。

使用 typer 框架提供统一的命令行接口，集成所有功能模块：
- subtitle: 视频添加字幕
- clip: 视频截取
- extract: 音频提取
- video-convert: 视频格式转换
- to-gif: 视频转 GIF
- video-merge: 视频合并
- audio-convert: 音频格式转换
- merge: 音视频合成
- lyric: 音频歌词嵌入
- asr: 语音识别（必剪/剪映/Whisper）
- auto-subtitle: 一键视频自动加字幕
- webui: 启动 Gradio 图形界面
"""

import logging
import os
from typing import List, Optional

import typer

from src.utils.file_helper import get_files_by_glob
from src.utils.logger import setup_logging

# ============================================================
# 日志配置
# ============================================================

logger = logging.getLogger("mediaflow")

# setup_logging 已从 src.utils.logger 导入


# ============================================================
# 全局进度提示
# ============================================================

def _print_progress(current: int, total: int, filepath: str) -> None:
    """打印简单进度提示。

    Args:
        current: 当前处理序号（从 1 开始）
        total: 文件总数
        filepath: 当前处理的文件路径
    """
    basename = os.path.basename(filepath)
    print(f"[{current}/{total}] 正在处理：{basename}")


def _print_result(result: dict) -> None:
    """打印单个任务的处理结果。

    Args:
        result: 任务结果字典
    """
    if result.get("success"):
        print(f"  ✓ {result.get('message', '处理成功')}")
    else:
        print(f"  ✗ {result.get('message', '处理失败')}")


def _resolve_files(input_path: str) -> List[str]:
    """解析输入路径，支持 glob 通配符批量匹配。

    如果路径包含 glob 通配符（*?[]），则展开匹配；
    否则作为单个文件处理。

    Args:
        input_path: 输入文件路径或 glob 模式

    Returns:
        文件路径列表

    Raises:
        typer.Exit: 未匹配到任何文件时退出
    """
    if any(c in input_path for c in ("*", "?", "[", "]")):
        try:
            files = get_files_by_glob(input_path)
        except FileNotFoundError as e:
            typer.echo(f"错误：{e}", err=True)
            raise typer.Exit(code=1)
        if not files:
            typer.echo(f"错误：未找到匹配的文件：{input_path}", err=True)
            raise typer.Exit(code=1)
        return files
    else:
        if not os.path.exists(input_path):
            typer.echo(f"错误：文件不存在：{input_path}", err=True)
            raise typer.Exit(code=1)
        return [input_path]


# ============================================================
# Typer App
# ============================================================

app = typer.Typer(
    name="mediaflow",
    help="流媒工坊 - 视频/音频处理工具箱",
)


# ============================================================
# 1. subtitle - 视频添加字幕
# ============================================================

@app.command(help="给视频添加字幕，支持硬字幕（嵌入画面）和软字幕（独立轨道）")
def subtitle(
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    subtitle_path: str = typer.Argument(..., help="字幕文件路径，支持 SRT/ASS/LRC 格式"),
    mode: str = typer.Option("hard", "--mode", help="字幕模式：hard（硬字幕CPU，嵌入画面）/ hard-cuda（硬字幕GPU加速）/ soft（软字幕，独立轨道）"),
    font_name: str = typer.Option("Microsoft YaHei", "--font-name", help="字体名称，默认微软雅黑"),
    font_size: int = typer.Option(60, "--font-size", help="字号，范围 1-200"),
    font_color: str = typer.Option("white", "--font-color", help="字体颜色，支持颜色名称（white/red/blue 等）或十六进制 #RRGGBB"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    nvenc_preset: str = typer.Option("p4", "--nvenc-preset", help="NVENC 编码预设 p1~p7（仅 hard-cuda 模式，p1最快p7质量最好）"),
    wrap_style: int = typer.Option(0, "--wrap-style", help="字幕自动折行模式：0=智能折行，1=仅 \\N 换行，2=不折行，3=同0但折行宽度更大"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """给视频添加字幕。"""
    setup_logging(verbose)
    from src.modules.subtitle import SubtitleAdder

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            adder = SubtitleAdder(
                video_path=video_path,
                subtitle_path=subtitle_path,
                mode=mode,
                font_name=font_name,
                font_size=font_size,
                font_color=font_color,
                output_path=output,
                nvenc_preset=nvenc_preset,
                wrap_style=wrap_style,
            )
            result = adder.run()
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 2. clip - 视频截取
# ============================================================

@app.command(help="截取视频片段，支持无损剪辑和精确剪辑两种模式")
def clip(
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    start: str = typer.Option(..., "--start", "-s", help="开始时间，支持格式：秒数（12.5）或 HH:MM:SS.mmm（00:01:30.000）"),
    end: str = typer.Option(..., "--end", "-e", help="结束时间，支持格式：秒数（12.5）或 HH:MM:SS.mmm（00:02:30.000）"),
    lossless: bool = typer.Option(True, "--lossless/--no-lossless", help="是否使用无损剪辑模式（流复制，速度快不损失画质）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """截取视频片段。"""
    setup_logging(verbose)
    from src.modules.clip import run as clip_run

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            result = clip_run(
                video_path=video_path,
                start_time=start,
                end_time=end,
                lossless=lossless,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 3. extract - 音频提取
# ============================================================

@app.command(help="从视频文件中提取音频轨道")
def extract(
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    format: str = typer.Option("mp3", "--format", "-f", help="目标音频格式：mp3/wav/flac/aac"),
    bitrate: Optional[str] = typer.Option(None, "--bitrate", "-b", help="音频比特率（可选），如 192k、320k，仅对 MP3/AAC 格式生效"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径或目录，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """从视频文件中提取音频轨道。"""
    setup_logging(verbose)
    from src.modules.extract_audio import run as extract_run

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            result = extract_run(
                video_path=video_path,
                audio_format=format,
                bitrate=bitrate,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 4. video-convert - 视频格式转换
# ============================================================

@app.command(help="视频格式转换，支持预设模板和自定义参数")
def video_convert(
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    target_format: str = typer.Option("mp4", "--target-format", "-t", help="目标视频格式：mp4/mov/mkv/flv/avi/webm"),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="预设模板：short_video（竖屏短视频）/hd（高清）/economy（省流量）"),
    resolution: Optional[str] = typer.Option(None, "--resolution", "-r", help="自定义分辨率，如 1920x1080（优先级高于预设）"),
    frame_rate: Optional[int] = typer.Option(None, "--frame-rate", help="自定义帧率，如 30（优先级高于预设）"),
    bitrate: Optional[str] = typer.Option(None, "--bitrate", "-b", help="自定义视频码率，如 2M（优先级高于预设）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """视频格式转换。"""
    setup_logging(verbose)
    from src.modules.video_convert import run as vc_run

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            result = vc_run(
                video_path=video_path,
                target_format=target_format,
                preset=preset,
                resolution=resolution,
                frame_rate=frame_rate,
                bitrate=bitrate,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "format": target_format, "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 5. to-gif - 视频转 GIF
# ============================================================

@app.command(help="将视频转换为 GIF 动图，支持自定义帧率、分辨率、时间裁剪")
def to_gif(
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    fps: int = typer.Option(10, "--fps", "-f", help="输出 GIF 帧率，默认 10"),
    width: int = typer.Option(800, "--width", "-w", help="输出宽度，高度按比例缩放，-1 使用原宽"),
    start_time: Optional[float] = typer.Option(None, "--start-time", "-ss", help="开始裁剪时间（秒），不指定则从开头"),
    duration: Optional[float] = typer.Option(None, "--duration", "-t", help="持续时长（秒），不指定则到视频结束（建议 10~30 秒，过长会导致 GIF 文件巨大）"),
    loop: int = typer.Option(0, "--loop", "-l", help="循环次数，0 为无限循环"),
    no_palette: bool = typer.Option(False, "--no-palette", help="关闭调色板优化（生成速度更快但质量较低）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """视频转 GIF。"""
    setup_logging(verbose)
    from src.modules.video_to_gif import run as gif_run

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            result = gif_run(
                video_path=video_path,
                fps=fps,
                width=width,
                start_time=start_time,
                duration=duration,
                loop=loop,
                use_palette=not no_palette,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 6. video-merge - 视频合并
# ============================================================

@app.command(help="将多个视频文件合并为一个，支持无损合并和重新编码两种模式")
def video_merge(
    videos: List[str] = typer.Argument(..., help="至少两个视频文件路径，用空格分隔"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    codec: Optional[str] = typer.Option(None, "--codec", "-c", help="视频编码器（可选），如 libx264/h264_nvenc，仅在重新编码时生效"),
    speed: str = typer.Option("fast", "--speed", help="重新编码速度：fast(默认,优先NVENC加速)/balanced/best"),
    no_lossless: bool = typer.Option(False, "--no-lossless", help="禁用无损合并模式，强制重新编码"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """将多个视频文件合并为一个。"""
    setup_logging(verbose)
    from src.modules.video_merge import run as merge_run

    if len(videos) < 2:
        typer.echo("错误：至少需要提供 2 个视频文件", err=True)
        raise typer.Exit(code=1)

    logger.info(f"开始合并 {len(videos)} 个视频文件")

    try:
        result = merge_run(
            file_list=videos,
            output_path=output,
            codec=codec,
            lossless=not no_lossless,
            speed=speed,
        )
    except Exception as e:
        result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

    _print_result(result)
    if not result.get("success"):
        raise typer.Exit(code=1)


# ============================================================
# 6. audio-convert - 音频格式转换
# ============================================================

@app.command(help="音频格式转换，支持 MP3/WAV/FLAC/M4A/OGG/AAC 六种格式互转")
def audio_convert(
    audio: str = typer.Argument(..., help="音频文件路径，支持 glob 通配符批量匹配"),
    target_format: str = typer.Option("mp3", "--target-format", "-t", help="目标音频格式：mp3/wav/flac/m4a/ogg/aac"),
    lossless: bool = typer.Option(False, "--lossless/--no-lossless", help="是否使用无损模式（对有损格式使用最高质量编码）"),
    sample_rate: Optional[int] = typer.Option(None, "--sample-rate", help="采样率（可选），如 44100、48000"),
    bitrate: Optional[str] = typer.Option(None, "--bitrate", "-b", help="音频比特率（可选），如 320k、256k"),
    channels: Optional[int] = typer.Option(None, "--channels", help="声道数（可选），1=单声道，2=立体声"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """音频格式转换。"""
    setup_logging(verbose)
    from src.modules.audio_convert import AudioConverter

    files = _resolve_files(audio)
    total = len(files)
    logger.info(f"找到 {total} 个音频文件")

    converter = AudioConverter()
    all_success = True
    for i, audio_path in enumerate(files, 1):
        _print_progress(i, total, audio_path)
        try:
            result = converter.run(
                audio_path=audio_path,
                target_format=target_format,
                lossless=lossless,
                sample_rate=sample_rate,
                bitrate=bitrate,
                channels=channels,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "format": target_format, "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 7. merge - 音视频合成
# ============================================================

@app.command(help="音视频合成，支持替换/混合视频音轨，也可用空白画布生成视频")
def merge(
    audio: str = typer.Argument(..., help="音频文件路径，支持 glob 通配符批量匹配"),
    video: Optional[str] = typer.Option(None, "--video", help="底版视频路径（可选），不指定则使用空白画布生成视频"),
    offset: float = typer.Option(0.0, "--offset", help="音轨偏移秒数（可为负数，默认 0）"),
    mute_original: bool = typer.Option(False, "--mute-original/--no-mute-original", help="是否静音原视频音轨（仅在有底版视频时生效）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """音视频合成。"""
    setup_logging(verbose)
    from src.modules.audio_merge import run as merge_run

    files = _resolve_files(audio)
    total = len(files)
    logger.info(f"找到 {total} 个音频文件")

    all_success = True
    for i, audio_path in enumerate(files, 1):
        _print_progress(i, total, audio_path)
        try:
            result = merge_run(
                video_path=video,
                audio_path=audio_path,
                offset=offset,
                mute_original=mute_original,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 8. lyric - 音频歌词嵌入
# ============================================================

@app.command(help="将 LRC 歌词嵌入音频文件，支持写入元数据标签或生成歌词封面")
def lyric(
    audio: str = typer.Argument(..., help="音频文件路径，支持 glob 通配符批量匹配"),
    lrc: str = typer.Argument(..., help="LRC 歌词文件路径"),
    mode: str = typer.Option("metadata", "--mode", "-m", help="输出模式：metadata（写入歌词元数据标签）或 cover（生成歌词封面图片）"),
    offset: float = typer.Option(0.0, "--offset", help="歌词偏移秒数，范围 ±5 秒，默认 0"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出文件路径，不指定时自动生成"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """音频歌词嵌入。"""
    setup_logging(verbose)
    from src.modules.lyric import run as lyric_run

    files = _resolve_files(audio)
    total = len(files)
    logger.info(f"找到 {total} 个音频文件")

    all_success = True
    for i, audio_path in enumerate(files, 1):
        _print_progress(i, total, audio_path)
        try:
            result = lyric_run(
                audio_path=audio_path,
                lrc_path=lrc,
                mode=mode,
                offset=offset,
                output_path=output,
            )
        except Exception as e:
            result = {"success": False, "output_path": "", "message": f"处理异常：{e}"}

        _print_result(result)
        if not result.get("success"):
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 9. asr - 语音识别
# ============================================================

@app.command(help="语音识别，从音频生成字幕，支持必剪/剪映/Whisper-CPP/Whisper-Python 四种识别引擎")
def asr(
    audio: str = typer.Argument(..., help="音频文件路径，支持 glob 通配符批量匹配"),
    backend: str = typer.Option("bcut", "--backend", "-b", help="识别引擎：bcut（必剪，默认免费）/ jianying（剪映）/ whisper-cpp（本地Whisper-CPP）/ whisper-python（Whisper Python包）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出字幕文件路径（.srt/.txt/.json/.ass），不指定时自动生成"),
    language: Optional[str] = typer.Option(None, "--language", "-l", help="语言代码，如 zh/en/ja（whisper 后端自动检测）"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="模型名称或路径：whisper-cpp 后端为 ggml 模型路径；whisper-python 后端为 tiny/base/small/medium/large（默认 base）"),
    whisper_path: Optional[str] = typer.Option(None, "--whisper-path", help="whisper-cpp 可执行文件路径（仅 whisper-cpp 后端需要）"),
    device: str = typer.Option("auto", "--device", "-d", help="运行设备：auto/cpu/cuda/mps（仅 whisper-python 后端生效）"),
    word_timestamp: bool = typer.Option(False, "--word-timestamp", "-w", help="启用词级时间戳（仅 bcut/jianying 后端支持）"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """语音识别，将音频转为字幕。"""
    setup_logging(verbose)
    from src.modules.asr import ASRManager

    files = _resolve_files(audio)
    total = len(files)
    logger.info(f"找到 {total} 个音频文件")

    # 构建后端参数
    kwargs = {}
    if backend == "whisper-cpp":
        if language:
            kwargs["language"] = language
        if model:
            kwargs["whisper_model"] = model
        if whisper_path:
            kwargs["whisper_cpp_path"] = whisper_path
    elif backend == "whisper-python":
        if model:
            kwargs["model_name"] = model
        if language:
            kwargs["language"] = language
        kwargs["device"] = device
    elif backend in ("bcut", "jianying"):
        kwargs["need_word_time_stamp"] = word_timestamp

    all_success = True
    for i, audio_path in enumerate(files, 1):
        _print_progress(i, total, audio_path)
        try:
            manager = ASRManager(audio_path, backend=backend, **kwargs)
            result = manager.run()
            output_path = output or os.path.join(
                os.path.dirname(audio_path), "output",
                f"{os.path.splitext(os.path.basename(audio_path))[0]}.srt"
            )
            result.save(output_path)
            logger.info(f"识别完成，共 {len(result)} 条字幕 -> {output_path}")
        except Exception as e:
            logger.error(f"处理失败：{e}")
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 10. translate - 字幕翻译
# ============================================================

@app.command(help="翻译 SRT 字幕文件，默认生成双语字幕（原文+译文），可通过 --mono 关闭双语，无需 API 密钥")
def translate(
    subtitle: str = typer.Argument(..., help="SRT 字幕文件路径，支持 glob 通配符批量匹配"),
    target: str = typer.Option("简体中文", "--target", "-t", help="目标语言，如：英语/日语/韩语/简体中文/繁体中文"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出目录，不指定时在原文件旁生成"),
    mono: bool = typer.Option(False, "--mono", help="关闭双语字幕，仅输出译文（默认生成双语）"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """翻译 SRT 字幕文件，默认生成双语字幕。"""
    setup_logging(verbose)
    from src.modules.translator import BingTranslator, TargetLanguage, contains_chinese, convert_srt_to_simplified

    lang = TargetLanguage.from_label(target)
    if lang is None:
        supported = ", ".join(TargetLanguage.labels())
        logger.error(f"不支持的目标语言：{target}，可选：{supported}")
        raise typer.Exit(code=1)

    files = _resolve_files(subtitle)
    total = len(files)
    logger.info(f"找到 {total} 个字幕文件")

    all_success = True
    for i, srt_path in enumerate(files, 1):
        _print_progress(i, total, srt_path)
        try:
            # 简体中文：根据源内容决定处理方式
            if target == "简体中文":
                # 读取部分内容检测源语言是否为中文
                with open(srt_path, "r", encoding="utf-8") as f:
                    sample = f.read(2000)
                if contains_chinese(sample):
                    # 中文 → 简体中文：繁转简
                    if output:
                        out_dir = os.path.abspath(output)
                        os.makedirs(out_dir, exist_ok=True)
                        out_path = os.path.join(out_dir, os.path.basename(srt_path))
                    else:
                        out_path = srt_path
                    convert_srt_to_simplified(srt_path, out_path)
                    logger.info(f"繁转简完成 -> {out_path}")
                else:
                    # 非中文 → 简体中文：调用翻译 API
                    if output:
                        out_dir = os.path.abspath(output)
                        os.makedirs(out_dir, exist_ok=True)
                        out_path = os.path.join(out_dir, os.path.basename(srt_path))
                    else:
                        stem, ext = os.path.splitext(srt_path)
                        suffix = ".bilingual.srt" if not mono else ".srt"
                        out_path = f"{stem}{suffix}"
                    translator = BingTranslator(target_language=lang)
                    translator.translate_srt(srt_path, out_path, bilingual=not mono)
                    translator.stop()
                    logger.info(f"翻译完成 -> {out_path}")
                continue

            # 翻译
            if output:
                out_dir = os.path.abspath(output)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, os.path.basename(srt_path))
            else:
                stem, ext = os.path.splitext(srt_path)
                suffix = ".bilingual.srt" if not mono else ".srt"
                out_path = f"{stem}{suffix}"

            translator = BingTranslator(target_language=lang)
            translator.translate_srt(srt_path, out_path, bilingual=not mono)
            translator.stop()
            logger.info(f"翻译完成 -> {out_path}")
        except Exception as e:
            logger.error(f"翻译失败：{e}")
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 11. auto-subtitle - 自动字幕流水线
# ============================================================

@app.command(help="一键视频自动加字幕：提取音频 → 语音识别 → 生成 SRT → 硬字幕嵌入")
def auto_subtitle(
    # ── 基础参数 ──
    video: str = typer.Argument(..., help="视频文件路径，支持 glob 通配符批量匹配"),
    backend: str = typer.Option("bcut", "--backend", "-b", help="ASR 识别引擎：bcut（必剪）/ jianying（剪映）/ whisper-cpp / whisper-python"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Whisper 模型名称：tiny/base/small/medium/large 或 ggml 模型路径"),
    language: Optional[str] = typer.Option(None, "--language", "-l", help="ASR 语言代码，如 zh/en/ja（whisper 后端自动检测）"),
    device: str = typer.Option("auto", "--device", "-d", help="运行设备：auto/cpu/cuda/mps（仅 whisper-python 后端）"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="输出目录，不指定时使用视频同级 output/ 目录"),

    # ── 输出控制 ──
    subtitle_mode: str = typer.Option("hard", "--subtitle-mode", "-sm", help="字幕模式：hard（硬字幕CPU）/ hard-cuda（硬字幕GPU加速）/ soft（软字幕独立轨道）"),
    nvenc_preset: str = typer.Option("p4", "--nvenc-preset", help="NVENC 编码预设 p1~p7（仅 hard-cuda 模式，p1最快p7质量最好）"),
    wrap_style: int = typer.Option(0, "--wrap-style", help="字幕自动折行模式：0=智能折行，1=仅 \\N 换行，2=不折行，3=同0但折行宽度更大"),
    font_name: Optional[str] = typer.Option(None, "--font-name", help="字幕字体名称（默认微软雅黑）"),
    font_size: Optional[int] = typer.Option(None, "--font-size", help="字幕字号（默认 60）"),
    font_color: Optional[str] = typer.Option(None, "--font-color", help="字幕颜色（默认 white）"),
    keep_temp: bool = typer.Option(False, "--keep-temp", help="保留中间临时音频文件"),

    # ── 翻译 ──
    target_lang: Optional[str] = typer.Option(None, "--target-lang", "-t", help="翻译目标语言，如：英语/日语/韩语（不指定则不翻译）"),
    mono: bool = typer.Option(False, "--mono", help="关闭双语字幕，仅输出译文（默认生成双语）"),

    # ── 音频预处理 ──
    denoise: bool = typer.Option(False, "--denoise/--no-denoise", help="启用降噪滤镜（highpass+lowpass 过滤背景噪音）"),
    highpass: float = typer.Option(200, help="高通滤波器频率 (Hz)，仅 --denoise 时生效"),
    lowpass: float = typer.Option(3000, help="低通滤波器频率 (Hz)，仅 --denoise 时生效"),
    normalize: bool = typer.Option(False, "--normalize/--no-normalize", help="启用音量标准化（loudnorm 统一响度）"),
    split_silence: bool = typer.Option(False, "--split-silence/--no-split-silence", help="启用静音分割（取最长人声片段）"),

    # ── Whisper 高级参数 ──
    beam_size: int = typer.Option(5, help="Whisper 束搜索宽度（1-10，越大越准但越慢）"),
    temperature: float = typer.Option(0.0, help="Whisper 解码温度（0=最确定稳定）"),
    vad_filter: bool = typer.Option(False, "--vad-filter/--no-vad-filter", help="启用 VAD 过滤（自动跳过静音段落，需 faster-whisper 后端）"),
    compute_type: str = typer.Option("float16", "--compute-type", help="Whisper 模型计算类型：float16（默认，半精度快）/ float32（全精度）/ int8（量化更快，需 faster-whisper）"),
    temp_format: str = typer.Option("mp3", "--temp-format", help="临时音频格式：mp3（默认，省磁盘）/ wav（不压缩更快）"),

    # ── 其他 ──
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """视频自动加字幕：提取音频 → 语音识别 → 生成 SRT 字幕 → 嵌入字幕（支持硬字幕/软字幕）。"""
    setup_logging(verbose)
    from src.modules.auto_subtitle import AutoSubtitlePipeline

    files = _resolve_files(video)
    total = len(files)
    logger.info(f"找到 {total} 个视频文件")

    all_success = True
    for i, video_path in enumerate(files, 1):
        _print_progress(i, total, video_path)
        try:
            # 构建 ASR 参数
            asr_kwargs = {}
            if language:
                asr_kwargs["language"] = language
            if model:
                if backend == "whisper-cpp":
                    asr_kwargs["whisper_model"] = model
                else:
                    asr_kwargs["model_name"] = model
            if device and backend == "whisper-python":
                asr_kwargs["device"] = device

            # 构建字幕样式参数
            style_kwargs = {}
            if font_name:
                style_kwargs["font_name"] = font_name
            if font_size:
                style_kwargs["font_size"] = font_size
            if font_color:
                style_kwargs["font_color"] = font_color
            style_kwargs["nvenc_preset"] = nvenc_preset

            pipeline = AutoSubtitlePipeline(
                video_path=video_path,
                asr_backend=backend,
                asr_kwargs=asr_kwargs,
                subtitle_style=style_kwargs,
                keep_temp=keep_temp,
                output_dir=output,
                target_language=target_lang,
                subtitle_mode=subtitle_mode,
                wrap_style=wrap_style,
                bilingual=not mono,
                # 音频预处理参数
                denoise=denoise,
                highpass=highpass,
                lowpass=lowpass,
                normalize=normalize,
                split_silence=split_silence,
                # Whisper 高级参数
                beam_size=beam_size,
                temperature=temperature,
                vad_filter=vad_filter,
                temp_audio_format=temp_format,
                compute_type=compute_type,
            )
            logger.info(f"自动字幕流水线启动：后端={backend}, 语言={language or '自动'}")
            result = pipeline.run()
            logger.info(f"✅ 处理完成：视频={result['video']}, 字幕={result['srt']}")
        except Exception as e:
            logger.error(f"❌ 处理失败：{e}")
            all_success = False

    if not all_success:
        raise typer.Exit(code=1)


# ============================================================
# 12. webui - 启动 Gradio 图形界面
# ============================================================

@app.command(help="启动 Gradio 图形界面")
def webui(
    port: int = typer.Option(7860, "--port", "-p", help="Web 服务端口号"),
    host: str = typer.Option("127.0.0.1", "--host", "-H", help="绑定地址"),
    share: bool = typer.Option(False, "--share", "-s", help="创建公开共享链接"),
    lang: str = typer.Option("zh", "--lang", help="界面语言：zh/en"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="开启详细日志输出"),
):
    """启动 Gradio Web 图形界面。"""
    setup_logging(verbose)
    try:
        import gradio as gr
    except ImportError:
        logger.error("请先安装 gradio: pip install gradio>=5.0.0")
        raise typer.Exit(code=1)

    from src.webui.app import create_app
    logger.info(f"正在启动 WebUI (http://{host}:{port}), 语言={lang}...")
    app = create_app(lang=lang)
    app.queue(default_concurrency_limit=5).launch(
        server_name=host,
        server_port=port,
        share=share,
    )


# ============================================================
# 入口
# ============================================================

def main():
    """CLI 主入口。"""
    app()


if __name__ == "__main__":
    main()
