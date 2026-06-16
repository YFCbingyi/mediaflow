"""MediaFlow Gradio WebUI 应用。

提供图形化界面，集成所有功能模块。
"""

import os
import queue
import threading
import logging
from datetime import datetime

import gradio as gr

from src.core.ffmpeg_base import get_ffmpeg_path, FFmpegError
from src.modules.auto_subtitle import AutoSubtitlePipeline
from src.modules.asr import ASRManager
from src.modules.subtitle import SubtitleAdder
from src.modules.clip import run as clip_run
from src.modules.extract_audio import run as extract_run
from src.modules.video_convert import run as convert_run
from src.modules.audio_convert import AudioConverter
from src.modules.audio_merge import run as merge_run
from src.modules.lyric import run as lyric_run

logger = logging.getLogger("mediaflow")

# ============================================================
# 自定义 CSS
# ============================================================

CUSTOM_CSS = """
footer {display: none !important}
.gradio-container {max-width: 1400px !important; margin: 0 auto}
h1 {text-align: center; margin-bottom: 0.5rem}
.status-bar {text-align: center; padding: 0.3rem; margin-bottom: 1rem; border-radius: 8px}
"""

# WebUI 输出目录
WEBUI_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "outputs", "webui",
)
os.makedirs(WEBUI_OUTPUT_DIR, exist_ok=True)


# ============================================================
# 辅助函数
# ============================================================

def _get_timestamp() -> str:
    """返回当前时间戳字符串 (HH:MM:SS)。"""
    return datetime.now().strftime("%H:%M:%S")


def _output_path(original_path: str, suffix: str) -> str:
    """在 WebUI 输出目录中生成输出文件路径。"""
    base = os.path.splitext(os.path.basename(original_path))[0]
    ext = os.path.splitext(original_path)[1]
    return os.path.join(WEBUI_OUTPUT_DIR, f"{base}_{suffix}{ext}")


def _output_path_with_ext(original_path: str, suffix: str, ext: str) -> str:
    """在 WebUI 输出目录中生成指定扩展名的输出文件路径。"""
    base = os.path.splitext(os.path.basename(original_path))[0]
    if not ext.startswith("."):
        ext = "." + ext
    return os.path.join(WEBUI_OUTPUT_DIR, f"{base}_{suffix}{ext}")


# ============================================================
# FFmpeg 状态检测
# ============================================================

def _check_ffmpeg() -> str:
    """检测 FFmpeg 是否可用，返回状态栏 HTML。"""
    try:
        get_ffmpeg_path()
        return '<div class="status-bar" style="background: #d4edda; color: #155724">✅ FFmpeg 已就绪</div>'
    except FFmpegError:
        return '<div class="status-bar" style="background: #f8d7da; color: #721c24">❌ FFmpeg 未安装</div>'


# ============================================================
# 后台任务辅助：线程 + 队列，实现实时日志更新
# ============================================================

def _start_task(task_fn) -> tuple:
    """在后台线程运行任务，返回 (queue, thread)。"""
    q = queue.Queue()

    def wrapper():
        try:
            result = task_fn()
            q.put(("__done__", result))
        except Exception as e:
            q.put(("__error__", str(e)))

    t = threading.Thread(target=wrapper, daemon=True)
    t.start()
    return q, t


def _poll_logs(q, t, log_lines, poll_interval=0.3):
    """轮询后台任务队列，生成 (log_text, result_or_None) 对。

    Args:
        q: 任务队列（来自 _start_task）
        t: 后台线程
        log_lines: 日志行列表（会被内部修改）
        poll_interval: 轮询间隔（秒）

    Yields:
        (log_text, result_or_None) 元组
    """
    while t.is_alive():
        try:
            item = q.get(timeout=poll_interval)
            typ, val = item
            if typ == "__done__":
                yield "\n".join(log_lines) + "\n", val
                return
            elif typ == "__error__":
                log_lines.append(f"[{_get_timestamp()}] ❌ 错误：{val}")
                yield "\n".join(log_lines) + "\n", None
                return
        except queue.Empty:
            yield "\n".join(log_lines) + "\n", None

    t.join()
    yield "\n".join(log_lines) + "\n", None


# ============================================================
# 标签页构建函数
# ============================================================

def build_auto_subtitle_tab():
    """自动字幕标签页：上传视频 → 提取音频 → ASR 识别 → 生成 SRT → 嵌入字幕。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label="上传视频文件",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            backend = gr.Dropdown(
                label="识别后端",
                choices=["bcut", "jianying", "whisper-python", "whisper-cpp"],
                value="whisper-python",
            )
            language = gr.Textbox(
                label="语言（可选）",
                placeholder="留空自动检测，如 zh/en/ja",
            )
            model = gr.Dropdown(
                label="模型（whisper 使用）",
                choices=["tiny", "base", "small", "medium", "large"],
                value="medium",
            )
            device = gr.Dropdown(
                label="设备（whisper-python 使用）",
                choices=["auto", "cpu", "cuda"],
                value="auto",
            )
            font_name = gr.Textbox(label="字体", value="Microsoft YaHei")
            font_size = gr.Number(label="字号", value=24, minimum=1, maximum=200)
            font_color = gr.Textbox(label="字体颜色", value="white")
            subtitle_mode = gr.Radio(
                label="字幕模式",
                choices=[("硬字幕（CPU编码）", "hard"),
                         ("硬字幕（GPU加速）", "hard-cuda"),
                         ("软字幕（独立轨道）", "soft")],
                value="hard",
            )
            nvenc_preset = gr.Dropdown(
                label="NVENC 预设（仅 GPU 模式）",
                choices=[("p1（最快）", "p1"), ("p2", "p2"), ("p3", "p3"),
                         ("p4（推荐）", "p4"), ("p5", "p5"), ("p6", "p6"),
                         ("p7（最佳质量）", "p7")],
                value="p4",
                visible=False,
            )
            keep_temp = gr.Checkbox(label="保留临时文件", value=False)

            with gr.Accordion("音频预处理", open=False):
                enable_denoise = gr.Checkbox(label="启用降噪滤镜", value=False)
                highpass_freq = gr.Number(label="高通频率 (Hz)", value=200, minimum=20, maximum=1000)
                lowpass_freq = gr.Number(label="低通频率 (Hz)", value=3000, minimum=500, maximum=8000)
                enable_normalize = gr.Checkbox(label="启用音量标准化 (loudnorm)", value=False)
                enable_split_silence = gr.Checkbox(label="启用静音分割（取最长人声片段）", value=False)

            with gr.Accordion("Whisper 解码参数", open=False):
                beam_size = gr.Slider(label="束搜索宽度", minimum=1, maximum=10, step=1, value=5)
                temperature = gr.Slider(label="解码温度", minimum=0.0, maximum=1.0, step=0.1, value=0.0)
                enable_vad_filter = gr.Checkbox(label="启用 VAD 过滤（减少幻觉）", value=False)
                compute_type = gr.Dropdown(
                    label="计算类型",
                    choices=["float16", "float32", "int8"],
                    value="float16",
                    info="float16（半精度/默认，速度快），int8（量化，需 faster-whisper）",
                )

            with gr.Accordion("翻译设置（可选）", open=False):
                target_lang = gr.Dropdown(
                    label="翻译目标语言",
                    choices=["英语", "日语", "韩语", "法语", "德语", "西班牙语",
                             "俄语", "葡萄牙语", "意大利语", "阿拉伯语",
                             "泰语", "越南语", "印尼语", "繁体中文", "简体中文", "粤语"],
                    value=None,
                    allow_custom_value=True,
                )

            btn = gr.Button("开始自动字幕", variant="primary")

            # 动态显示/隐藏 NVENC 预设
            subtitle_mode.change(
                fn=lambda m: gr.update(visible=(m == "hard-cuda")),
                inputs=subtitle_mode,
                outputs=nvenc_preset,
            )

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            video_output = gr.File(label="下载视频", visible=False)
            srt_output = gr.File(label="下载字幕", visible=False)

    def process(video, backend_val, lang, model_name, dev,
                fname, fsize, fcolor, sub_mode, nv_preset, keep,
                enable_denoise_val, highpass_freq_val, lowpass_freq_val,
                enable_normalize_val, enable_split_silence_val,
                beam_size_val, temperature_val, enable_vad_filter_val, compute_type_val,
                target_lang_val, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if video is None:
            add_log("请上传视频文件！")
            yield "\n".join(log_lines) + "\n", None, None
            return

        try:
            asr_kwargs = {}
            if backend_val == "whisper-python":
                if lang:
                    asr_kwargs["language"] = lang
                if model_name:
                    asr_kwargs["model_name"] = model_name
                asr_kwargs["device"] = dev or "auto"
            elif backend_val == "whisper-cpp":
                if lang:
                    asr_kwargs["language"] = lang
                if model_name:
                    asr_kwargs["whisper_model"] = model_name

            subtitle_style = {
                "font_name": fname,
                "font_size": int(fsize) if fsize else 24,
                "font_color": fcolor,
                "nvenc_preset": nv_preset or "p4",
            }

            add_log("开始自动字幕流水线...")
            progress(0.05, "正在初始化...")
            yield "\n".join(log_lines) + "\n", None, None

            def task():
                def stage_cb(stage, pct, message):
                    add_log(f"[{stage}] {message}（{pct}%）")
                    progress(pct / 100.0, message)

                pipeline = AutoSubtitlePipeline(
                    video_path=video.name,
                    asr_backend=backend_val,
                    asr_kwargs=asr_kwargs,
                    subtitle_style=subtitle_style,
                    keep_temp=keep,
                    output_dir=WEBUI_OUTPUT_DIR,
                    target_language=target_lang_val or None,
                    subtitle_mode=sub_mode,
                    denoise=enable_denoise_val,
                    highpass=int(highpass_freq_val) if highpass_freq_val else 200,
                    lowpass=int(lowpass_freq_val) if lowpass_freq_val else 3000,
                    normalize=enable_normalize_val,
                    split_silence=enable_split_silence_val,
                    beam_size=int(beam_size_val) if beam_size_val else 5,
                    temperature=float(temperature_val) if temperature_val else 0.0,
                    vad_filter=enable_vad_filter_val,
                    compute_type=compute_type_val,
                )
                return pipeline.run(stage_callback=stage_cb)

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None, None

            if result is None:
                return

            add_log("✅ 自动字幕处理完成！")
            progress(1.0, "完成")
            yield "\n".join(log_lines) + "\n", \
                  gr.update(visible=True, value=result["video"]), \
                  gr.update(visible=True, value=result["srt"])

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None, None

    btn.click(
        fn=process,
        inputs=[video_file, backend, language, model, device,
                font_name, font_size, font_color, subtitle_mode, nvenc_preset, keep_temp,
                enable_denoise, highpass_freq, lowpass_freq,
                enable_normalize, enable_split_silence,
                beam_size, temperature, enable_vad_filter, compute_type,
                target_lang],
        outputs=[log, video_output, srt_output],
    )


def build_asr_tab():
    """语音识别标签页：上传音频 → ASR 识别 → 下载字幕文件。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label="上传音频文件",
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            backend = gr.Dropdown(
                label="识别后端",
                choices=["bcut", "jianying", "whisper-python", "whisper-cpp"],
                value="bcut",
            )
            language = gr.Textbox(
                label="语言（可选）",
                placeholder="留空自动检测，如 zh / en",
            )
            model = gr.Textbox(
                label="模型（whisper 使用）",
                placeholder="tiny / base / small / medium / large",
                value="base",
            )
            device = gr.Dropdown(
                label="设备（whisper-python 使用）",
                choices=["auto", "cpu", "cuda"],
                value="auto",
            )
            output_format = gr.Dropdown(
                label="输出格式",
                choices=["srt", "txt", "json"],
                value="srt",
            )
            btn = gr.Button("开始识别", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            subtitle_output = gr.File(label="下载字幕", visible=False)

    def process(audio, backend_val, lang, model_name, dev, out_fmt,
                progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if audio is None:
            add_log("请上传音频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            kwargs = {}
            if backend_val == "whisper-python":
                if lang:
                    kwargs["language"] = lang
                if model_name:
                    kwargs["model_name"] = model_name
                kwargs["device"] = dev or "auto"
            elif backend_val == "whisper-cpp":
                if lang:
                    kwargs["language"] = lang
                if model_name:
                    kwargs["whisper_model"] = model_name

            add_log("开始语音识别...")
            progress(0.1, "正在初始化...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                def asr_callback(pct, message):
                    add_log(f"识别进度：{message}（{pct}%）")
                    progress(pct / 100.0, message)

                manager = ASRManager(audio.name, backend=backend_val, **kwargs)
                return manager.run(callback=asr_callback)

            q, t = _start_task(task)
            for log_text, asr_data in _poll_logs(q, t, log_lines):
                yield log_text, None

            if asr_data is None:
                return

            output_path = _output_path_with_ext(audio.name, "asr", out_fmt or "srt")
            asr_data.save(output_path)

            add_log(f"✅ 识别完成，共 {len(asr_data)} 条结果")
            progress(1.0, "完成")
            yield "\n".join(log_lines) + "\n", \
                  gr.update(visible=True, value=output_path)

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[audio_file, backend, language, model, device, output_format],
        outputs=[log, subtitle_output],
    )


def build_subtitle_tab():
    """视频字幕标签页：上传视频 + 字幕 → 嵌入字幕 → 下载视频。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label="上传视频文件",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            subtitle_file = gr.File(
                label="上传字幕文件",
                file_types=[".srt", ".ass", ".lrc"],
            )
            mode = gr.Radio(
                label="字幕模式",
                choices=[("硬字幕（CPU编码）", "hard"),
                         ("硬字幕（GPU加速）", "hard-cuda"),
                         ("软字幕（独立轨道）", "soft")],
                value="hard",
            )
            font_name = gr.Textbox(label="字体", value="Microsoft YaHei")
            font_size = gr.Number(label="字号", value=24, minimum=1, maximum=200)
            font_color = gr.Textbox(label="字体颜色", value="white")
            btn = gr.Button("开始嵌入", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            video_output = gr.File(label="下载视频", visible=False)

    def process(video, subtitle, mode_val, fname, fsize, fcolor,
                progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if video is None:
            add_log("请上传视频文件！")
            yield "\n".join(log_lines) + "\n", None
            return
        if subtitle is None:
            add_log("请上传字幕文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            output_path = _output_path(video.name, f"subtitled_{mode_val}")
            add_log("开始嵌入字幕...")
            progress(0.1, "正在初始化...")
            yield "\n".join(log_lines) + "\n", None

            adder = SubtitleAdder(
                video_path=video.name,
                subtitle_path=subtitle.name,
                mode=mode_val,
                output_path=output_path,
                font_name=fname,
                font_size=int(fsize) if fsize else 24,
                font_color=fcolor,
            )
            progress(0.5, "正在处理...")
            add_log("正在调用 FFmpeg...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                adder = SubtitleAdder(
                    video_path=video.name,
                    subtitle_path=subtitle.name,
                    mode=mode_val,
                    output_path=output_path,
                    font_name=fname,
                    font_size=int(fsize) if fsize else 24,
                    font_color=fcolor,
                )
                return adder.run()

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[video_file, subtitle_file, mode, font_name, font_size, font_color],
        outputs=[log, video_output],
    )


def build_clip_tab():
    """视频截取标签页：上传视频 → 设置起止时间 → 截取片段。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label="上传视频文件",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            start_time = gr.Number(label="开始时间（秒）", value=0, minimum=0)
            end_time = gr.Number(label="结束时间（秒）", value=10, minimum=0)
            lossless_cut = gr.Checkbox(label="无损剪辑", value=True)
            btn = gr.Button("开始截取", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            video_output = gr.File(label="下载视频", visible=False)

    def process(video, start, end, lossless, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if video is None:
            add_log("请上传视频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        if end <= start:
            add_log("结束时间必须大于开始时间！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            output_path = _output_path(video.name, "clip")
            add_log(f"开始截取视频片段：{start}s → {end}s")
            progress(0.1, "正在截取...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                return clip_run(
                    video_path=video.name,
                    start_time=start,
                    end_time=end,
                    output_path=output_path,
                    lossless=lossless,
                )

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ 截取成功，时长：{result.get('duration', 0):.1f}秒")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[video_file, start_time, end_time, lossless_cut],
        outputs=[log, video_output],
    )


def build_extract_tab():
    """音频提取标签页：上传视频 → 提取音频 → 下载音频。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label="上传视频文件",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            audio_format = gr.Dropdown(
                label="输出音频格式",
                choices=["mp3", "wav", "flac", "aac"],
                value="mp3",
            )
            bitrate = gr.Textbox(
                label="比特率（可选）",
                placeholder="如 192k，留空使用默认值",
            )
            btn = gr.Button("开始提取", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            audio_output = gr.File(label="下载音频", visible=False)

    def process(video, fmt, bitrate_val, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if video is None:
            add_log("请上传视频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            output_path = _output_path_with_ext(video.name, "audio", fmt or "mp3")
            add_log(f"开始提取音频（{fmt}）...")
            progress(0.1, "正在提取...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                kwargs = {
                    "video_path": video.name,
                    "audio_format": fmt or "mp3",
                    "output_path": output_path,
                }
                if bitrate_val:
                    kwargs["bitrate"] = bitrate_val
                return extract_run(**kwargs)

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[video_file, audio_format, bitrate],
        outputs=[log, audio_output],
    )


def build_video_convert_tab():
    """视频转换标签页：上传视频 → 格式/参数设置 → 转换。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label="上传视频文件",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            target_format = gr.Dropdown(
                label="目标格式",
                choices=["mp4", "mkv", "mov", "flv", "avi", "webm"],
                value="mp4",
            )
            preset = gr.Dropdown(
                label="预设模板",
                choices=[
                    ("无", "none"),
                    ("短视频（1080x1920, 2Mbps）", "short_video"),
                    ("高清（1920x1080, 4Mbps）", "hd"),
                    ("省流量（854x480, 1Mbps）", "economy"),
                ],
                value="none",
            )
            resolution = gr.Textbox(
                label="分辨率（可选）",
                placeholder="如 1920x1080，预设为空时生效",
            )
            bitrate = gr.Textbox(
                label="视频码率（可选）",
                placeholder="如 4M，预设为空时生效",
            )
            btn = gr.Button("开始转换", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            video_output = gr.File(label="下载视频", visible=False)

    def process(video, target_fmt, preset_val, res, bitrate_val,
                progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if video is None:
            add_log("请上传视频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            output_path = _output_path_with_ext(video.name, "converted", target_fmt or "mp4")
            add_log(f"开始转换视频格式：→ {target_fmt}")
            progress(0.1, "正在转换...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                kwargs = {
                    "video_path": video.name,
                    "target_format": target_fmt or "mp4",
                    "output_path": output_path,
                }
                if preset_val and preset_val != "none":
                    kwargs["preset"] = preset_val
                if res:
                    kwargs["resolution"] = res
                if bitrate_val:
                    kwargs["bitrate"] = bitrate_val
                return convert_run(**kwargs)

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[video_file, target_format, preset, resolution, bitrate],
        outputs=[log, video_output],
    )


def build_audio_convert_tab():
    """音频转换标签页：上传音频 → 参数设置 → 转换。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label="上传音频文件",
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"],
            )
            target_format = gr.Dropdown(
                label="目标格式",
                choices=["mp3", "wav", "flac", "m4a", "ogg", "aac"],
                value="mp3",
            )
            bitrate = gr.Textbox(
                label="比特率（可选）",
                placeholder="如 320k，留空使用默认值",
            )
            sample_rate = gr.Number(
                label="采样率（可选）",
                value=44100, minimum=8000, maximum=192000,
            )
            channels = gr.Dropdown(
                label="声道",
                choices=[("立体声", "stereo"), ("单声道", "mono")],
                value="stereo",
            )
            btn = gr.Button("开始转换", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            audio_output = gr.File(label="下载音频", visible=False)

    def process(audio, target_fmt, bitrate_val, sr, ch,
                progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if audio is None:
            add_log("请上传音频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            output_path = _output_path_with_ext(audio.name, "converted", target_fmt or "mp3")
            channels_int = 2 if ch == "stereo" else 1

            add_log(f"开始转换音频格式：→ {target_fmt}")
            progress(0.1, "正在转换...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                kwargs = {
                    "audio_path": audio.name,
                    "target_format": target_fmt or "mp3",
                    "output_path": output_path,
                }
                if bitrate_val:
                    kwargs["bitrate"] = bitrate_val
                if sr:
                    kwargs["sample_rate"] = int(sr)
                kwargs["channels"] = channels_int
                converter = AudioConverter()
                return converter.run(**kwargs)

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[audio_file, target_format, bitrate, sample_rate, channels],
        outputs=[log, audio_output],
    )


def build_merge_tab():
    """音视频合成标签页：上传音频 + 可选视频 → 合成输出。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label="上传音频文件（必选）",
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            video_file = gr.File(
                label="上传视频文件（可选）",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            offset = gr.Number(label="音轨偏移（秒）", value=0)
            mute_original = gr.Checkbox(label="静音原视频音轨", value=True)
            btn = gr.Button("开始合成", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            video_output = gr.File(label="下载文件", visible=False)

    def process(audio, video, offset_val, mute, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if audio is None:
            add_log("请上传音频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            source_path = video.name if video else audio.name
            output_path = _output_path_with_ext(source_path, "merged", "mp4")

            add_log("开始音视频合成...")
            progress(0.1, "正在合成...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                kwargs = {
                    "audio_path": audio.name,
                    "output_path": output_path,
                    "offset": offset_val or 0,
                    "mute_original": mute,
                }
                if video is not None:
                    kwargs["video_path"] = video.name
                return merge_run(**kwargs)

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[audio_file, video_file, offset, mute_original],
        outputs=[log, video_output],
    )


def build_lyric_tab():
    """歌词嵌入标签页：上传音频 + LRC 歌词 → 嵌入元数据或封面。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label="上传音频文件",
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            lrc_file = gr.File(
                label="上传 LRC 歌词文件",
                file_types=[".lrc"],
            )
            mode = gr.Radio(
                label="嵌入模式",
                choices=[("元数据标签", "metadata"),
                         ("封面图片", "cover")],
                value="metadata",
            )
            offset = gr.Number(label="歌词偏移（秒，±5）", value=0, minimum=-5, maximum=5)
            btn = gr.Button("开始嵌入", variant="primary")

        with gr.Column(scale=2):
            log = gr.Textbox(label="处理日志", lines=20, max_lines=30, interactive=False)
            audio_output = gr.File(label="下载音频", visible=False)

    def process(audio, lrc, mode_val, offset_val, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if audio is None:
            add_log("请上传音频文件！")
            yield "\n".join(log_lines) + "\n", None
            return
        if lrc is None:
            add_log("请上传 LRC 歌词文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            ext = os.path.splitext(audio.name)[1]
            output_path = _output_path_with_ext(audio.name, f"lyric_{mode_val}", ext)

            add_log(f"开始嵌入歌词（{mode_val} 模式）...")
            progress(0.1, "正在处理...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                return lyric_run(
                    audio_path=audio.name,
                    lrc_path=lrc.name,
                    mode=mode_val,
                    offset=offset_val or 0,
                    output_path=output_path,
                )

            q, t = _start_task(task)
            for log_text, result in _poll_logs(q, t, log_lines):
                yield log_text, None

            if result is None:
                return

            if result["success"]:
                add_log(f"✅ {result['message']}（共 {result.get('lyrics_count', 0)} 句）")
                progress(1.0, "完成")
                yield "\n".join(log_lines) + "\n", \
                      gr.update(visible=True, value=result["output_path"])
            else:
                add_log(f"❌ {result['message']}")
                yield "\n".join(log_lines) + "\n", None

        except Exception as e:
            add_log(f"❌ 错误：{str(e)}")
            yield "\n".join(log_lines) + "\n", None

    btn.click(
        fn=process,
        inputs=[audio_file, lrc_file, mode, offset],
        outputs=[log, audio_output],
    )


# ============================================================
# 应用创建
# ============================================================

def create_app():
    """创建 Gradio 应用，包含全部 9 个功能标签页。"""
    with gr.Blocks(
        title="流媒工坊 - MediaFlow",
    ) as app:
        # 顶部标题
        gr.Markdown("# 🎬 流媒工坊 MediaFlow")
        gr.HTML(_check_ffmpeg())

        # 标签页
        with gr.Tabs():
            with gr.Tab("自动字幕", id="auto_subtitle"):
                build_auto_subtitle_tab()

            with gr.Tab("语音识别", id="asr"):
                build_asr_tab()

            with gr.Tab("视频字幕", id="subtitle"):
                build_subtitle_tab()

            with gr.Tab("视频截取", id="clip"):
                build_clip_tab()

            with gr.Tab("音频提取", id="extract"):
                build_extract_tab()

            with gr.Tab("视频转换", id="video_convert"):
                build_video_convert_tab()

            with gr.Tab("音频转换", id="audio_convert"):
                build_audio_convert_tab()

            with gr.Tab("音视频合成", id="merge"):
                build_merge_tab()

            with gr.Tab("歌词嵌入", id="lyric"):
                build_lyric_tab()

    return app


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    app = create_app()
    app.queue(default_concurrency_limit=5).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
