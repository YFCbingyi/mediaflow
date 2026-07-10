"""MediaFlow Gradio WebUI 应用。

提供图形化界面，集成所有功能模块。
"""

import logging
import os
import queue
import threading
from datetime import datetime

import gradio as gr

from src.core.ffmpeg_base import check_nvenc_support, get_ffmpeg_path, FFmpegError
from src.modules.auto_subtitle import AutoSubtitlePipeline
from src.modules.asr import ASRManager
from src.modules.subtitle import SubtitleAdder
from src.modules.clip import run as clip_run
from src.modules.extract_audio import run as extract_run
from src.modules.video_convert import run as convert_run
from src.modules.video_to_gif import run as gif_run
from src.modules.audio_convert import AudioConverter
from src.modules.audio_merge import run as merge_run
from src.modules.lyric import run as lyric_run
from src.utils.logger import setup_logging

logger = logging.getLogger("mediaflow")

# ============================================================
# i18n 国际化支持
# ============================================================

I18N = {
    "zh": {
        # 全局
        "app_title": "流媒工坊 MediaFlow",
        "language_label": "界面语言",
        "ffmpeg_ready": "✅ FFmpeg 已就绪",
        "ffmpeg_not_found": "❌ FFmpeg 未安装",
        # 标签页
        "tab_auto_subtitle": "自动字幕",
        "tab_asr": "语音识别",
        "tab_subtitle": "视频字幕",
        "tab_clip": "视频截取",
        "tab_extract": "音频提取",
        "tab_video_convert": "视频转换",
        "tab_audio_convert": "音频转换",
        "tab_merge": "音视频合成",
        "tab_video_merge": "视频合并",
        "tab_lyric": "歌词嵌入",
        "tab_translate": "字幕翻译",
        # 自动字幕标签页
        "upload_video": "上传视频文件",
        "backend": "识别后端",
        "language": "语言（可选）",
        "language_placeholder": "留空自动检测，如 zh/en/ja",
        "model": "模型",
        "model_info": "tiny/base/small/medium/large",
        "device": "设备",
        "device_info": "auto/cpu/cuda",
        "font": "字体",
        "font_size": "字号",
        "font_color": "字体颜色",
        "subtitle_mode": "字幕模式",
        "subtitle_hard": "硬字幕（CPU编码）",
        "subtitle_hard_cuda": "硬字幕（GPU加速）",
        "subtitle_soft": "软字幕（独立轨道）",
        "nvenc_preset": "NVENC 预设",
        "nvenc_p1": "p1（最快）",
        "nvenc_p2": "p2",
        "nvenc_p3": "p3",
        "nvenc_p4": "p4（推荐）",
        "nvenc_p5": "p5",
        "nvenc_p6": "p6",
        "nvenc_p7": "p7（最佳质量）",
        "keep_temp": "保留临时文件",
        # 音频预处理折叠面板
        "audio_preprocess": "音频预处理",
        "enable_denoise": "启用降噪滤镜",
        "highpass": "高通频率 (Hz)",
        "lowpass": "低通频率 (Hz)",
        "enable_normalize": "启用音量标准化",
        "enable_split_silence": "启用静音分割",
        # Whisper 解码参数折叠面板
        "whisper_decode": "Whisper 解码参数",
        "beam_size": "束搜索宽度",
        "temperature": "解码温度",
        "vad_filter": "启用 VAD 过滤（减少幻觉）",
        "compute_type": "计算类型",
        "compute_type_info": "float16（默认，速度快），int8（量化，需 faster-whisper）",
        "temp_format": "临时音频格式",
        "temp_format_info": "mp3（默认，省磁盘）/ wav",
        # 翻译设置折叠面板
        "translate_settings": "翻译设置（可选）",
        "target_language": "翻译目标语言",
        "start_button": "开始自动字幕",
        # 通用
        "log": "处理日志",
        "download_video": "下载视频",
        "download_subtitle": "下载字幕",
        "process_log": "处理日志",
        "start": "开始",
        "upload_audio": "上传音频文件",
        "output_format": "输出格式",
        # 音频格式选项
        "audio_format": "输出音频格式",
        "bitrate": "比特率（可选）",
        "bitrate_placeholder": "如 192k，留空使用默认值",
        # 视频转换
        "target_format": "目标格式",
        "preset": "预设模板",
        "preset_none": "无",
        "preset_short": "短视频（1080x1920, 2Mbps）",
        "preset_hd": "高清（1920x1080, 4Mbps）",
        "preset_economy": "省流量（854x480, 1Mbps）",
        "resolution": "分辨率（可选）",
        "resolution_placeholder": "如 1920x1080",
        "video_bitrate": "视频码率（可选）",
        "video_bitrate_placeholder": "如 4M",
        # 音频转换
        "sample_rate": "采样率",
        "channels": "声道",
        "channels_stereo": "立体声",
        "channels_mono": "单声道",
        # 视频截取
        "start_time": "开始时间（秒）",
        "end_time": "结束时间（秒）",
        "lossless_cut": "无损剪辑",
        # 音视频合成
        "upload_audio_mandatory": "上传音频文件（必选）",
        "upload_video_optional": "上传视频文件（可选）",
        "audio_offset": "音轨偏移（秒）",
        "mute_original": "静音原视频音轨",
        # 歌词嵌入
        "upload_lrc": "上传 LRC 歌词文件",
        "lyric_mode": "嵌入模式",
        "lyric_metadata": "元数据标签",
        "lyric_cover": "封面图片",
        "lyric_offset": "歌词偏移（秒，±5）",
        # 嵌入字幕
        "upload_subtitle": "上传字幕文件",
        # 自动字幕按钮
        "btn_asr_start": "开始识别",
        "btn_subtitle_start": "开始嵌入",
        "btn_clip_start": "开始截取",
        "btn_extract_start": "开始提取",
        "btn_convert_start": "开始转换",
        "btn_merge_start": "开始合成",
        "btn_video_merge_start": "开始合并",
        "btn_translate_start": "开始翻译",
        "btn_lyric_start": "开始嵌入",
        # 视频合并
        "table_video_merge": "视频文件列表（至少2个）",
        "merge_speed": "编码速度",
        "merge_speed_fast": "快速（NVENC GPU加速）",
        "merge_speed_balanced": "平衡",
        "merge_speed_best": "最佳画质",
        "merge_nvenc_note": "本机支持 NVENC GPU 加速，重新编码优先使用 GPU",
        "merge_cpu_note": "重新编码使用 CPU 编码（libx264）",
        # 字幕翻译
        "input_srt": "输入 SRT 字幕文件",
        "target_lang_translate": "翻译目标语言",
        "output_translate": "输出路径（可选）",
        "download_srt": "下载字幕",
        # 视频转换 NVENC 提示
        "video_convert_nvenc_note": "本机支持 NVENC GPU 加速编码，转换将自动使用",
        # 视频转 GIF
        "tab_to_gif": "视频转 GIF",
        "upload_video_gif": "上传视频文件",
        "gif_fps": "帧率 (fps)",
        "gif_width": "输出宽度（像素）",
        "gif_width_placeholder": "默认为 800，输入 -1 使用原宽",
        "gif_loop": "循环次数",
        "gif_loop_infinite": "无限循环",
        "gif_loop_once": "不循环",
        "gif_loop_3": "循环 3 次",
        "gif_loop_5": "循环 5 次",
        "gif_loop_custom": "自定义",
        "gif_palette": "调色板优化",
        "gif_palette_info": "开启可获得更高画质（默认开启），关闭则生成速度更快但色彩可能失真",
        "gif_start_time": "开始时间（秒）",
        "gif_start_time_placeholder": "留空从开头",
        "gif_duration": "持续时长（秒）",
        "gif_duration_placeholder": "留空到视频结束",
        "btn_gif_start": "开始转换",
        "download_gif": "下载 GIF",
        "gif_size_label": "输出大小",
        "gif_tip": "> 💡 **建议**：GIF 适合 10~30 秒的短视频片段。视频过长会导致文件巨大且处理缓慢，建议配合「开始时间」和「持续时长」截取需要的片段。",
        # 时间
        "download_audio": "下载音频",
        "download_file": "下载文件",
    },
    "en": {
        # Global
        "app_title": "MediaFlow Studio",
        "language_label": "UI Language",
        "ffmpeg_ready": "✅ FFmpeg Ready",
        "ffmpeg_not_found": "❌ FFmpeg Not Found",
        # Tabs
        "tab_auto_subtitle": "Auto Subtitle",
        "tab_asr": "Speech Recognition",
        "tab_subtitle": "Video Subtitle",
        "tab_clip": "Video Clip",
        "tab_extract": "Audio Extract",
        "tab_video_convert": "Video Convert",
        "tab_audio_convert": "Audio Convert",
        "tab_merge": "Audio/Video Merge",
        "tab_video_merge": "Video Merge",
        "tab_lyric": "Lyric Embed",
        "tab_translate": "Subtitle Translate",
        # Auto Subtitle Tab
        "upload_video": "Upload Video",
        "backend": "ASR Backend",
        "language": "Language",
        "language_placeholder": "Leave empty to auto-detect, e.g. zh/en/ja",
        "model": "Model",
        "model_info": "tiny/base/small/medium/large",
        "device": "Device",
        "device_info": "auto/cpu/cuda",
        "font": "Font",
        "font_size": "Font Size",
        "font_color": "Font Color",
        "subtitle_mode": "Subtitle Mode",
        "subtitle_hard": "Hard (CPU)",
        "subtitle_hard_cuda": "Hard (GPU)",
        "subtitle_soft": "Soft (Track)",
        "nvenc_preset": "NVENC Preset",
        "nvenc_p1": "p1 (Fastest)",
        "nvenc_p2": "p2",
        "nvenc_p3": "p3",
        "nvenc_p4": "p4 (Recommended)",
        "nvenc_p5": "p5",
        "nvenc_p6": "p6",
        "nvenc_p7": "p7 (Best Quality)",
        "keep_temp": "Keep Temp Files",
        # Audio Preprocess
        "audio_preprocess": "Audio Preprocessing",
        "enable_denoise": "Enable Denoise Filter",
        "highpass": "Highpass (Hz)",
        "lowpass": "Lowpass (Hz)",
        "enable_normalize": "Enable Normalization (loudnorm)",
        "enable_split_silence": "Enable Silence Split",
        # Whisper Decode Params
        "whisper_decode": "Whisper Decode Params",
        "beam_size": "Beam Size",
        "temperature": "Temperature",
        "vad_filter": "Enable VAD Filter",
        "compute_type": "Compute Type",
        "compute_type_info": "float16 (default, fast), int8 (quantized, needs faster-whisper)",
        "temp_format": "Temp Audio Format",
        "temp_format_info": "mp3 (default, space-saving) / wav",
        # Translation Settings
        "translate_settings": "Translation Settings",
        "target_language": "Target Language",
        "start_button": "Start Auto Subtitle",
        # Common
        "log": "Log",
        "download_video": "Download Video",
        "download_subtitle": "Download Subtitle",
        "process_log": "Process Log",
        "start": "Start",
        "upload_audio": "Upload Audio",
        "output_format": "Output Format",
        # Audio format
        "audio_format": "Audio Format",
        "bitrate": "Bitrate",
        "bitrate_placeholder": "e.g. 192k, leave empty for default",
        # Video Convert
        "target_format": "Target Format",
        "preset": "Preset",
        "preset_none": "None",
        "preset_short": "Short Video (1080x1920, 2Mbps)",
        "preset_hd": "HD (1920x1080, 4Mbps)",
        "preset_economy": "Economy (854x480, 1Mbps)",
        "resolution": "Resolution",
        "resolution_placeholder": "e.g. 1920x1080",
        "video_bitrate": "Video Bitrate",
        "video_bitrate_placeholder": "e.g. 4M",
        # Audio Convert
        "sample_rate": "Sample Rate",
        "channels": "Channels",
        "channels_stereo": "Stereo",
        "channels_mono": "Mono",
        # Video Clip
        "start_time": "Start Time (s)",
        "end_time": "End Time (s)",
        "lossless_cut": "Lossless Cut",
        # Merge
        "upload_audio_mandatory": "Upload Audio (Required)",
        "upload_video_optional": "Upload Video (Optional)",
        "audio_offset": "Audio Offset (s)",
        "mute_original": "Mute Original Audio",
        # Lyric
        "upload_lrc": "Upload LRC File",
        "lyric_mode": "Embed Mode",
        "lyric_metadata": "Metadata Tag",
        "lyric_cover": "Cover Image",
        "lyric_offset": "Offset (s, \u00b15)",
        # Subtitle
        "upload_subtitle": "Upload Subtitle File",
        # Buttons
        "btn_asr_start": "Start Recognition",
        "btn_subtitle_start": "Start Embedding",
        "btn_clip_start": "Start Clip",
        "btn_extract_start": "Start Extract",
        "btn_convert_start": "Start Convert",
        "btn_merge_start": "Start Merge",
        "btn_video_merge_start": "Start Merge",
        "btn_translate_start": "Start Translate",
        "btn_lyric_start": "Start Embed",
        # Video Merge
        "table_video_merge": "Video Files (at least 2)",
        "merge_speed": "Encoding Speed",
        "merge_speed_fast": "Fast (NVENC GPU)",
        "merge_speed_balanced": "Balanced",
        "merge_speed_best": "Best Quality",
        "merge_nvenc_note": "NVENC GPU acceleration detected, re-encoding will use GPU",
        "merge_cpu_note": "Re-encoding with CPU (libx264)",
        # Subtitle Translate
        "input_srt": "Input SRT File",
        "target_lang_translate": "Target Language",
        "output_translate": "Output Path (optional)",
        "download_srt": "Download Subtitle",
        # Video Convert NVENC hint
        "video_convert_nvenc_note": "NVENC GPU acceleration detected, conversion will use GPU automatically",
        # Video to GIF
        "tab_to_gif": "Video to GIF",
        "upload_video_gif": "Upload Video",
        "gif_fps": "Frame Rate (fps)",
        "gif_width": "Output Width (px)",
        "gif_width_placeholder": "Default 800, enter -1 for original width",
        "gif_loop": "Loop Count",
        "gif_loop_infinite": "Infinite",
        "gif_loop_once": "No Loop",
        "gif_loop_3": "Loop 3 Times",
        "gif_loop_5": "Loop 5 Times",
        "gif_loop_custom": "Custom",
        "gif_palette": "Palette Optimization",
        "gif_palette_info": "Better quality (default), disable for faster speed but possible color distortion",
        "gif_start_time": "Start Time (s)",
        "gif_start_time_placeholder": "Leave empty for beginning",
        "gif_duration": "Duration (s)",
        "gif_duration_placeholder": "Leave empty for full video",
        "btn_gif_start": "Start Convert",
        "download_gif": "Download GIF",
        "gif_size_label": "Output Size",
        "gif_tip": "> 💡 **Tip**: GIF works best for 10-30s short clips. Longer videos will produce huge files and slow processing. Use \"Start Time\" and \"Duration\" to trim the segment you need.",
        # Downloads
        "download_audio": "Download Audio",
        "download_file": "Download File",
    },
}


def _(key, lang="zh"):
    """获取指定语言的翻译文本。"""
    return I18N.get(lang, I18N["zh"]).get(key, key)


# ============================================================
# 实时国际化切换支持
# ============================================================

# 用于存储所有可翻译的 Gradio 组件
_TRANSLATABLE = []  # list of (component, {attr: key, ...})


def add_t(component, **attrs):
    """注册一个可翻译的组件。

    attrs 格式: {attr_name: i18n_key, ...}
    支持的 attr_name: label, info, placeholder
    对于 choices 用 'choices' 键，值为 [(label_key, value), ...]
    """
    _TRANSLATABLE.append((component, attrs))


def _t_update(lang):
    """为所有注册组件生成 gr.update 列表。"""
    from copy import deepcopy
    updates = []
    for component, attrs in _TRANSLATABLE:
        kwargs = {}
        for attr, key_or_pairs in attrs.items():
            if attr == "choices":
                # key_or_pairs 是 [(i18n_key, value), ...]
                kwargs["choices"] = [(_(key, lang), val) for key, val in key_or_pairs]
            else:
                kwargs[attr] = _(key_or_pairs, lang)
        updates.append(gr.update(**kwargs))
    return updates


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

def _check_ffmpeg(lang="zh") -> str:
    """检测 FFmpeg 是否可用，返回状态栏 HTML。"""
    try:
        get_ffmpeg_path()
        return f'<div class="status-bar" style="background: #d4edda; color: #155724">{_("ffmpeg_ready", lang)}</div>'
    except FFmpegError:
        return f'<div class="status-bar" style="background: #f8d7da; color: #721c24">{_("ffmpeg_not_found", lang)}</div>'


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

def build_auto_subtitle_tab(lang="zh"):
    """自动字幕标签页：上传视频 → 提取音频 → ASR 识别 → 生成 SRT → 嵌入字幕。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video")
            backend = gr.Dropdown(
                label=_("backend", lang),
                choices=["bcut", "jianying", "whisper-python", "whisper-cpp"],
                value="whisper-python",
            )
            add_t(backend, label="backend")
            language = gr.Textbox(
                label=_("language", lang),
                placeholder=_("language_placeholder", lang),
            )
            add_t(language, label="language", placeholder="language_placeholder")
            model = gr.Dropdown(
                label=_("model", lang),
                choices=["tiny", "base", "small", "medium", "large"],
                value="medium",
            )
            add_t(model, label="model")
            device = gr.Dropdown(
                label=_("device", lang),
                choices=["auto", "cpu", "cuda"],
                value="auto",
            )
            add_t(device, label="device")
            font_name = gr.Textbox(label=_("font", lang), value="Microsoft YaHei")
            add_t(font_name, label="font")
            font_size = gr.Number(label=_("font_size", lang), value=60, minimum=1, maximum=200)
            add_t(font_size, label="font_size")
            font_color = gr.Textbox(label=_("font_color", lang), value="white")
            add_t(font_color, label="font_color")
            subtitle_mode = gr.Radio(
                label=_("subtitle_mode", lang),
                choices=[(_("subtitle_hard", lang), "hard"),
                         (_("subtitle_hard_cuda", lang), "hard-cuda"),
                         (_("subtitle_soft", lang), "soft")],
                value="hard",
            )
            add_t(subtitle_mode, label="subtitle_mode", choices=[
                ("subtitle_hard", "hard"), ("subtitle_hard_cuda", "hard-cuda"), ("subtitle_soft", "soft")
            ])
            nvenc_preset = gr.Dropdown(
                label=_("nvenc_preset", lang),
                choices=[(_("nvenc_p1", lang), "p1"), (_("nvenc_p2", lang), "p2"), (_("nvenc_p3", lang), "p3"),
                         (_("nvenc_p4", lang), "p4"), (_("nvenc_p5", lang), "p5"), (_("nvenc_p6", lang), "p6"),
                         (_("nvenc_p7", lang), "p7")],
                value="p4",
                visible=False,
            )
            add_t(nvenc_preset, label="nvenc_preset", choices=[
                ("nvenc_p1", "p1"), ("nvenc_p2", "p2"), ("nvenc_p3", "p3"),
                ("nvenc_p4", "p4"), ("nvenc_p5", "p5"), ("nvenc_p6", "p6"),
                ("nvenc_p7", "p7"),
            ])
            keep_temp = gr.Checkbox(label=_("keep_temp", lang), value=False)
            add_t(keep_temp, label="keep_temp")

            with gr.Accordion(_("audio_preprocess", lang), open=False) as ap_accordion:
                add_t(ap_accordion, label="audio_preprocess")
                enable_denoise = gr.Checkbox(label=_("enable_denoise", lang), value=False)
                add_t(enable_denoise, label="enable_denoise")
                highpass_freq = gr.Number(label=_("highpass", lang), value=200, minimum=20, maximum=1000)
                add_t(highpass_freq, label="highpass")
                lowpass_freq = gr.Number(label=_("lowpass", lang), value=3000, minimum=500, maximum=8000)
                add_t(lowpass_freq, label="lowpass")
                enable_normalize = gr.Checkbox(label=_("enable_normalize", lang), value=False)
                add_t(enable_normalize, label="enable_normalize")
                enable_split_silence = gr.Checkbox(label=_("enable_split_silence", lang), value=False)
                add_t(enable_split_silence, label="enable_split_silence")

            with gr.Accordion(_("whisper_decode", lang), open=False) as wd_accordion:
                add_t(wd_accordion, label="whisper_decode")
                beam_size = gr.Slider(label=_("beam_size", lang), minimum=1, maximum=10, step=1, value=5)
                add_t(beam_size, label="beam_size")
                temperature = gr.Slider(label=_("temperature", lang), minimum=0.0, maximum=1.0, step=0.1, value=0.0)
                add_t(temperature, label="temperature")
                enable_vad_filter = gr.Checkbox(label=_("vad_filter", lang), value=False)
                add_t(enable_vad_filter, label="vad_filter")
                compute_type = gr.Dropdown(
                    label=_("compute_type", lang),
                    choices=["float16", "float32", "int8"],
                    value="float16",
                    info=_("compute_type_info", lang),
                )
                add_t(compute_type, label="compute_type", info="compute_type_info")
                temp_format = gr.Dropdown(
                    label=_("temp_format", lang),
                    choices=["mp3", "wav"],
                    value="mp3",
                    info=_("temp_format_info", lang),
                )
                add_t(temp_format, label="temp_format", info="temp_format_info")

            with gr.Accordion(_("translate_settings", lang), open=False) as ts_accordion:
                add_t(ts_accordion, label="translate_settings")
                target_lang = gr.Dropdown(
                    label=_("target_language", lang),
                    choices=["英语", "日语", "韩语", "法语", "德语", "西班牙语",
                             "俄语", "葡萄牙语", "意大利语", "阿拉伯语",
                             "泰语", "越南语", "印尼语", "繁体中文", "简体中文", "粤语"],
                    value=None,
                    allow_custom_value=True,
                )
                add_t(target_lang, label="target_language")

            # 动态显示/隐藏 NVENC 预设
            subtitle_mode.change(
                fn=lambda m: gr.update(visible=(m == "hard-cuda")),
                inputs=subtitle_mode,
                outputs=nvenc_preset,
            )

        with gr.Column(scale=2):
            btn = gr.Button(_("start_button", lang), variant="primary")
            add_t(btn, value="start_button")
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_video", lang), visible=False)
            srt_output = gr.File(label=_("download_subtitle", lang), visible=False)

    def process(video, backend_val, lang, model_name, dev,
                fname, fsize, fcolor, sub_mode, nv_preset, keep,
                enable_denoise_val, highpass_freq_val, lowpass_freq_val,
                enable_normalize_val, enable_split_silence_val,
                beam_size_val, temperature_val, enable_vad_filter_val, compute_type_val,
                temp_format_val,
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
                "font_size": int(fsize) if fsize else 60,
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
                    temp_audio_format=temp_format_val,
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
                temp_format,
                target_lang],
        outputs=[log, video_output, srt_output],
    )


def build_asr_tab(lang="zh"):
    """语音识别标签页：上传音频 → ASR 识别 → 下载字幕文件。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label=_("upload_audio", lang),
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            add_t(audio_file, label="upload_audio")
            backend = gr.Dropdown(
                label=_("backend", lang),
                choices=["bcut", "jianying", "whisper-python", "whisper-cpp"],
                value="bcut",
            )
            add_t(backend, label="backend")
            language = gr.Textbox(
                label=_("language", lang),
                placeholder="Leave empty to auto-detect, e.g. zh/en",
            )
            add_t(language, label="language", placeholder="language_placeholder")
            model = gr.Textbox(
                label=_("model", lang),
                placeholder="tiny / base / small / medium / large",
                value="base",
            )
            add_t(model, label="model")
            device = gr.Dropdown(
                label=_("device", lang),
                choices=["auto", "cpu", "cuda"],
                value="auto",
            )
            add_t(device, label="device")
            output_format = gr.Dropdown(
                label=_("output_format", lang),
                choices=["srt", "txt", "json"],
                value="srt",
            )
            add_t(output_format, label="output_format")
            btn = gr.Button(_("btn_asr_start", lang), variant="primary")
            add_t(btn, value="btn_asr_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            subtitle_output = gr.File(label=_("download_subtitle", lang), visible=False)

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


def build_subtitle_tab(lang="zh"):
    """视频字幕标签页：上传视频 + 字幕 → 嵌入字幕 → 下载视频。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video")
            subtitle_file = gr.File(
                label=_("upload_subtitle", lang),
                file_types=[".srt", ".ass", ".lrc"],
            )
            add_t(subtitle_file, label="upload_subtitle")
            mode = gr.Radio(
                label=_("subtitle_mode", lang),
                choices=[(_("subtitle_hard", lang), "hard"),
                         (_("subtitle_hard_cuda", lang), "hard-cuda"),
                         (_("subtitle_soft", lang), "soft")],
                value="hard",
            )
            add_t(mode, label="subtitle_mode", choices=[
                ("subtitle_hard", "hard"), ("subtitle_hard_cuda", "hard-cuda"), ("subtitle_soft", "soft")
            ])
            font_name = gr.Textbox(label=_("font", lang), value="Microsoft YaHei")
            add_t(font_name, label="font")
            font_size = gr.Number(label=_("font_size", lang), value=60, minimum=1, maximum=200)
            add_t(font_size, label="font_size")
            font_color = gr.Textbox(label=_("font_color", lang), value="white")
            add_t(font_color, label="font_color")
            btn = gr.Button(_("btn_subtitle_start", lang), variant="primary")
            add_t(btn, value="btn_subtitle_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_video", lang), visible=False)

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
                font_size=int(fsize) if fsize else 60,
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
                    font_size=int(fsize) if fsize else 60,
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


def build_clip_tab(lang="zh"):
    """视频截取标签页：上传视频 → 设置起止时间 → 截取片段。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video")
            start_time = gr.Number(label=_("start_time", lang), value=0, minimum=0)
            add_t(start_time, label="start_time")
            end_time = gr.Number(label=_("end_time", lang), value=10, minimum=0)
            add_t(end_time, label="end_time")
            lossless_cut = gr.Checkbox(label=_("lossless_cut", lang), value=True)
            add_t(lossless_cut, label="lossless_cut")
            btn = gr.Button(_("btn_clip_start", lang), variant="primary")
            add_t(btn, value="btn_clip_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_video", lang), visible=False)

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


def build_extract_tab(lang="zh"):
    """音频提取标签页：上传视频 → 提取音频 → 下载音频。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video")
            audio_format = gr.Dropdown(
                label=_("audio_format", lang),
                choices=["mp3", "wav", "flac", "aac"],
                value="mp3",
            )
            add_t(audio_format, label="audio_format")
            bitrate = gr.Textbox(
                label=_("bitrate", lang),
                placeholder=_("bitrate_placeholder", lang),
            )
            add_t(bitrate, label="bitrate", placeholder="bitrate_placeholder")
            btn = gr.Button(_("btn_extract_start", lang), variant="primary")
            add_t(btn, value="btn_extract_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            audio_output = gr.File(label=_("download_audio", lang), visible=False)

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


def build_video_convert_tab(lang="zh"):
    """视频转换标签页：上传视频 → 格式/参数设置 → 转换。"""
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video")
            target_format = gr.Dropdown(
                label=_("target_format", lang),
                choices=["mp4", "mkv", "mov", "flv", "avi", "webm"],
                value="mp4",
            )
            add_t(target_format, label="target_format")
            preset = gr.Dropdown(
                label=_("preset", lang),
                choices=[
                    (_("preset_none", lang), "none"),
                    (_("preset_short", lang), "short_video"),
                    (_("preset_hd", lang), "hd"),
                    (_("preset_economy", lang), "economy"),
                ],
                value="none",
            )
            add_t(preset, label="preset", choices=[
                ("preset_none", "none"), ("preset_short", "short_video"),
                ("preset_hd", "hd"), ("preset_economy", "economy"),
            ])
            resolution = gr.Textbox(
                label=_("resolution", lang),
                placeholder=_("resolution_placeholder", lang),
            )
            add_t(resolution, label="resolution", placeholder="resolution_placeholder")
            bitrate = gr.Textbox(
                label=_("video_bitrate", lang),
                placeholder=_("video_bitrate_placeholder", lang),
            )
            add_t(bitrate, label="video_bitrate", placeholder="video_bitrate_placeholder")
            btn = gr.Button(_("btn_convert_start", lang), variant="primary")
            add_t(btn, value="btn_convert_start")
            nvenc_check = check_nvenc_support()
            if nvenc_check:
                gr.Markdown(f"🌩️ {_('video_convert_nvenc_note', lang)}")
            else:
                gr.Markdown(f"💻 {_('merge_cpu_note', lang)}")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_video", lang), visible=False)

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


def build_video_to_gif_tab(lang="zh"):
    """视频转 GIF 标签页：上传视频 → 参数设置 → 转换 GIF。"""
    gr.Markdown(
        _("gif_tip", lang)
    )
    with gr.Row():
        with gr.Column(scale=1):
            video_file = gr.File(
                label=_("upload_video_gif", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm",
                            ".mts", ".m2ts"],
            )
            add_t(video_file, label="upload_video_gif")
            with gr.Row():
                fps = gr.Number(label=_("gif_fps", lang), value=10, minimum=1, maximum=60, step=1)
                add_t(fps, label="gif_fps")
                width = gr.Number(label=_("gif_width", lang), value=800, minimum=-1, step=2)
                add_t(width, label="gif_width")
            loop = gr.Radio(
                label=_("gif_loop", lang),
                choices=[
                    (_("gif_loop_infinite", lang), 0),
                    (_("gif_loop_once", lang), -1),
                    (_("gif_loop_3", lang), 3),
                    (_("gif_loop_5", lang), 5),
                ],
                value=0,
            )
            add_t(loop, label="gif_loop", choices=[
                ("gif_loop_infinite", 0), ("gif_loop_once", -1),
                ("gif_loop_3", 3), ("gif_loop_5", 5),
            ])
            with gr.Row():
                start_time = gr.Number(
                    label=_("gif_start_time", lang), value=None,
                    minimum=0, precision=1,
                )
                add_t(start_time, label="gif_start_time")
                duration = gr.Number(
                    label=_("gif_duration", lang), value=None,
                    minimum=0, precision=1,
                )
                add_t(duration, label="gif_duration")
            use_palette = gr.Checkbox(
                label=_("gif_palette", lang), value=True,
                info=_("gif_palette_info", lang),
            )
            add_t(use_palette, label="gif_palette", info="gif_palette_info")
            btn = gr.Button(_("btn_gif_start", lang), variant="primary")
            add_t(btn, value="btn_gif_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            gif_output = gr.File(label=_("download_gif", lang), visible=False)
            add_t(gif_output, label="download_gif")

    def process(video, fps_val, width_val, loop_val, start, dur, palette,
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
            output_path = _output_path(video.name, "_to_gif")
            add_log(f"开始转换 GIF（fps={fps_val}, 宽度={width_val}, 循环={loop_val}）")
            progress(0.1, "正在转换...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                result = gif_run(
                    video_path=video.name,
                    fps=int(fps_val or 10),
                    width=int(width_val or 800),
                    start_time=start if start and start > 0 else None,
                    duration=dur if dur and dur > 0 else None,
                    loop=int(loop_val or 0),
                    use_palette=palette,
                    output_path=output_path,
                )
                return result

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
        inputs=[video_file, fps, width, loop, start_time, duration, use_palette],
        outputs=[log, gif_output],
    )


def build_audio_convert_tab(lang="zh"):
    """音频转换标签页：上传音频 → 参数设置 → 转换。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label=_("upload_audio", lang),
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"],
            )
            add_t(audio_file, label="upload_audio")
            target_format = gr.Dropdown(
                label=_("target_format", lang),
                choices=["mp3", "wav", "flac", "m4a", "ogg", "aac"],
                value="mp3",
            )
            add_t(target_format, label="target_format")
            bitrate = gr.Textbox(
                label=_("bitrate", lang),
                placeholder="如 320k，留空使用默认值",
            )
            add_t(bitrate, label="bitrate", placeholder="bitrate_placeholder")
            sample_rate = gr.Number(
                label=_("sample_rate", lang),
                value=44100, minimum=8000, maximum=192000,
            )
            add_t(sample_rate, label="sample_rate")
            channels = gr.Dropdown(
                label=_("channels", lang),
                choices=[(_("channels_stereo", lang), "stereo"), (_("channels_mono", lang), "mono")],
                value="stereo",
            )
            add_t(channels, label="channels", choices=[
                ("channels_stereo", "stereo"), ("channels_mono", "mono"),
            ])
            btn = gr.Button(_("btn_convert_start", lang), variant="primary")
            add_t(btn, value="btn_convert_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            audio_output = gr.File(label=_("download_audio", lang), visible=False)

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


def build_merge_tab(lang="zh"):
    """音视频合成标签页：上传音频 + 可选视频 → 合成输出。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label=_("upload_audio_mandatory", lang),
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            add_t(audio_file, label="upload_audio_mandatory")
            video_file = gr.File(
                label=_("upload_video_optional", lang),
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"],
            )
            add_t(video_file, label="upload_video_optional")
            offset = gr.Number(label=_("audio_offset", lang), value=0)
            add_t(offset, label="audio_offset")
            mute_original = gr.Checkbox(label=_("mute_original", lang), value=True)
            add_t(mute_original, label="mute_original")
            btn = gr.Button(_("btn_merge_start", lang), variant="primary")
            add_t(btn, value="btn_merge_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_file", lang), visible=False)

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


def build_lyric_tab(lang="zh"):
    """歌词嵌入标签页：上传音频 + LRC 歌词 → 嵌入元数据或封面。"""
    with gr.Row():
        with gr.Column(scale=1):
            audio_file = gr.File(
                label=_("upload_audio", lang),
                file_types=[".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"],
            )
            add_t(audio_file, label="upload_audio")
            lrc_file = gr.File(
                label=_("upload_lrc", lang),
                file_types=[".lrc"],
            )
            add_t(lrc_file, label="upload_lrc")
            mode = gr.Radio(
                label=_("lyric_mode", lang),
                choices=[(_("lyric_metadata", lang), "metadata"),
                         (_("lyric_cover", lang), "cover")],
                value="metadata",
            )
            add_t(mode, label="lyric_mode", choices=[
                ("lyric_metadata", "metadata"), ("lyric_cover", "cover"),
            ])
            offset = gr.Number(label=_("lyric_offset", lang), value=0, minimum=-5, maximum=5)
            add_t(offset, label="lyric_offset")
            btn = gr.Button(_("btn_lyric_start", lang), variant="primary")
            add_t(btn, value="btn_lyric_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            audio_output = gr.File(label=_("download_audio", lang), visible=False)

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


def build_video_merge_tab(lang="zh"):
    """视频合并标签页：选择多个视频 → 合并参数 → 合并。"""
    nvenc_check = check_nvenc_support()
    with gr.Row():
        with gr.Column(scale=1):
            video_files = gr.File(
                label=_("table_video_merge", lang),
                file_count="multiple",
                file_types=[".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".ts"],
            )
            add_t(video_files, label="table_video_merge")
            speed = gr.Radio(
                label=_("merge_speed", lang),
                choices=[
                    (_("merge_speed_fast", lang), "fast"),
                    (_("merge_speed_balanced", lang), "balanced"),
                    (_("merge_speed_best", lang), "best"),
                ],
                value="fast",
            )
            add_t(speed, label="merge_speed", choices=[
                ("merge_speed_fast", "fast"),
                ("merge_speed_balanced", "balanced"),
                ("merge_speed_best", "best"),
            ])
            no_lossless = gr.Checkbox(label="强制重新编码", value=False)
            if nvenc_check:
                gr.Markdown(f"🌩️ {_('merge_nvenc_note', lang)}")
            else:
                gr.Markdown(f"💻 {_('merge_cpu_note', lang)}")
            btn = gr.Button(_("btn_video_merge_start", lang), variant="primary")
            add_t(btn, value="btn_video_merge_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            video_output = gr.File(label=_("download_video", lang), visible=False)

    def process(videos, speed_val, force_recode, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if not videos or len(videos) < 2:
            add_log("请至少上传 2 个视频文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            file_list = [v.name for v in videos]
            add_log(f"开始合并 {len(file_list)} 个视频文件...")
            progress(0.1, "正在合并...")
            yield "\n".join(log_lines) + "\n", None

            def task():
                from src.modules.video_merge import run as merge_run
                return merge_run(
                    file_list=file_list,
                    lossless=not force_recode,
                    speed=speed_val,
                )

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
        inputs=[video_files, speed, no_lossless],
        outputs=[log, video_output],
    )


def build_translate_tab(lang="zh"):
    """字幕翻译标签页：上传 SRT → 选择目标语言 → 翻译。"""
    from src.modules.translator import TargetLanguage

    target_labels = TargetLanguage.labels()
    with gr.Row():
        with gr.Column(scale=1):
            srt_file = gr.File(
                label=_("input_srt", lang),
                file_types=[".srt"],
            )
            add_t(srt_file, label="input_srt")
            target_lang = gr.Dropdown(
                label=_("target_lang_translate", lang),
                choices=target_labels,
                value="简体中文",
            )
            add_t(target_lang, label="target_lang_translate")
            btn = gr.Button(_("btn_translate_start", lang), variant="primary")
            add_t(btn, value="btn_translate_start")

        with gr.Column(scale=2):
            log = gr.Textbox(label=_("process_log", lang), lines=20, max_lines=30, interactive=False)
            add_t(log, label="process_log")
            srt_output = gr.File(label=_("download_srt", lang), visible=False)

    def process(srt, target, progress=gr.Progress()):
        log_lines = []

        def add_log(msg):
            log_lines.append(f"[{_get_timestamp()}] {msg}")
            logger.info(msg)

        if srt is None:
            add_log("请上传 SRT 字幕文件！")
            yield "\n".join(log_lines) + "\n", None
            return

        try:
            from src.modules.translator import BingTranslator, TargetLanguage as TL
            lang_enum = TL.from_label(target)
            if lang_enum is None:
                add_log(f"不支持的目标语言：{target}")
                yield "\n".join(log_lines) + "\n", None
                return

            add_log(f"开始翻译字幕（{target}）...")
            progress(0.1, "正在翻译...")
            yield "\n".join(log_lines) + "\n", None

            output_path = _output_path(srt.name, f"translated_{target}")

            def task():
                translator = BingTranslator(target_language=lang_enum)
                translator.translate_srt(srt.name, output_path)
                return {"success": True, "output_path": output_path, "message": f"翻译完成（{target}）"}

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
        inputs=[srt_file, target_lang],
        outputs=[log, srt_output],
    )


# ============================================================
# 应用创建
# ============================================================

def create_app(lang: str = "zh"):
    """创建 Gradio 应用，包含全部 9 个功能标签页。"""
    with gr.Blocks(
        title=_("app_title", lang),
    ) as app:
        with gr.Row():
            gr.Markdown(f"# 🎬 {_('app_title', lang)}")
            lang_radio = gr.Dropdown(
                choices=[("中文", "zh"), ("English", "en")],
                value=lang,
                show_label=False,
                scale=0,
                min_width=120,
            )
        gr.HTML(_check_ffmpeg(lang))

        # 标签页
        with gr.Tabs():
            with gr.Tab(_("tab_auto_subtitle", lang), id="auto_subtitle") as tab_auto:
                add_t(tab_auto, label="tab_auto_subtitle")
                build_auto_subtitle_tab(lang)

            with gr.Tab(_("tab_asr", lang), id="asr") as tab_asr:
                add_t(tab_asr, label="tab_asr")
                build_asr_tab(lang)

            with gr.Tab(_("tab_subtitle", lang), id="subtitle") as tab_subtitle:
                add_t(tab_subtitle, label="tab_subtitle")
                build_subtitle_tab(lang)

            with gr.Tab(_("tab_clip", lang), id="clip") as tab_clip:
                add_t(tab_clip, label="tab_clip")
                build_clip_tab(lang)

            with gr.Tab(_("tab_extract", lang), id="extract") as tab_extract:
                add_t(tab_extract, label="tab_extract")
                build_extract_tab(lang)

            with gr.Tab(_("tab_video_convert", lang), id="video_convert") as tab_video_convert:
                add_t(tab_video_convert, label="tab_video_convert")
                build_video_convert_tab(lang)

            with gr.Tab(_("tab_to_gif", lang), id="to_gif") as tab_to_gif:
                add_t(tab_to_gif, label="tab_to_gif")
                build_video_to_gif_tab(lang)

            with gr.Tab(_("tab_audio_convert", lang), id="audio_convert") as tab_audio_convert:
                add_t(tab_audio_convert, label="tab_audio_convert")
                build_audio_convert_tab(lang)

            with gr.Tab(_("tab_merge", lang), id="merge") as tab_merge:
                add_t(tab_merge, label="tab_merge")
                build_merge_tab(lang)

            with gr.Tab(_("tab_video_merge", lang), id="video_merge") as tab_video_merge:
                add_t(tab_video_merge, label="tab_video_merge")
                build_video_merge_tab(lang)

            with gr.Tab(_("tab_translate", lang), id="translate") as tab_translate:
                add_t(tab_translate, label="tab_translate")
                build_translate_tab(lang)

            with gr.Tab(_("tab_lyric", lang), id="lyric") as tab_lyric:
                add_t(tab_lyric, label="tab_lyric")
                build_lyric_tab(lang)

        # 语言切换（实时，无刷新）
        # 注：必须放在所有标签页之后，确保 _TRANSLATABLE 已填充所有组件
        lang_radio.change(
            fn=_t_update,
            inputs=lang_radio,
            outputs=[comp for comp, _ in _TRANSLATABLE],
        )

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
