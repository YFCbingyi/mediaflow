"""自动字幕流水线模块。

串联 提取音频 → ASR 识别 → 生成 SRT → [可选翻译] → 嵌入视频 完整流程。
"""

import logging
import os
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

from src.modules.extract_audio import run as extract_audio
from src.modules.asr import ASRManager
from src.modules.subtitle import SubtitleAdder
from src.modules.translator import BingTranslator, TargetLanguage, convert_srt_to_simplified, contains_chinese
from src.utils.file_helper import validate_file_exists, get_file_format
from src.utils.config import config


class AutoSubtitlePipeline:
    """自动字幕流水线，串联 提取音频 → ASR 识别 → 生成 SRT → [可选翻译] → 嵌入字幕 五个步骤。

    Args:
        video_path: 视频文件路径
        asr_backend: ASR 后端名称（bcut/jianying/whisper-cpp/whisper-python）
        asr_kwargs: ASR 后端参数字典（language, model, device, whisper_path, need_word_time_stamp 等）
        subtitle_style: 字幕样式参数字典（font_size, font_color, ...）
        keep_temp: 是否保留中间临时文件
        output_dir: 输出目录，None 时使用视频所在目录
        target_language: 目标语言名称，如"英语""日语""韩语"，None 时不翻译只原样嵌入
        subtitle_mode: 字幕模式，"hard" 硬字幕（嵌入画面）或 "soft" 软字幕（独立轨道）
        wrap_style: ASS 自动折行模式，0=智能折行，1=仅 \\N 换行，2=不折行，3=同 0 但折行宽度更大（默认 0）
        denoise: 是否启用降噪滤镜（默认 False）
        highpass: 高通滤波器频率 Hz（默认 200）
        lowpass: 低通滤波器频率 Hz（默认 3000）
        normalize: 是否启用音量标准化（默认 False）
        split_silence: 是否启用静音分割（默认 False）
        beam_size: Whisper 束搜索宽度（默认 5）
        temperature: Whisper 解码温度（默认 0.0）
        vad_filter: 是否启用 VAD 过滤（默认 False）
        temp_audio_format: 临时音频格式，"mp3"（默认，省磁盘）或 "wav"
        compute_type: Whisper 模型计算类型（默认 "float16"），仅 whisper-python 后端生效
    """

    STAGES_BASE = [
        ("extract", "正在提取音频"),
        ("preprocess", "正在预处理音频"),
        ("asr", "正在语音识别"),
        ("srt", "正在生成字幕"),
    ]
    STAGE_TRANSLATE = ("translate", "正在翻译字幕")
    STAGE_EMBED = ("embed", "正在嵌入字幕")

    def __init__(
        self,
        video_path: str,
        asr_backend: str = "bcut",
        asr_kwargs: Optional[dict] = None,
        subtitle_style: Optional[dict] = None,
        keep_temp: bool = False,
        output_dir: Optional[str] = None,
        target_language: Optional[str] = None,
        subtitle_mode: str = "hard",
        wrap_style: int = 0,
        # V2.0: 音频预处理参数
        denoise: bool = False,
        highpass: int = 200,
        lowpass: int = 3000,
        normalize: bool = False,
        split_silence: bool = False,
        # V2.0: Whisper 解码参数
        beam_size: int = 5,
        temperature: float = 0.0,
        vad_filter: bool = False,
        # V2.0: 临时音频格式（节省磁盘）
        temp_audio_format: str = "mp3",
        # V2.0: 计算类型
        compute_type: str = "float16",
        # 双语字幕
        bilingual: bool = True,
    ):
        logger.info(
            f"初始化自动字幕流水线：视频={video_path}，ASR后端={asr_backend}，字幕模式={subtitle_mode}"
        )

        # 校验视频文件
        validate_file_exists(video_path)
        ext = get_file_format(video_path)
        if ext not in config.video_formats:
            supported = ", ".join(sorted(config.video_formats))
            raise ValueError(
                f"不支持的视频格式：.{ext}，当前仅支持：{supported}"
            )

        # 校验 ASR 后端
        if asr_backend not in ASRManager.BACKENDS:
            raise ValueError(
                f"不支持的 ASR 后端：{asr_backend}，"
                f"可选：{', '.join(ASRManager.BACKENDS)}"
            )

        # 校验目标语言
        if target_language is not None:
            lang = TargetLanguage.from_label(target_language)
            if lang is None:
                supported = ", ".join(TargetLanguage.labels())
                raise ValueError(
                    f"不支持的目标语言：{target_language}，"
                    f"可选：{supported}"
                )

        # 校验字幕模式
        if subtitle_mode not in ("hard", "hard-cuda", "soft"):
            raise ValueError(
                f"不支持的字幕模式：{subtitle_mode}，"
                f"可选：hard（硬字幕CPU）/ hard-cuda（硬字幕GPU加速）/ soft（软字幕）"
            )

        self.video_path = video_path
        self.asr_backend = asr_backend
        self.asr_kwargs = asr_kwargs or {}
        self.subtitle_style = subtitle_style or {}
        self.keep_temp = keep_temp
        self.output_dir = output_dir
        self.target_language = target_language
        self.subtitle_mode = subtitle_mode
        self.nvenc_preset = self.subtitle_style.get("nvenc_preset", "p4")
        self.wrap_style = wrap_style

        # V2.0: 音频预处理参数
        self.denoise = denoise
        self.highpass = highpass
        self.lowpass = lowpass
        self.normalize = normalize
        self.split_silence = split_silence
        # V2.0: Whisper 解码参数
        self.beam_size = beam_size
        self.temperature = temperature
        self.vad_filter = vad_filter

        # V2.0: 临时音频格式 & 计算类型
        self.temp_audio_format = temp_audio_format
        self.compute_type = compute_type
        self.bilingual = bilingual

        # 解析视频文件名
        video_path_obj = Path(video_path)
        self.video_stem = video_path_obj.stem
        self.video_dir = video_path_obj.parent

        # 确定输出目录
        if output_dir is not None:
            self._out_dir = os.path.abspath(output_dir)
        else:
            self._out_dir = os.path.join(
                os.path.abspath(self.video_dir),
                config.default_output_dir_name,
            )
        os.makedirs(self._out_dir, exist_ok=True)

    @property
    def STAGES(self) -> list:
        """返回当前流水线阶段列表（根据配置动态生成）。"""
        stages = list(self.STAGES_BASE)
        if self.target_language:
            stages.append(self.STAGE_TRANSLATE)
        stages.append(self.STAGE_EMBED)
        return stages

    @property
    def _temp_audio_path(self) -> str:
        """临时音频文件路径（MP3 格式，省磁盘）。"""
        ext = self.temp_audio_format
        return os.path.join(self._out_dir, f"{self.video_stem}_temp.{ext}")

    @property
    def _preprocessed_audio_path(self) -> str:
        """预处理后的临时音频文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}_preprocessed.wav")

    @property
    def _output_srt_path(self) -> str:
        """输出 SRT 字幕文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}.srt")

    @property
    def _output_video_path(self) -> str:
        """输出视频文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}_subtitled.mp4")

    def _cleanup_temp(self):
        """清理临时音频文件。"""
        if not self.keep_temp:
            for wav_path in [self._temp_audio_path, self._preprocessed_audio_path]:
                if os.path.exists(wav_path):
                    try:
                        os.remove(wav_path)
                    except OSError:
                        pass

    def run(
        self,
        stage_callback: Optional[Callable[[str, int, str], None]] = None,
    ) -> dict:
        """执行流水线。

        Args:
            stage_callback: 阶段回调 (stage_name: str, progress: 0-100, message: str)

        Returns:
            dict: {"video": "输出视频路径", "srt": "输出SRT路径"}

        Raises:
            FileNotFoundError: 视频文件不存在
            ValueError: 视频格式或 ASR 后端不支持
            RuntimeError: 流水线各阶段执行失败
        """
        if stage_callback is None:
            stage_callback = lambda s, p, m: None

        try:
            # ================================================================
            # Stage 1: 提取音频
            # ================================================================
            logger.info("Stage 1：开始提取音频")
            stage_callback("extract", 0, "开始提取音频...")

            temp_audio = self._temp_audio_path
            if os.path.exists(temp_audio):
                os.remove(temp_audio)

            extract_result = extract_audio(
                video_path=self.video_path,
                audio_format=self.temp_audio_format,
                bitrate="128k",
                output_path=temp_audio,
            )

            if not extract_result["success"]:
                raise RuntimeError(extract_result["message"])

            logger.info("Stage 1：音频提取完成")
            stage_callback("extract", 100, "音频提取完成")

            # ================================================================
            # Stage 2: 音频预处理（V2.0）
            # ================================================================
            audio_for_asr = temp_audio
            need_preprocess = any([
                self.denoise, self.normalize, self.split_silence,
            ])

            if need_preprocess:
                logger.info(f"Stage 2：开始预处理音频（denoise={self.denoise}, normalize={self.normalize}, split_silence={self.split_silence}）")
                stage_callback("preprocess", 0, "开始预处理音频...")
                from src.modules.audio_preprocess import preprocess_audio

                preprocessed_path = self._preprocessed_audio_path
                preprocess_audio(
                    input_path=temp_audio,
                    output_path=preprocessed_path,
                    denoise=self.denoise,
                    highpass=self.highpass,
                    lowpass=self.lowpass,
                    normalize=self.normalize,
                    split_silence=self.split_silence,
                )
                audio_for_asr = preprocessed_path
                logger.info("Stage 2：音频预处理完成")
                stage_callback("preprocess", 100, "音频预处理完成")
            else:
                logger.info("Stage 2：无需预处理，跳过")
                stage_callback("preprocess", 100, "无需预处理，跳过")

            # ================================================================
            # Stage 3: ASR 识别
            # ================================================================
            logger.info(f"Stage 3：开始语音识别（后端={self.asr_backend}）")
            stage_callback("asr", 0, "开始语音识别...")

            def _asr_callback(progress: int, message: str) -> None:
                stage_callback("asr", progress, message)

            # V2.0: 传递 Whisper 解码参数到 ASR kwargs
            asr_kwargs = dict(self.asr_kwargs)
            if self.asr_backend == "whisper-python":
                asr_kwargs.setdefault("beam_size", self.beam_size)
                asr_kwargs.setdefault("temperature", self.temperature)
                asr_kwargs.setdefault("vad_filter", self.vad_filter)
                asr_kwargs.setdefault("compute_type", self.compute_type)

            manager = ASRManager(
                audio_for_asr,
                backend=self.asr_backend,
                **asr_kwargs,
            )
            asr_data = manager.run(callback=_asr_callback)

            logger.info("Stage 3：语音识别完成")
            stage_callback("asr", 100, "语音识别完成")

            # ================================================================
            # Stage 4: 生成 SRT 字幕
            # ================================================================
            stage_callback("srt", 0, "正在生成字幕文件...")

            srt_path = self._output_srt_path
            asr_data.save(srt_path)

            logger.info("Stage 4：字幕文件生成完成")
            stage_callback("srt", 100, "字幕文件生成完成")

            # ================================================================
            # Stage 5 (可选): 翻译字幕
            # ================================================================
            if self.target_language:
                if self.target_language == "简体中文":
                    # 判断源语言是否为中文
                    source_is_chinese = False
                    if asr_data.language:
                        source_is_chinese = asr_data.language.startswith("zh")
                    elif self.asr_kwargs.get("language"):
                        source_is_chinese = self.asr_kwargs["language"].startswith("zh")
                    else:
                        # 回退：通过文本内容检测
                        sample = " ".join(seg.text for seg in asr_data.segments[:10])
                        source_is_chinese = contains_chinese(sample)

                    if source_is_chinese:
                        logger.info("Stage 5：源语言为中文，执行繁转简")
                        stage_callback("translate", 0, "正在转换简体中文...")
                        convert_srt_to_simplified(srt_path, srt_path)
                        stage_callback("translate", 100, "繁转简完成")
                        logger.info("Stage 5：繁转简完成")
                    else:
                        logger.info("Stage 5：源语言为非中文，调用翻译引擎翻译为简体中文")
                        stage_callback("translate", 0, "正在翻译为简体中文...")
                        lang = TargetLanguage.from_label("简体中文")
                        translator = BingTranslator(target_language=lang)
                        translator.translate_srt(srt_path, srt_path, bilingual=self.bilingual)
                        translator.stop()
                        logger.info("Stage 5：翻译为简体中文完成")
                        stage_callback("translate", 100, "翻译为简体中文完成")
                else:
                    logger.info(f"Stage 5：开始翻译为{self.target_language}")
                    stage_callback("translate", 0, f"开始翻译为{self.target_language}...")

                    lang = TargetLanguage.from_label(self.target_language)
                    translator = BingTranslator(target_language=lang)
                    translator.translate_srt(srt_path, srt_path, bilingual=self.bilingual)
                    translator.stop()

                    logger.info(f"Stage 5：翻译为{self.target_language}完成")
                    stage_callback("translate", 100, f"翻译为{self.target_language}完成")

            # ================================================================
            # Stage 6: 嵌入字幕
            # ================================================================
            logger.info("Stage 6：开始嵌入字幕")
            stage_callback("embed", 0, "开始嵌入字幕...")

            style_kwargs = {}
            valid_keys = {"font_name", "font_size", "font_color", "font_outline", "position"}
            for key in valid_keys:
                if key in self.subtitle_style:
                    style_kwargs[key] = self.subtitle_style[key]

            adder = SubtitleAdder(
                video_path=self.video_path,
                subtitle_path=srt_path,
                mode=self.subtitle_mode,
                output_path=self._output_video_path,
                nvenc_preset=self.nvenc_preset,
                wrap_style=self.wrap_style,
                **style_kwargs,
            )
            embed_result = adder.run()

            if not embed_result["success"]:
                raise RuntimeError(embed_result["message"])

            logger.info("Stage 6：字幕嵌入完成")
            stage_callback("embed", 100, "字幕嵌入完成")

            return {
                "video": embed_result["output_path"],
                "srt": srt_path,
            }

        except Exception as e:
            logger.warning(f"流水线执行异常：{e}", exc_info=True)
            raise
        finally:
            # 清理临时文件
            logger.debug("清理临时文件")
            self._cleanup_temp()
