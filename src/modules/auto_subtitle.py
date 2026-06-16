"""自动字幕流水线模块。

串联 提取音频 → ASR 识别 → 生成 SRT → [可选翻译] → 嵌入视频 完整流程。
"""

import os
from pathlib import Path
from typing import Callable, Optional

from src.modules.extract_audio import run as extract_audio
from src.modules.asr import ASRManager
from src.modules.subtitle import SubtitleAdder
from src.modules.translator import BingTranslator, TargetLanguage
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
    """

    STAGES_BASE = [
        ("extract", "正在提取音频"),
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
    ):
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
    def _temp_wav_path(self) -> str:
        """临时 WAV 音频文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}_temp.wav")

    @property
    def _output_srt_path(self) -> str:
        """输出 SRT 字幕文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}.srt")

    @property
    def _output_video_path(self) -> str:
        """输出视频文件路径。"""
        return os.path.join(self._out_dir, f"{self.video_stem}_subtitled.mp4")

    def _cleanup_temp(self):
        """清理临时 WAV 文件。"""
        if not self.keep_temp:
            wav_path = self._temp_wav_path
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
            stage_callback("extract", 0, "开始提取音频...")

            temp_wav = self._temp_wav_path
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

            extract_result = extract_audio(
                video_path=self.video_path,
                audio_format="wav",
                output_path=temp_wav,
            )

            if not extract_result["success"]:
                raise RuntimeError(extract_result["message"])

            stage_callback("extract", 100, "音频提取完成")

            # ================================================================
            # Stage 2: ASR 识别
            # ================================================================
            stage_callback("asr", 0, "开始语音识别...")

            def _asr_callback(progress: int, message: str) -> None:
                stage_callback("asr", progress, message)

            manager = ASRManager(
                temp_wav,
                backend=self.asr_backend,
                **self.asr_kwargs,
            )
            asr_data = manager.run(callback=_asr_callback)

            stage_callback("asr", 100, "语音识别完成")

            # ================================================================
            # Stage 3: 生成 SRT 字幕
            # ================================================================
            stage_callback("srt", 0, "正在生成字幕文件...")

            srt_path = self._output_srt_path
            asr_data.save(srt_path)

            stage_callback("srt", 100, "字幕文件生成完成")

            # ================================================================
            # Stage 4 (可选): 翻译字幕
            # ================================================================
            if self.target_language:
                stage_callback("translate", 0, f"开始翻译为{self.target_language}...")

                lang = TargetLanguage.from_label(self.target_language)
                translator = BingTranslator(target_language=lang)
                translator.translate_srt(srt_path, srt_path)
                translator.stop()

                stage_callback("translate", 100, f"翻译为{self.target_language}完成")

            # ================================================================
            # Stage 5 (原 Stage 4): 嵌入字幕
            # ================================================================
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
                **style_kwargs,
            )
            embed_result = adder.run()

            if not embed_result["success"]:
                raise RuntimeError(embed_result["message"])

            stage_callback("embed", 100, "字幕嵌入完成")

            return {
                "video": embed_result["output_path"],
                "srt": srt_path,
            }

        finally:
            # 清理临时文件
            self._cleanup_temp()
