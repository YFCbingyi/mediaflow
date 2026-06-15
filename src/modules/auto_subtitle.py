"""自动字幕流水线模块。

串联 提取音频 → ASR 识别 → 生成 SRT → 嵌入视频 完整流程。
"""

import os
from pathlib import Path
from typing import Callable, Optional

from src.modules.extract_audio import run as extract_audio
from src.modules.asr import ASRManager
from src.modules.subtitle import SubtitleAdder
from src.utils.file_helper import validate_file_exists, get_file_format
from src.utils.config import config


class AutoSubtitlePipeline:
    """自动字幕流水线，串联 提取音频 → ASR 识别 → 生成 SRT → 嵌入字幕 四个步骤。

    Args:
        video_path: 视频文件路径
        asr_backend: ASR 后端名称（bcut/jianying/whisper-cpp/whisper-python）
        asr_kwargs: ASR 后端参数字典（language, model, device, whisper_path, need_word_time_stamp 等）
        subtitle_style: 字幕样式参数字典（font_size, font_color, ...）
        keep_temp: 是否保留中间临时文件
        output_dir: 输出目录，None 时使用视频所在目录
    """

    STAGES = [
        ("extract", "正在提取音频"),
        ("asr", "正在语音识别"),
        ("srt", "正在生成字幕"),
        ("embed", "正在嵌入字幕"),
    ]

    def __init__(
        self,
        video_path: str,
        asr_backend: str = "bcut",
        asr_kwargs: Optional[dict] = None,
        subtitle_style: Optional[dict] = None,
        keep_temp: bool = False,
        output_dir: Optional[str] = None,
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

        self.video_path = video_path
        self.asr_backend = asr_backend
        self.asr_kwargs = asr_kwargs or {}
        self.subtitle_style = subtitle_style or {}
        self.keep_temp = keep_temp
        self.output_dir = output_dir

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
            # Stage 4: 嵌入字幕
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
                mode="hard",
                output_path=self._output_video_path,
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
