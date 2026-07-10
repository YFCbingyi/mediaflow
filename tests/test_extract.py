"""测试音频提取模块。"""
import os
import pytest
from src.modules.extract_audio import run as extract_run


class TestExtract:
    """音频提取功能测试。"""

    def test_extract_mp3(self, test_video_path, tmp_dir):
        output = tmp_dir / "extracted.mp3"
        result = extract_run(
            video_path=str(test_video_path),
            audio_format="mp3",
            output_path=str(output),
        )
        assert result["success"], f"音频提取失败：{result.get('message')}"
        assert os.path.exists(result["output_path"]), "输出文件应存在"
        size = os.path.getsize(result["output_path"])
        assert size > 0, "输出文件不应为空"

    def test_extract_wav(self, test_video_path, tmp_dir):
        output = tmp_dir / "extracted.wav"
        result = extract_run(
            video_path=str(test_video_path),
            audio_format="wav",
            output_path=str(output),
        )
        assert result["success"], f"WAV 提取失败：{result.get('message')}"
        assert os.path.exists(result["output_path"])

    def test_extract_no_audio(self, test_video_no_audio, tmp_dir):
        output = tmp_dir / "no_audio.mp3"
        result = extract_run(
            video_path=str(test_video_no_audio),
            audio_format="mp3",
            output_path=str(output),
        )
        assert not result["success"], "无音频视频应返回失败"
