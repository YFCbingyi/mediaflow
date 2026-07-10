"""测试音频格式转换模块。"""
import os
import pytest
from src.modules.audio_convert import AudioConverter


class TestAudioConvert:
    """音频格式转换测试。"""

    def test_convert_mp3_to_wav(self, test_audio_path, tmp_dir):
        output = tmp_dir / "converted.wav"
        converter = AudioConverter()
        result = converter.run(
            audio_path=str(test_audio_path),
            target_format="wav",
            output_path=str(output),
        )
        assert result["success"], f"转换失败：{result.get('message')}"
        assert os.path.exists(result["output_path"])

    def test_convert_mp3_to_flac(self, test_audio_path, tmp_dir):
        output = tmp_dir / "converted.flac"
        converter = AudioConverter()
        result = converter.run(
            audio_path=str(test_audio_path),
            target_format="flac",
            output_path=str(output),
        )
        assert result["success"], f"FLAC 转换失败：{result.get('message')}"

    def test_convert_with_params(self, test_audio_path, tmp_dir):
        output = tmp_dir / "custom.wav"
        converter = AudioConverter()
        result = converter.run(
            audio_path=str(test_audio_path),
            target_format="wav",
            sample_rate=22050,
            channels=1,
            output_path=str(output),
        )
        assert result["success"], f"自定义参数转换失败：{result.get('message')}"

    def test_invalid_format(self, test_audio_path, tmp_dir):
        output = tmp_dir / "bad.xyz"
        converter = AudioConverter()
        with pytest.raises(ValueError, match="不支持的目标音频格式"):
            converter.run(
                audio_path=str(test_audio_path),
                target_format="xyz",
                output_path=str(output),
            )
