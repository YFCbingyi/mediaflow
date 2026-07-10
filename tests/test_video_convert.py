"""测试视频格式转换模块。"""
import os
import pytest
from src.modules.video_convert import run as convert_run, get_presets

class TestVideoConvert:
    def test_convert_mp4_to_mkv(self, test_video_path, tmp_dir):
        output = tmp_dir / "converted.mkv"
        result = convert_run(video_path=str(test_video_path), target_format="mkv", output_path=str(output))
        assert result["success"]
    def test_convert_mp4_to_avi(self, test_video_path, tmp_dir):
        output = tmp_dir / "converted.avi"
        result = convert_run(video_path=str(test_video_path), target_format="avi", output_path=str(output))
        assert result["success"]
    def test_convert_with_preset(self, test_video_path, tmp_dir):
        output = tmp_dir / "preset.mp4"
        result = convert_run(video_path=str(test_video_path), target_format="mp4", preset="hd", output_path=str(output))
        assert result["success"]
    def test_convert_with_custom_resolution(self, test_video_path, tmp_dir):
        output = tmp_dir / "resized.mp4"
        result = convert_run(video_path=str(test_video_path), target_format="mp4", resolution="160x120", output_path=str(output))
        assert result["success"]
    def test_get_presets(self):
        presets = get_presets()
        assert "short_video" in presets and "hd" in presets and "economy" in presets
    def test_unsupported_format(self, test_video_path, tmp_dir):
        output = tmp_dir / "bad.wmv"
        result = convert_run(video_path=str(test_video_path), target_format="wmv", output_path=str(output))
        assert not result["success"]
