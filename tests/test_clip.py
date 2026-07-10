"""测试视频截取模块。"""
import os
import pytest
from src.modules.clip import run as clip_run, get_duration

class TestClip:
    def test_get_duration(self, test_video_path):
        duration = get_duration(str(test_video_path))
        assert duration == pytest.approx(3.0, abs=0.5)
    def test_clip_precise(self, test_video_path, tmp_dir):
        output = tmp_dir / "clip_precise.mp4"
        result = clip_run(video_path=str(test_video_path), start_time=0, end_time=1, output_path=str(output))
        assert result["success"]
        clipped_duration = get_duration(result["output_path"])
        assert clipped_duration == pytest.approx(1.0, abs=0.3)
    def test_clip_lossless(self, test_video_path, tmp_dir):
        output = tmp_dir / "clip_lossless.mp4"
        result = clip_run(video_path=str(test_video_path), start_time=0, end_time=2, lossless=True, output_path=str(output))
        assert result["success"]
    def test_clip_full(self, test_video_path, tmp_dir):
        output = tmp_dir / "clip_full.mp4"
        result = clip_run(video_path=str(test_video_path), start_time=0, end_time=3, output_path=str(output))
        assert result["success"]
