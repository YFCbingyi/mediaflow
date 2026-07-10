"""测试字幕添加模块。"""
import os
import pytest
from src.modules.subtitle import SubtitleAdder

class TestSubtitle:
    def test_init_soft(self, test_video_path, test_srt_path):
        adder = SubtitleAdder(video_path=str(test_video_path), subtitle_path=str(test_srt_path), mode="soft")
        assert adder is not None
    def test_init_hard(self, test_video_path, test_srt_path):
        adder = SubtitleAdder(video_path=str(test_video_path), subtitle_path=str(test_srt_path), mode="hard")
        assert adder is not None
    def test_run_soft(self, test_video_path, test_srt_path, tmp_dir):
        output = tmp_dir / "sub_soft.mp4"
        adder = SubtitleAdder(video_path=str(test_video_path), subtitle_path=str(test_srt_path), mode="soft", output_path=str(output))
        result = adder.run()
        assert result["success"]
    def test_run_hard(self, test_video_path, test_srt_path, tmp_dir):
        output = tmp_dir / "sub_hard.mp4"
        adder = SubtitleAdder(video_path=str(test_video_path), subtitle_path=str(test_srt_path), mode="hard", output_path=str(output))
        result = adder.run()
        assert result["success"]
