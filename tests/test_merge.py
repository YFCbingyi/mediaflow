"""测试音视频合成与视频合并模块。"""
import os
import pytest
from src.modules.audio_merge import run as merge_run
from src.modules.video_merge import run as video_merge_run

class TestAudioMerge:
    def test_merge_audio_video(self, test_video_path, test_audio_path, tmp_dir):
        output = tmp_dir / "merged.mp4"
        result = merge_run(video_path=str(test_video_path), audio_path=str(test_audio_path), output_path=str(output))
        assert result["success"]
    def test_merge_with_offset(self, test_video_path, test_audio_path, tmp_dir):
        output = tmp_dir / "offset_merged.mp4"
        result = merge_run(video_path=str(test_video_path), audio_path=str(test_audio_path), offset=0.5, output_path=str(output))
        assert result["success"]
    def test_merge_mute_original(self, test_video_path, test_audio_path, tmp_dir):
        output = tmp_dir / "mute_merged.mp4"
        result = merge_run(video_path=str(test_video_path), audio_path=str(test_audio_path), mute_original=True, output_path=str(output))
        assert result["success"]

class TestVideoMerge:
    def test_merge_two_videos(self, test_video_path, tmp_dir):
        output = tmp_dir / "video_merged.mp4"
        result = video_merge_run(file_list=[str(test_video_path), str(test_video_path)], output_path=str(output))
        assert result["success"]
    def test_merge_less_than_two(self, test_video_path, tmp_dir):
        output = tmp_dir / "single.mp4"
        result = video_merge_run(file_list=[str(test_video_path)], output_path=str(output))
        assert not result["success"]
