"""测试 FFmpeg 基础模块。"""
import pytest
from src.core.ffmpeg_base import check_ffmpeg, check_ffprobe, check_nvenc_support, get_ffmpeg_path, get_ffprobe_path

class TestFFmpegBase:
    def test_get_ffmpeg_path(self):
        path = get_ffmpeg_path()
        assert path and "ffmpeg" in path.lower()
    def test_get_ffprobe_path(self):
        path = get_ffprobe_path()
        assert path and "ffprobe" in path.lower()
    def test_check_ffmpeg(self): assert check_ffmpeg() is True
    def test_check_ffprobe(self): assert check_ffprobe() is True
    def test_check_nvenc_support(self):
        result = check_nvenc_support()
        assert isinstance(result, bool)
