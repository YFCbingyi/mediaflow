"""测试视频转 GIF 模块。"""
import os
from pathlib import Path
import pytest
from src.modules.video_to_gif import run as gif_run

class TestToGif:
    def test_gif_default(self, test_video_path, tmp_dir):
        output = tmp_dir / "output.gif"
        result = gif_run(video_path=str(test_video_path), output_path=str(output))
        assert result["success"], f"GIF 转换失败：{result.get('message')}"
        assert os.path.exists(result["output_path"])
        assert result["output_path"].endswith(".gif")
    def test_gif_with_trim(self, test_video_path, tmp_dir):
        output = tmp_dir / "trimmed.gif"
        result = gif_run(video_path=str(test_video_path), start_time=0, duration=1, output_path=str(output))
        assert result["success"], f"裁剪 GIF 失败：{result.get('message')}"
    def test_gif_no_palette(self, test_video_path, tmp_dir):
        output = tmp_dir / "fast.gif"
        result = gif_run(video_path=str(test_video_path), use_palette=False, output_path=str(output))
        assert result["success"], f"快速 GIF 失败：{result.get('message')}"
    def test_gif_custom_fps(self, test_video_path, tmp_dir):
        output = tmp_dir / "high_fps.gif"
        result = gif_run(video_path=str(test_video_path), fps=20, output_path=str(output))
        assert result["success"], f"自定义帧率 GIF 失败：{result.get('message')}"
    def test_gif_loop_once(self, test_video_path, tmp_dir):
        output = tmp_dir / "no_loop.gif"
        result = gif_run(video_path=str(test_video_path), loop=-1, output_path=str(output))
        assert result["success"], f"不循环 GIF 失败：{result.get('message')}"
