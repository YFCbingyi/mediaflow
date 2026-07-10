"""测试歌词嵌入模块。"""
import os
from pathlib import Path
import pytest
from src.modules.lyric import run as lyric_run

def _create_lrc(tmp_dir):
    path = tmp_dir / "test_lyric.lrc"
    path.write_text("[ti:测试歌曲]\n[ar:测试歌手]\n[00:00.00]第一句歌词\n[00:01.00]第二句歌词\n[00:02.00]第三句歌词\n", encoding="utf-8")
    return str(path)

class TestLyric:
    def test_lyric_metadata(self, test_audio_path, tmp_dir):
        lrc_path = _create_lrc(tmp_dir)
        output = tmp_dir / "lyric_metadata.mp3"
        result = lyric_run(audio_path=str(test_audio_path), lrc_path=lrc_path, mode="metadata", output_path=str(output))
        assert result["success"]
