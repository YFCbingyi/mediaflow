"""测试 CLI 命令行接口。"""
import subprocess, sys
from pathlib import Path
import pytest

BASE_DIR = str(Path(__file__).parent.parent)

class TestCLIBasics:
    def test_help(self):
        result = subprocess.run([sys.executable, "-m", "src.cli", "--help"], capture_output=True, text=True, timeout=30, cwd=BASE_DIR)
        assert result.returncode == 0
        assert "Usage:" in result.stdout
    def test_commands_listed(self):
        result = subprocess.run([sys.executable, "-m", "src.cli", "--help"], capture_output=True, text=True, timeout=30, cwd=BASE_DIR)
        stdout = result.stdout
        for cmd in ["subtitle", "clip", "extract", "video-convert", "to-gif", "video-merge", "audio-convert", "merge", "lyric", "asr", "auto-subtitle", "translate", "webui"]:
            assert cmd in stdout, f"CLI 帮助中缺少命令：{cmd}"

class TestCLICommands:
    def _run_help(self, command):
        return subprocess.run([sys.executable, "-m", "src.cli", command, "--help"], capture_output=True, text=True, timeout=30, cwd=BASE_DIR)
    def test_subtitle_help(self): assert self._run_help("subtitle").returncode == 0
    def test_clip_help(self):
        r = self._run_help("clip")
        assert r.returncode == 0
        assert "start" in r.stdout.lower()
    def test_extract_help(self): assert self._run_help("extract").returncode == 0
    def test_video_convert_help(self):
        r = self._run_help("video-convert")
        assert r.returncode == 0
        assert "target-format" in r.stdout or "-t" in r.stdout
    def test_to_gif_help(self):
        r = self._run_help("to-gif")
        assert r.returncode == 0
        assert "fps" in r.stdout.lower()
    def test_merge_help(self): assert self._run_help("merge").returncode == 0
    def test_translate_help(self):
        r = self._run_help("translate")
        assert r.returncode == 0
        assert "target" in r.stdout or "简体中文" in r.stdout
    def test_lyric_help(self): assert self._run_help("lyric").returncode == 0
    def test_auto_subtitle_help(self): assert self._run_help("auto-subtitle").returncode == 0
