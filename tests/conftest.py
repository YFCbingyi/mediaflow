"""测试夹具：生成测试用的视频/音频文件。

所有 fixture 使用 session 作用域，每个测试会话只生成一次。
生成的测试文件在测试完成后自动清理。
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Generator

import pytest

from src.core.ffmpeg_base import get_ffmpeg_path, get_ffprobe_path


def _ensure_ffmpeg() -> str:
    """确保 FFmpeg 可用，返回路径。"""
    try:
        return get_ffmpeg_path()
    except Exception as e:
        pytest.skip(f"FFmpeg 不可用，跳过测试：{e}")


def _ensure_ffprobe() -> str:
    """确保 FFprobe 可用，返回路径。"""
    try:
        return get_ffprobe_path()
    except Exception as e:
        pytest.skip(f"FFprobe 不可用，跳过测试：{e}")


@pytest.fixture(scope="session")
def tmp_dir() -> Generator[Path, None, None]:
    """全局临时目录，用于存放测试生成的文件。"""
    tmp = Path(tempfile.mkdtemp(prefix="mediaflow_test_"))
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def test_video_path(tmp_dir: Path) -> Path:
    """生成一个 3 秒的测试视频（含音频轨），返回路径。"""
    ffmpeg = _ensure_ffmpeg()
    output = tmp_dir / "test_input.mp4"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        "-shortest",
        str(output),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   timeout=30, check=True)
    assert output.exists(), "测试视频生成失败"
    return output


@pytest.fixture(scope="session")
def test_video_no_audio(tmp_dir: Path) -> Path:
    """生成一个 3 秒的无音频测试视频。"""
    ffmpeg = _ensure_ffmpeg()
    output = tmp_dir / "test_input_no_audio.mp4"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-an",
        str(output),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   timeout=30, check=True)
    assert output.exists(), "无音频测试视频生成失败"
    return output


@pytest.fixture(scope="session")
def test_audio_path(tmp_dir: Path) -> Path:
    """生成一个 3 秒的测试音频文件。"""
    ffmpeg = _ensure_ffmpeg()
    output = tmp_dir / "test_input.mp3"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:a", "libmp3lame",
        "-b:a", "128k",
        str(output),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   timeout=30, check=True)
    assert output.exists(), "测试音频生成失败"
    return output


@pytest.fixture(scope="session")
def test_srt_path(tmp_dir: Path) -> Path:
    """生成一个简单的测试 SRT 字幕文件。"""
    output = tmp_dir / "test_subtitle.srt"
    content = """1
00:00:00,000 --> 00:00:01,000
你好世界

2
00:00:01,000 --> 00:00:02,000
Hello World

3
00:00:02,000 --> 00:00:03,000
测试字幕三
"""
    output.write_text(content, encoding="utf-8")
    return output


@pytest.fixture(scope="session")
def test_srt_en_path(tmp_dir: Path) -> Path:
    """生成一个纯英文的测试 SRT 字幕文件。"""
    output = tmp_dir / "test_subtitle_en.srt"
    content = """1
00:00:00,000 --> 00:00:01,000
This is the first line

2
00:00:01,000 --> 00:00:02,000
This is the second line

3
00:00:02,000 --> 00:00:03,000
This is the third line
"""
    output.write_text(content, encoding="utf-8")
    return output


@pytest.fixture(scope="session")
def test_srt_traditional_path(tmp_dir: Path) -> Path:
    """生成一个繁体中文的测试 SRT 字幕文件。"""
    output = tmp_dir / "test_subtitle_traditional.srt"
    content = """1
00:00:00,000 --> 00:00:01,000
歡迎使用 MediaFlow

2
00:00:01,000 --> 00:00:02,000
這是一個測試字幕

3
00:00:02,000 --> 00:00:03,000
繁體中文轉簡體中文
"""
    output.write_text(content, encoding="utf-8")
    return output
