"""测试文件辅助工具模块。"""
import os
import pytest
from src.utils.file_helper import ensure_output_dir, get_file_format, get_output_path, validate_file_exists

class TestFileHelper:
    def test_get_file_format(self, tmp_path):
        filepath = tmp_path / "test.mp4"
        filepath.write_text("dummy")
        assert get_file_format(str(filepath)) == "mp4"
    def test_get_file_format_no_ext(self, tmp_path):
        filepath = tmp_path / "test"
        filepath.write_text("dummy")
        assert get_file_format(str(filepath)) == ""
    def test_validate_file_exists(self, test_video_path):
        validate_file_exists(str(test_video_path))
    def test_validate_file_exists_not_found(self):
        with pytest.raises(FileNotFoundError):
            validate_file_exists("/path/to/nonexistent/file.mp4")
    def test_get_output_path(self, tmp_path):
        source = tmp_path / "video.mp4"
        source.write_text("dummy")
        output = get_output_path(str(source), "gif")
        assert output.endswith(".gif") and "video" in output
    def test_get_output_path_custom_dir(self, tmp_path):
        source = tmp_path / "video.mp4"
        source.write_text("dummy")
        out_dir = tmp_path / "outputs"
        output = get_output_path(str(source), "mkv", str(out_dir))
        assert output.startswith(str(out_dir))
    def test_ensure_output_dir(self, tmp_path):
        source = tmp_path / "subdir" / "video.mp4"
        source.parent.mkdir(parents=True)
        source.write_text("dummy")
        out_dir = tmp_path / "new_output"
        ensure_output_dir(str(source), str(out_dir))
        assert out_dir.exists()
