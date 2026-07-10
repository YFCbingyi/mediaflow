"""测试字幕翻译模块。"""
import pytest
from src.modules.translator import TargetLanguage, BingTranslator, contains_chinese, to_simplified_chinese, convert_srt_to_simplified

class TestContainsChinese:
    def test_chinese_text(self): assert contains_chinese("你好世界") is True
    def test_mixed_text(self): assert contains_chinese("Hello 你好") is True
    def test_english_only(self): assert contains_chinese("Hello World") is False
    def test_numbers_and_symbols(self): assert contains_chinese("12345!@#$%") is False
    def test_empty_string(self): assert contains_chinese("") is False

class TestToSimplifiedChinese:
    def test_traditional_to_simplified(self):
        result = to_simplified_chinese("歡迎使用 MediaFlow")
        assert "欢迎" in result
    def test_already_simplified(self):
        text = "你好世界"
        assert to_simplified_chinese(text) == text
    def test_no_chinese(self):
        text = "Hello World"
        assert to_simplified_chinese(text) == text

class TestConvertSrtToSimplified:
    def test_convert_srt_file(self, test_srt_traditional_path, tmp_dir):
        output = tmp_dir / "converted.srt"
        result_path = convert_srt_to_simplified(str(test_srt_traditional_path), str(output))
        content = open(result_path, encoding="utf-8").read()
        assert "欢迎" in content
        assert "繁体中文转简体中文" in content
        assert "繁體中文轉簡體中文" not in content

class TestTargetLanguage:
    def test_from_label_valid(self):
        lang = TargetLanguage.from_label("英语")
        assert lang is not None and lang.code == "en"
    def test_from_label_simplified_chinese(self):
        lang = TargetLanguage.from_label("简体中文")
        assert lang is not None and lang.code == "zh-Hans"
    def test_from_label_invalid(self):
        assert TargetLanguage.from_label("火星语") is None
    def test_labels_list(self):
        labels = TargetLanguage.labels()
        assert "英语" in labels
        assert "日本語" in labels
        assert "简体中文" in labels
        assert "繁体中文" in labels

class TestBingTranslator:
    def test_init(self):
        translator = BingTranslator(target_language=TargetLanguage.ENGLISH)
        assert translator.target_language.code == "en"
        translator.stop()
