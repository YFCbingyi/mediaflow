"""翻译模块 - 基于必应翻译 API，免费使用，无需 API 密钥。

提供 BingTranslator 类，支持多种语言互译、批量翻译、多线程并行处理。
"""

import atexit
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


# ============================================================
# 语言枚举
# ============================================================

class TargetLanguage(Enum):
    """目标语言枚举（中文名 = 用户友好名，值为 Bing 语言代码）。"""
    # 中文
    SIMPLIFIED_CHINESE = ("简体中文", "zh-Hans")
    TRADITIONAL_CHINESE = ("繁体中文", "zh-Hant")
    # 英语
    ENGLISH = ("英语", "en")
    ENGLISH_US = ("英语(美国)", "en")
    ENGLISH_UK = ("英语(英国)", "en")
    # 亚洲语言
    JAPANESE = ("日本語", "ja")
    KOREAN = ("韩语", "ko")
    CANTONESE = ("粤语", "yue")
    THAI = ("泰语", "th")
    VIETNAMESE = ("越南语", "vi")
    INDONESIAN = ("印尼语", "id")
    MALAY = ("马来语", "ms")
    TAGALOG = ("菲律宾语", "fil")
    # 欧洲语言
    FRENCH = ("法语", "fr")
    GERMAN = ("德语", "de")
    SPANISH = ("西班牙语", "es")
    RUSSIAN = ("俄语", "ru")
    PORTUGUESE = ("葡萄牙语", "pt")
    ITALIAN = ("意大利语", "it")
    DUTCH = ("荷兰语", "nl")
    POLISH = ("波兰语", "pl")
    TURKISH = ("土耳其语", "tr")
    GREEK = ("希腊语", "el")
    CZECH = ("捷克语", "cs")
    SWEDISH = ("瑞典语", "sv")
    DANISH = ("丹麦语", "da")
    FINNISH = ("芬兰语", "fi")
    NORWEGIAN = ("挪威语", "nb")
    HUNGARIAN = ("匈牙利语", "hu")
    ROMANIAN = ("罗马尼亚语", "ro")
    BULGARIAN = ("保加利亚语", "bg")
    UKRAINIAN = ("乌克兰语", "uk")
    # 中东语言
    ARABIC = ("阿拉伯语", "ar")
    HEBREW = ("希伯来语", "he")
    PERSIAN = ("波斯语", "fa")

    def __init__(self, label: str, code: str):
        self.label = label
        self.code = code

    @classmethod
    def from_label(cls, label: str) -> Optional["TargetLanguage"]:
        """根据中文名查找语言枚举。"""
        for lang in cls:
            if lang.label == label:
                return lang
        return None

    @classmethod
    def labels(cls) -> List[str]:
        """返回所有语言的中文名列表。"""
        return [lang.label for lang in cls]


# ============================================================
# 繁转简工具
# ============================================================

def contains_chinese(text: str) -> bool:
    """检测文本是否包含中文字符（CJK 统一表意文字）。

    Args:
        text: 待检测的文本

    Returns:
        是否包含中文字符
    """
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def to_simplified_chinese(text: str) -> str:
    """将繁体中文转换为简体中文。

    Args:
        text: 待转换的文本（含繁体中文）

    Returns:
        转换后的简体中文文本
    """
    try:
        import zhconv
        return zhconv.convert(text, "zh-hans")
    except ImportError:
        logger.warning("zhconv 未安装，无法执行繁转简")
        return text


def convert_srt_to_simplified(input_path: str, output_path: Optional[str] = None) -> str:
    """将 SRT 字幕文件中的繁体中文转换为简体中文。

    Args:
        input_path: 输入 SRT 文件路径
        output_path: 输出 SRT 文件路径，为 None 时覆盖原文件

    Returns:
        输出文件路径
    """
    from pathlib import Path

    inp = Path(input_path)
    out = Path(output_path) if output_path else inp

    content = inp.read_text(encoding="utf-8")
    converted = to_simplified_chinese(content)
    out.write_text(converted, encoding="utf-8")
    logger.info(f"繁转简完成：{input_path} -> {out}")
    return str(out)


# ============================================================
# 字幕数据结构
# ============================================================

@dataclass
class SubtitleProcessData:
    """字幕处理数据。"""
    index: int
    original_text: str
    translated_text: str = ""


# ============================================================
# Bing 翻译器
# ============================================================

class BingTranslator:
    """必应翻译器 - 免费使用，无需 API 密钥。

    Args:
        target_language: 目标语言枚举
        thread_num: 并行线程数
        batch_num: 每批翻译条数
    """

    def __init__(
        self,
        target_language: TargetLanguage,
        thread_num: int = 4,
        batch_num: int = 10,
    ):
        self.target_language = target_language
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.is_running = True
        self.executor: Optional[ThreadPoolExecutor] = None

        self.timeout = 30
        self.session = None
        self.auth_endpoint = "https://edge.microsoft.com/translate/auth"
        self.translate_endpoint = "https://api-edge.cognitive.microsofttranslator.com/translate"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
        }

        logger.info(f"初始化 BingTranslator：目标语言={target_language.label}，线程数={thread_num}")
        self._init_session()
        self._init_thread_pool()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _init_session(self):
        """初始化会话，获取必要 token。"""
        import requests  # noqa: F811
        self.session = requests.Session()
        try:
            response = self.session.get(self.auth_endpoint, timeout=self.timeout)
            response.raise_for_status()
            self.auth_token = response.text
            self.headers["authorization"] = f"Bearer {self.auth_token}"
        except Exception as e:
            raise RuntimeError(f"必应翻译初始化失败: {e}")

    def _init_thread_pool(self):
        """初始化线程池。"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    # ------------------------------------------------------------------
    # 翻译核心
    # ------------------------------------------------------------------

    def _translate_chunk(self, subtitle_chunk: List[SubtitleProcessData]) -> List[SubtitleProcessData]:
        """翻译一个字幕块。"""
        import requests
        target_lang = self.target_language.code
        texts = [{"Text": data.original_text[:5000]} for data in subtitle_chunk]

        if not texts:
            return subtitle_chunk

        logger.debug(f"翻译块大小：{len(texts)} 条")

        try:
            params = {
                "to": target_lang,
                "api-version": "3.0",
                "includeSentenceLength": "true",
            }
            response = self.session.post(
                self.translate_endpoint,
                params=params,
                headers=self.headers,
                json=texts,
                timeout=self.timeout,
            )
            response.raise_for_status()
            translations = response.json()

            for i, translation in enumerate(translations):
                subtitle_chunk[i].translated_text = translation["translations"][0]["text"]

        except Exception as e:
            resp = locals().get("response")
            if "token" in str(e).lower() or (
                resp is not None and resp.status_code in (401, 403)
            ):
                try:
                    self._init_session()
                except Exception:
                    pass

        return subtitle_chunk

    def _split_chunks(self, data_list: List[SubtitleProcessData]) -> List[List[SubtitleProcessData]]:
        """将数据分割成块。"""
        return [data_list[i:i + self.batch_num] for i in range(0, len(data_list), self.batch_num)]

    def _parallel_translate(self, chunks: List[List[SubtitleProcessData]]) -> List[SubtitleProcessData]:
        """并行翻译所有块。"""
        if not self.executor:
            self._init_thread_pool()

        future_to_chunk = {}
        translated_list = []
        failed_count = 0
        total_segments = sum(len(c) for c in chunks)

        for chunk in chunks:
            future = self.executor.submit(self._translate_chunk, chunk)
            future_to_chunk[future] = chunk

        for future in as_completed(future_to_chunk):
            if not self.is_running:
                break
            try:
                result = future.result()
                translated_list.extend(result)
            except Exception:
                failed_count += len(future_to_chunk[future])
                translated_list.extend(future_to_chunk[future])

        if failed_count > 0 and total_segments > 0:
            fail_rate = failed_count / total_segments
            if fail_rate >= 0.5:
                raise RuntimeError(
                    f"翻译失败率过高: {failed_count}/{total_segments} ({fail_rate:.0%})"
                )

        return translated_list

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def translate(self, texts: List[str]) -> List[str]:
        """翻译文本列表。

        Args:
            texts: 待翻译文本列表

        Returns:
            翻译后的文本列表
        """
        logger.info(f"开始翻译 {len(texts)} 条文本")
        data_list = [
            SubtitleProcessData(index=i, original_text=text)
            for i, text in enumerate(texts, 1)
        ]
        chunks = self._split_chunks(data_list)
        translated = self._parallel_translate(chunks)
        translated.sort(key=lambda x: x.index)
        logger.info(f"翻译完成，共 {len(translated)} 条")
        return [data.translated_text for data in translated]

    def translate_srt(self, input_path: str, output_path: str, bilingual: bool = True) -> None:
        """翻译 SRT 字幕文件。

        双语格式（bilingual=True）：
            1
            00:00:01,000 --> 00:00:04,000
            原文
            译文

        单语格式（bilingual=False）：
            1
            00:00:01,000 --> 00:00:04,000
            译文

        Args:
            input_path: 输入 SRT 文件路径
            output_path: 输出 SRT 文件路径
            bilingual: 是否输出双语字幕，默认 True
        """
        import re
        import json

        logger.info(f"开始翻译 SRT 文件：{input_path} -> {output_path}")

        path = Path(input_path)
        content = path.read_text(encoding="utf-8")

        # 解析 SRT
        srt_pattern = re.compile(
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})\s-->\s"
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})"
        )
        blocks = re.split(r"\n\s*\n", content.strip())

        texts_to_translate = []
        parsed_blocks = []

        for block in blocks:
            lines = block.splitlines()
            if len(lines) < 3:
                continue
            m = srt_pattern.match(lines[1])
            if not m:
                continue
            # 时间戳之后的行是字幕文本
            text = "\n".join(lines[2:])
            texts_to_translate.append(text)
            parsed_blocks.append((lines[0], lines[1], text))

        # 翻译
        translations = self.translate(texts_to_translate)

        # 组装 SRT
        out_lines = []
        for i, (idx, ts, original) in enumerate(parsed_blocks):
            translated = translations[i] if i < len(translations) else ""
            if bilingual:
                out_lines.append(f"{idx}\n{ts}\n{original}\n{translated}\n")
            else:
                out_lines.append(f"{idx}\n{ts}\n{translated}\n")

        Path(output_path).write_text("\n".join(out_lines), encoding="utf-8")

    def stop(self):
        """停止翻译器。"""
        if not self.is_running:
            return
        logger.debug("停止翻译器")
        self.is_running = False
        if self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self.executor = None
