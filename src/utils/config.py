"""全局配置模块。

使用 dataclass 管理 MediaFlow 全局参数，包括：
- 默认输出目录配置
- 日志级别配置
- 支持的文件格式白名单
"""

import logging
from dataclasses import dataclass, field
from typing import ClassVar

logger = logging.getLogger(__name__)


@dataclass
class MediaFlowConfig:
    """MediaFlow 全局配置类。

    管理所有全局默认参数，各功能模块通过此配置获取默认值。
    配置项支持通过环境变量覆盖（预留扩展点）。
    """

    # ============================================================
    # 输出目录配置
    # ============================================================
    # 默认输出目录名称，在原文件同级目录下创建
    default_output_dir_name: str = "output"

    # ============================================================
    # 日志级别配置
    # ============================================================
    # 可选值：DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_level: str = "INFO"

    # ============================================================
    # 视频格式白名单
    # ============================================================
    # 所有支持的视频文件扩展名（不含前导点）
    video_formats: set = field(default_factory=lambda: {
        "mp4", "mkv", "mov", "avi", "flv", "wmv", "webm",
        "m4v", "mpg", "mpeg", "ts", "3gp",
    })

    # ============================================================
    # 音频格式白名单
    # ============================================================
    # 所有支持的音频文件扩展名（不含前导点）
    audio_formats: set = field(default_factory=lambda: {
        "mp3", "wav", "flac", "aac", "m4a", "ogg", "wma",
        "opus", "ac3",
    })

    # ============================================================
    # 字幕格式白名单
    # ============================================================
    # 所有支持的字幕文件扩展名（不含前导点）
    subtitle_formats: set = field(default_factory=lambda: {
        "srt", "ass", "ssa", "lrc",
    })

    # ============================================================
    # 媒体格式全集（用于快速查找）
    # ============================================================
    # 所有支持的媒体格式合集
    all_formats: ClassVar[set] = set()

    # 视频格式元组（用于类型判断）
    video_formats_tuple: ClassVar[tuple] = ()
    audio_formats_tuple: ClassVar[tuple] = ()
    subtitle_formats_tuple: ClassVar[tuple] = ()

    def __post_init__(self):
        """初始化后将实例格式集合同步到类变量。"""
        type(self).video_formats_tuple = tuple(sorted(self.video_formats))
        type(self).audio_formats_tuple = tuple(sorted(self.audio_formats))
        type(self).subtitle_formats_tuple = tuple(sorted(self.subtitle_formats))
        type(self).all_formats = (
            self.video_formats | self.audio_formats | self.subtitle_formats
        )

    def is_video_format(self, ext: str) -> bool:
        """判断扩展名是否为视频格式。

        Args:
            ext: 文件扩展名（不含前导点，小写）

        Returns:
            是否为视频格式
        """
        return ext.lower() in self.video_formats

    def is_audio_format(self, ext: str) -> bool:
        """判断扩展名是否为音频格式。

        Args:
            ext: 文件扩展名（不含前导点，小写）

        Returns:
            是否为音频格式
        """
        return ext.lower() in self.audio_formats

    def is_subtitle_format(self, ext: str) -> bool:
        """判断扩展名是否为字幕格式。

        Args:
            ext: 文件扩展名（不含前导点，小写）

        Returns:
            是否为字幕格式
        """
        return ext.lower() in self.subtitle_formats

    def is_supported_format(self, ext: str) -> bool:
        """判断扩展名是否为支持的媒体格式。

        Args:
            ext: 文件扩展名（不含前导点，小写）

        Returns:
            是否为支持的格式
        """
        return ext.lower() in self.all_formats


# 全局单例配置实例
config = MediaFlowConfig()
