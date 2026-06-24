"""音频歌词嵌入模块。

提供 LRC 歌词解析与嵌入功能，支持两种输出模式：
- metadata 模式：将歌词文本写入音频文件的 lyrics 元数据标签
- cover 模式：将歌词生成为静态图片封面嵌入音频
"""

import logging
import os
import re
import subprocess
import tempfile
from typing import Dict, List, Optional

from src.core.ffmpeg_base import get_ffmpeg_path, FFmpegError
from src.utils.file_helper import (
    validate_file_exists,
    get_output_path,
)

logger = logging.getLogger(__name__)

# ============================================================
# LRC 时间标签正则
# ============================================================
# 匹配 [mm:ss.xx] 或 [mm:ss.xxx]
_LRC_TAG_PATTERN = re.compile(r"\[(\d{2}):(\d{2})\.(\d{2,3})\]")

# 匹配 [offset: +/-500] 元数据标签（LRC 文件级全局偏移，单位毫秒）
_LRC_OFFSET_PATTERN = re.compile(
    r"^\[offset:\s*([+-]?\d+)\]$", re.IGNORECASE
)


# ============================================================
# LRC 解析
# ============================================================

def parse_lrc(lrc_path: str) -> List[Dict]:
    """解析 LRC 歌词文件。

    支持标准 LRC 格式：[mm:ss.xx] 和 [mm:ss.xxx] 时间标签。
    支持单行多时间标签，如：[00:01.00][00:05.00]歌词内容。
    支持 LRC 文件级 [offset: +/-N] 全局偏移标签。
    忽略空行、元数据标签（标题/艺术家等）和格式异常行。

    Args:
        lrc_path: LRC 歌词文件路径

    Returns:
        歌词片段列表，每个元素包含：
        - time_ms: 毫秒时间戳
        - text: 歌词文本

    Raises:
        FileNotFoundError: 文件不存在时抛出
        ValueError: LRC 文件格式错误（无有效歌词行）时抛出
    """
    validate_file_exists(lrc_path)

    lyrics: List[Dict] = []
    file_offset_ms: int = 0

    with open(lrc_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 检查 [offset: +/-N] 全局偏移标签
            offset_match = _LRC_OFFSET_PATTERN.match(line)
            if offset_match:
                file_offset_ms = int(offset_match.group(1))
                continue

            # 提取所有时间标签
            tag_matches = list(_LRC_TAG_PATTERN.finditer(line))
            if not tag_matches:
                # 无时间标签的行（如元数据行、空行）直接跳过
                continue

            # 文本内容为最后一个时间标签之后的部分
            text = line[tag_matches[-1].end():].strip()
            if not text:
                # 仅含时间标签但无文本的行（如空标签行）跳过
                continue

            # 为每个时间标签生成一条歌词记录
            for match in tag_matches:
                minutes = int(match.group(1))
                seconds = int(match.group(2))
                millis_str = match.group(3)

                # 处理两位毫秒（如 .50 → 500ms）和三位毫秒（如 .500 → 500ms）
                millis = int(millis_str) * 10 if len(millis_str) == 2 else int(millis_str)

                time_ms = minutes * 60000 + seconds * 1000 + millis + file_offset_ms
                # 避免负时间
                if time_ms < 0:
                    time_ms = 0

                lyrics.append({"time_ms": time_ms, "text": text})

    if not lyrics:
        raise ValueError(
            f"LRC 文件格式错误或无可用的歌词内容：{lrc_path}"
        )

    # 按时间排序
    lyrics.sort(key=lambda x: x["time_ms"])
    logger.debug(f"解析 LRC 文件：{lrc_path}，共 {len(lyrics)} 句")
    return lyrics


# ============================================================
# 内部辅助函数
# ============================================================

def _build_lyrics_text(lyrics: List[Dict]) -> str:
    """将歌词片段列表拼接为纯文本（每行一句）。

    Args:
        lyrics: 歌词片段列表

    Returns:
        拼接后的歌词文本
    """
    return "\n".join(item["text"] for item in lyrics)


def _clamp_offset(offset: float) -> float:
    """将歌词偏移限制在 ±5s 范围内。

    Args:
        offset: 原始偏移值（秒）

    Returns:
        限制后的偏移值（秒）
    """
    return max(-5.0, min(5.0, offset))


def _run_metadata_mode(
    audio_path: str,
    lyrics: List[Dict],
    output_path: str,
) -> Dict:
    """执行 metadata 模式：将歌词文本写入音频文件的 lyrics 元数据标签。

    Args:
        audio_path: 音频文件路径
        lyrics: 歌词片段列表
        output_path: 输出文件路径

    Returns:
        执行结果字典

    Raises:
        FFmpegError: FFmpeg 执行失败时抛出
    """
    ffmpeg_path = get_ffmpeg_path()
    lyrics_text = _build_lyrics_text(lyrics)

    cmd = [
        ffmpeg_path,
        "-y",
        "-i", audio_path,
        "-metadata", f"lyrics={lyrics_text}",
        "-codec", "copy",
        output_path,
    ]

    try:
        proc_result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if proc_result.returncode != 0:
            error_msg = proc_result.stderr.decode("utf-8", errors="replace")[-500:]
            raise FFmpegError(
                f"FFmpeg 写入歌词元数据失败：{error_msg}"
            )
    except subprocess.TimeoutExpired:
        raise FFmpegError("FFmpeg 写入歌词元数据超时")

    return {
        "success": True,
        "output_path": os.path.abspath(output_path),
        "mode": "metadata",
        "lyrics_count": len(lyrics),
        "message": f"成功将 {len(lyrics)} 句歌词写入元数据",
    }


def _run_cover_mode(
    audio_path: str,
    lyrics: List[Dict],
    output_path: str,
    cover_font: str,
    cover_font_size: int,
) -> Dict:
    """执行 cover 模式：将歌词生成为静态图片封面并嵌入音频。

    Args:
        audio_path: 音频文件路径
        lyrics: 歌词片段列表
        output_path: 输出文件路径
        cover_font: 封面字体名称
        cover_font_size: 封面字号

    Returns:
        执行结果字典

    Raises:
        ImportError: 缺少 Pillow 依赖时抛出
        FFmpegError: FFmpeg 执行失败时抛出
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        raise ImportError(
            "使用封面模式需要 Pillow 库，请执行以下命令安装：\n"
            "    pip install Pillow"
        )

    logger.info(f"歌词封面模式：{audio_path} -> {output_path}")
    ffmpeg_path = get_ffmpeg_path()
    lyrics_text = _build_lyrics_text(lyrics)

    # --------------------------------------------------------
    # 生成歌词封面图片
    # --------------------------------------------------------
    img_width, img_height = 800, 800
    bg_color = (255, 255, 255)
    text_color = (0, 0, 0)

    img = Image.new("RGB", (img_width, img_height), bg_color)
    draw = ImageDraw.Draw(img)

    # 尝试加载指定字体，失败时回退到默认字体
    try:
        font = ImageFont.truetype(cover_font, cover_font_size)
    except (IOError, OSError):
        font = ImageFont.load_default()

    # 计算文本布局——逐行居中绘制
    lines = lyrics_text.split("\n")
    line_spacing = cover_font_size + 10
    total_text_height = len(lines) * line_spacing
    start_y = (img_height - total_text_height) // 2

    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (img_width - text_width) // 2
        y = start_y + i * line_spacing
        draw.text((x, y), line, fill=text_color, font=font)

    # 保存临时封面图片
    tmp_cover = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cover_path = tmp_cover.name
    tmp_cover.close()
    img.save(cover_path, format="PNG")

    # --------------------------------------------------------
    # 使用 FFmpeg 嵌入封面图片
    # --------------------------------------------------------
    try:
        ext = os.path.splitext(output_path)[1].lower()

        # MP3 使用 id3v2 版本 3 确保兼容性
        if ext == ".mp3":
            cmd = [
                ffmpeg_path,
                "-y",
                "-i", audio_path,
                "-i", cover_path,
                "-map", "0:a",
                "-map", "1:v",
                "-c", "copy",
                "-id3v2_version", "3",
                "-metadata:s:v", "title=Album cover",
                "-metadata:s:v", "comment=Cover (front)",
                output_path,
            ]
        else:
            cmd = [
                ffmpeg_path,
                "-y",
                "-i", audio_path,
                "-i", cover_path,
                "-map", "0:a",
                "-map", "1:v",
                "-c", "copy",
                "-disposition:v", "attached_pic",
                output_path,
            ]

        proc_result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if proc_result.returncode != 0:
            error_msg = proc_result.stderr.decode("utf-8", errors="replace")[-500:]
            raise FFmpegError(
                f"FFmpeg 嵌入封面图片失败：{error_msg}"
            )
    except subprocess.TimeoutExpired:
        raise FFmpegError("FFmpeg 嵌入封面图片超时")
    finally:
        # 清理临时封面图片
        if os.path.exists(cover_path):
            os.unlink(cover_path)

    return {
        "success": True,
        "output_path": os.path.abspath(output_path),
        "mode": "cover",
        "lyrics_count": len(lyrics),
        "message": f"成功将 {len(lyrics)} 句歌词生成为封面",
    }


# ============================================================
# 公共接口
# ============================================================

def run(
    audio_path: str,
    lrc_path: str,
    mode: str = "metadata",
    offset: float = 0.0,
    output_path: Optional[str] = None,
    cover_font: str = "Microsoft YaHei",
    cover_font_size: int = 48,
) -> Dict:
    """执行单个歌词嵌入任务。

    支持两种输出模式：
    - metadata：将歌词文本写入音频文件的 lyrics 元数据标签
    - cover：将歌词生成为静态图片封面嵌入音频

    Args:
        audio_path: 音频文件路径
        lrc_path: LRC 歌词文件路径
        mode: 输出模式，"metadata" 或 "cover"
        offset: 歌词偏移（秒），范围 ±5s，默认 0
        output_path: 输出路径（可选，默认自动生成）
        cover_font: 封面字体（封面模式使用，默认 "Microsoft YaHei"）
        cover_font_size: 封面字号（封面模式使用，默认 48）

    Returns:
        执行结果字典，包含以下字段：
        - success: 是否成功
        - output_path: 输出文件路径
        - mode: 使用的输出模式
        - lyrics_count: 歌词句数
        - message: 执行消息

    Raises:
        FileNotFoundError: 音频或歌词文件不存在时抛出
        ValueError: 参数校验失败时抛出
        FFmpegError: FFmpeg 执行失败时抛出
        ImportError: cover 模式缺少 Pillow 依赖时抛出
    """
    # ---- 参数校验 ----
    if mode not in ("metadata", "cover"):
        raise ValueError(
            f"不支持的输出模式：'{mode}'，仅支持 'metadata' 和 'cover'"
        )

    # ---- 文件存在性校验 ----
    validate_file_exists(audio_path)
    validate_file_exists(lrc_path)

    # ---- 偏移处理（自动限制在 ±5s） ----
    offset = _clamp_offset(offset)

    # ---- 解析 LRC ----
    lyrics = parse_lrc(lrc_path)

    # ---- 确定输出路径 ----
    if output_path is None:
        output_path = get_output_path(
            audio_path,
            os.path.splitext(audio_path)[1].lstrip("."),
        )
    else:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

    # ---- 根据模式执行 ----
    logger.info(f"开始歌词嵌入：音频={audio_path}，歌词={lrc_path}，模式={mode}")
    if mode == "metadata":
        result = _run_metadata_mode(audio_path, lyrics, output_path)
    else:
        result = _run_cover_mode(
            audio_path, lyrics, output_path, cover_font, cover_font_size,
        )

    logger.info(result["message"])
    return result


def run_batch(file_list: List[Dict]) -> List[Dict]:
    """批量处理歌词嵌入任务。

    Args:
        file_list: 任务参数字典列表，每个字典支持 run() 的所有参数：
            - audio_path (必填)
            - lrc_path (必填)
            - mode (可选，默认 "metadata")
            - offset (可选，默认 0.0)
            - output_path (可选)
            - cover_font (可选，默认 "Microsoft YaHei")
            - cover_font_size (可选，默认 48)

    Returns:
        执行结果字典列表，每个元素包含 success/output_path/mode/lyrics_count/message
    """
    results: List[Dict] = []
    logger.info(f"批量处理歌词嵌入，共 {len(file_list)} 个文件")
    for item in file_list:
        try:
            result = run(
                audio_path=item["audio_path"],
                lrc_path=item["lrc_path"],
                mode=item.get("mode", "metadata"),
                offset=item.get("offset", 0.0),
                output_path=item.get("output_path"),
                cover_font=item.get("cover_font", "Microsoft YaHei"),
                cover_font_size=item.get("cover_font_size", 48),
            )
        except Exception as e:
            result = {
                "success": False,
                "output_path": None,
                "mode": item.get("mode", "metadata"),
                "lyrics_count": 0,
                "message": str(e),
            }
        results.append(result)
    return results
