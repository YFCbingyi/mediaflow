"""统一 ASR 语音识别模块。

支持四种后端：
- BcutASR：基于必剪 API，免费在线识别，无需 API Key
- JianYingASR：基于剪映 API，免费在线识别，需外部签名服务
- WhisperCppASR：基于 whisper-cpp 本地识别，无需联网
- WhisperPythonASR：基于 OpenAI Whisper Python 包，本地识别，支持 GPU 加速

使用方式：
    from src.modules.asr import ASRManager

    # 使用必剪后端（默认）
    manager = ASRManager("audio.mp3", backend="bcut")
    result = manager.run()
    result.save("output.srt")

    # 使用 Whisper Python 本地识别
    manager = ASRManager("audio.wav", backend="whisper-python",
                         model_name="base")
    result = manager.run()

    # 使用 Whisper-CPP 本地识别
    manager = ASRManager("audio.wav", backend="whisper-cpp",
                         whisper_cpp_path="whisper-cli",
                         whisper_model="ggml-tiny.bin")
    result = manager.run()
"""

import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import requests
except ImportError:
    raise ImportError("请安装 requests 库: pip install requests")

from src.utils.file_helper import validate_file_exists

logger = logging.getLogger(__name__)


# ==============================================================================
# 数据类
# ==============================================================================

class ASRDataSeg:
    """语音识别片段，包含文本及时间戳。

    Args:
        text: 识别文本
        start_time: 开始时间（毫秒）
        end_time: 结束时间（毫秒）
        translated_text: 翻译文本（可选）
    """

    def __init__(self, text: str, start_time: int, end_time: int,
                 translated_text: str = ""):
        self.text = text
        self.translated_text = translated_text
        self.start_time = start_time
        self.end_time = end_time

    def to_srt_ts(self) -> str:
        """转换为 SRT 时间戳格式 (HH:MM:SS,mmm --> HH:MM:SS,mmm)。"""
        return (f"{self._ms_to_srt_time(self.start_time)} --> "
                f"{self._ms_to_srt_time(self.end_time)}")

    def to_ass_ts(self) -> Tuple[str, str]:
        """转换为 ASS 时间戳格式，返回 (开始, 结束) 元组。"""
        return self._ms_to_ass_ts(self.start_time), self._ms_to_ass_ts(self.end_time)

    @staticmethod
    def _ms_to_srt_time(ms: int) -> str:
        """毫秒转 SRT 时间格式 (HH:MM:SS,mmm)。"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{int(milliseconds):03}"

    @staticmethod
    def _ms_to_ass_ts(ms: int) -> str:
        """毫秒转 ASS 时间格式 (H:MM:SS.cc)。"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        centiseconds = int(milliseconds / 10)
        return f"{int(hours)}:{int(minutes):02}:{int(seconds):02}.{centiseconds:02}"

    @property
    def transcript(self) -> str:
        return self.text

    def __str__(self) -> str:
        return f"[{self._ms_to_srt_time(self.start_time)}] {self.text}"


class ASRData:
    """语音识别结果集合，包含多个 ASRDataSeg。

    支持输出多种字幕格式：SRT、TXT、JSON、ASS。
    自动过滤空片段并按时间排序。

    Attributes:
        segments: 识别片段列表
        language: 检测到的源语言代码（如 "zh"、"en"），None 表示未知
    """

    def __init__(self, segments: List[ASRDataSeg], language: Optional[str] = None):
        filtered = [seg for seg in segments if seg.text and seg.text.strip()]
        filtered.sort(key=lambda x: x.start_time)
        filtered = self._split_long_segments(filtered)
        self.segments = filtered
        self.language = language

    @staticmethod
    def _split_long_segments(segments: List[ASRDataSeg],
                              max_duration_ms: int = 8000,
                              max_chars: int = 40) -> List[ASRDataSeg]:
        """按标点拆分超长 segment，确保合理的字幕时长和长度。"""
        import re
        result: List[ASRDataSeg] = []
        for seg in segments:
            duration = seg.end_time - seg.start_time
            text_len = len(seg.text)

            if duration <= max_duration_ms and text_len <= max_chars:
                result.append(seg)
                continue

            # 按句子级标点拆分
            parts = re.split(r'([。！？.!?\n])', seg.text)
            sentences = [''.join(pair) for pair in
                         zip(parts[0::2], parts[1::2] + [''])]
            sentences = [s.strip() for s in sentences if s.strip()]

            if len(sentences) <= 1:
                # 无法按标点拆分 → 按最大字符数等分，时间按比例分配
                if text_len == 0:
                    continue
                ratio = duration / text_len
                pos = 0
                while pos < text_len:
                    end = min(pos + max_chars, text_len)
                    chunk = seg.text[pos:end]
                    chunk_start = seg.start_time + int(pos * ratio)
                    chunk_end = seg.start_time + int(end * ratio)
                    result.append(ASRDataSeg(chunk, chunk_start, chunk_end))
                    pos = end
            else:
                # 按句子拆分，时间按文本长度比例分配
                if text_len == 0:
                    continue
                ratio = duration / text_len
                char_pos = 0
                for sent in sentences:
                    chunk_start = seg.start_time + int(char_pos * ratio)
                    char_pos += len(sent)
                    chunk_end = seg.start_time + int(char_pos * ratio)
                    if sent:
                        result.append(ASRDataSeg(sent, chunk_start, chunk_end))

        return result

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def has_data(self) -> bool:
        """检查是否有识别结果。"""
        return len(self.segments) > 0

    def to_txt(self, save_path: Optional[str] = None) -> str:
        """转换为纯文本格式（每行一条字幕文本）。"""
        logger.debug("导出 TXT 格式字幕")
        text = "\n".join(seg.text for seg in self.segments)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    def to_srt(self, save_path: Optional[str] = None) -> str:
        """转换为 SRT 字幕格式。"""
        logger.debug("导出 SRT 格式字幕")
        lines = []
        for n, seg in enumerate(self.segments, 1):
            text = seg.text
            if seg.translated_text:
                text = f"{text}\n{seg.translated_text}"
            lines.append(f"{n}\n{seg.to_srt_ts()}\n{text}\n")
        srt_text = "\n".join(lines)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(srt_text)
        return srt_text

    def to_json(self, save_path: Optional[str] = None) -> dict:
        """转换为 JSON 格式。"""
        logger.debug("导出 JSON 格式字幕")
        result = {}
        for i, seg in enumerate(self.segments, 1):
            result[str(i)] = {
                "start_time": seg.start_time,
                "end_time": seg.end_time,
                "original_subtitle": seg.text,
                "translated_subtitle": seg.translated_text,
            }
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return result

    def to_ass(self, save_path: Optional[str] = None) -> str:
        """转换为 ASS 字幕格式。"""
        logger.debug("导出 ASS 格式字幕")
        style = (
            "[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
            "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
            "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
            "Alignment,MarginL,MarginR,MarginV,Encoding\n"
            "Style: Default,MicrosoftYaHei-Bold,40,&H00FFFFFF,&H000000FF,"
            "&H00000000,&H00000000,-1,0,0,0,100,100,"
            "0,0,1,2,0,2,10,10,15,1\n"
        )

        ass = (
            "[Script Info]\n"
            "; Script generated by MediaFlow ASR\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1280\n"
            "PlayResY: 720\n\n"
            f"{style}\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text\n"
        )

        for seg in self.segments:
            start, end = seg.to_ass_ts()
            text = seg.text.replace("\n", "\\N")
            ass += f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n"

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(ass)
        return ass

    def save(self, save_path: str) -> None:
        """根据文件扩展名自动选择格式保存。

        支持：.srt → to_srt(), .txt → to_txt(),
              .json → to_json(), .ass → to_ass()
        """
        logger.info(f"保存 ASR 结果：{save_path}")
        ext = save_path.rsplit(".", 1)[-1].lower()
        if ext == "srt":
            self.to_srt(save_path)
        elif ext == "txt":
            self.to_txt(save_path)
        elif ext == "json":
            self.to_json(save_path)
        elif ext == "ass":
            self.to_ass(save_path)
        else:
            raise ValueError(f"不支持的输出格式：.{ext}，支持：srt, txt, json, ass")

    @staticmethod
    def from_srt(srt_str: str) -> "ASRData":
        """从 SRT 格式字符串创建 ASRData。"""
        segments = []
        pattern = re.compile(
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})\s-->\s"
            r"(\d{2}):(\d{2}):(\d{1,2})[.,](\d{3})"
        )
        blocks = re.split(r"\n\s*\n", srt_str.strip())

        for block in blocks:
            lines = block.splitlines()
            if len(lines) < 3:
                continue
            match = pattern.match(lines[1])
            if not match:
                continue

            time_parts = list(map(int, match.groups()))
            start_time = sum([
                time_parts[0] * 3600000,
                time_parts[1] * 60000,
                time_parts[2] * 1000,
                time_parts[3],
            ])
            end_time = sum([
                time_parts[4] * 3600000,
                time_parts[5] * 60000,
                time_parts[6] * 1000,
                time_parts[7],
            ])

            text_lines = lines[2:]
            if len(text_lines) >= 2:
                segments.append(ASRDataSeg(text_lines[0], start_time,
                                            end_time, text_lines[1]))
            elif len(text_lines) == 1:
                segments.append(ASRDataSeg(text_lines[0], start_time,
                                            end_time))
            else:
                segments.append(ASRDataSeg("\n".join(text_lines),
                                            start_time, end_time))

        return ASRData(segments)

    def __str__(self) -> str:
        return self.to_txt()


# ==============================================================================
# 必剪 ASR 后端
# ==============================================================================

BCUT_API_BASE = "https://member.bilibili.com/x/bcut/rubick-interface"
BCUT_API_REQ_UPLOAD = BCUT_API_BASE + "/resource/create"
BCUT_API_COMMIT_UPLOAD = BCUT_API_BASE + "/resource/create/complete"
BCUT_API_CREATE_TASK = BCUT_API_BASE + "/task"
BCUT_API_QUERY_RESULT = BCUT_API_BASE + "/task/result"

BCUT_SUPPORTED_FORMATS = {"flac", "m4a", "mp3", "wav"}


class BcutASR:
    """必剪（Bilibili Bcut）语音识别后端。

    基于必剪免费 API，支持中英文识别，无需 API Key。

    Args:
        audio_input: 音频文件路径或字节数据
        need_word_time_stamp: 是否需要词级时间戳（默认句子级）

    Raises:
        FileNotFoundError: 音频文件不存在
        ValueError: 不支持的音频格式
    """

    headers = {
        "User-Agent": "Bilibili/1.0.0 (https://www.bilibili.com)",
        "Content-Type": "application/json",
    }

    def __init__(self, audio_input: Union[str, bytes],
                 need_word_time_stamp: bool = False):
        self.audio_input = audio_input
        self.file_binary: Optional[bytes] = None
        self.task_id: Optional[str] = None
        self.need_word_time_stamp = need_word_time_stamp

        self._in_boss_key: Optional[str] = None
        self._resource_id: Optional[str] = None
        self._upload_id: Optional[str] = None
        self._upload_urls: List[str] = []
        self._per_size: Optional[int] = None
        self._clips: Optional[int] = None
        self._etags: List[str] = []
        self._download_url: Optional[str] = None

        self._load_audio()

    def _load_audio(self):
        """加载音频数据并进行格式校验。"""
        if isinstance(self.audio_input, bytes):
            self.file_binary = self.audio_input
        elif isinstance(self.audio_input, str):
            ext = self.audio_input.rsplit(".", 1)[-1].lower()
            if ext not in BCUT_SUPPORTED_FORMATS:
                raise ValueError(
                    f"不支持的音频格式：.{ext}，"
                    f"必剪后端支持：{', '.join(sorted(BCUT_SUPPORTED_FORMATS))}"
                )
            validate_file_exists(self.audio_input)
            with open(self.audio_input, "rb") as f:
                self.file_binary = f.read()
        else:
            raise ValueError("audio_input 必须是文件路径或字节数据")

    def _upload(self):
        """请求上传授权并上传音频文件。"""
        if not self.file_binary:
            raise ValueError("没有音频数据")

        payload = json.dumps({
            "type": 2,
            "name": "audio.mp3",
            "size": len(self.file_binary),
            "ResourceFileType": "mp3",
            "model_id": "8",
        })
        resp = requests.post(BCUT_API_REQ_UPLOAD, data=payload,
                             headers=self.headers)
        resp.raise_for_status()
        resp_data = resp.json()["data"]

        self._in_boss_key = resp_data["in_boss_key"]
        self._resource_id = resp_data["resource_id"]
        self._upload_id = resp_data["upload_id"]
        self._upload_urls = resp_data["upload_urls"]
        self._per_size = resp_data["per_size"]
        self._clips = len(self._upload_urls)
        self._etags = []

        self._upload_parts()
        self._commit_upload()

    def _upload_parts(self):
        """分片上传音频数据。"""
        for clip in range(self._clips):
            start = clip * self._per_size
            end = (clip + 1) * self._per_size
            resp = requests.put(
                self._upload_urls[clip],
                data=self.file_binary[start:end],
                headers=self.headers,
            )
            resp.raise_for_status()
            etag = resp.headers.get("Etag")
            if etag:
                self._etags.append(etag)

    def _commit_upload(self):
        """提交上传并获取下载 URL。"""
        data = json.dumps({
            "InBossKey": self._in_boss_key,
            "ResourceId": self._resource_id,
            "Etags": ",".join(self._etags) if self._etags else "",
            "UploadId": self._upload_id,
            "model_id": "8",
        })
        resp = requests.post(BCUT_API_COMMIT_UPLOAD, data=data,
                             headers=self.headers)
        resp.raise_for_status()
        self._download_url = resp.json()["data"]["download_url"]

    def _create_task(self) -> str:
        """创建识别任务。"""
        resp = requests.post(
            BCUT_API_CREATE_TASK,
            json={"resource": self._download_url, "model_id": "8"},
            headers=self.headers,
        )
        resp.raise_for_status()
        self.task_id = resp.json()["data"]["task_id"]
        return self.task_id

    def _get_result(self, task_id: Optional[str] = None) -> dict:
        """查询识别结果。"""
        resp = requests.get(
            BCUT_API_QUERY_RESULT,
            params={"model_id": 7, "task_id": task_id or self.task_id},
            headers=self.headers,
        )
        resp.raise_for_status()
        body = resp.json()
        if "data" not in body:
            return {"state": 0, "result": ""}
        return body["data"]

    def _make_segments(self, resp_data: dict) -> List[ASRDataSeg]:
        """将 API 响应解析为片段列表。"""
        if self.need_word_time_stamp:
            return [
                ASRDataSeg(w["label"].strip(), w["start_time"], w["end_time"])
                for u in resp_data["utterances"]
                for w in u["words"]
            ]
        else:
            return [
                ASRDataSeg(u["transcript"], u["start_time"], u["end_time"])
                for u in resp_data["utterances"]
            ]

    def run(self, callback: Optional[Callable[[int, str], None]] = None,
            timeout: int = 600) -> ASRData:
        """执行语音识别。

        Args:
            callback: 进度回调 (progress: 0-100, message: str)
            timeout: 超时时间（秒）

        Returns:
            ASRData: 识别结果

        Raises:
            RuntimeError: API 调用失败或超时
        """
        if callback is None:
            callback = lambda p, m: None

        logger.info("BcutASR 开始识别")

        try:
            callback(10, "正在上传音频...")
            logger.debug("BcutASR 上传音频")
            self._upload()

            callback(30, "正在创建识别任务...")
            logger.debug("BcutASR 创建识别任务")
            self._create_task()

            callback(50, "正在识别中...")
            logger.debug("BcutASR 等待识别结果")
            # 等待一小段时间确保服务端任务已就绪
            time.sleep(2)
            for _ in range(timeout):
                result = self._get_result()
                if result["state"] == 4:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("必剪语音识别超时")

            callback(90, "正在处理结果...")
            logger.debug("BcutASR 处理识别结果")
            resp_data = json.loads(result["result"])
            segments = self._make_segments(resp_data)

            callback(100, "识别完成")
            logger.info("BcutASR 识别完成")
            return ASRData(segments)

        except requests.exceptions.RequestException as e:
            logger.warning(f"BcutASR API 调用失败：{e}")
            raise RuntimeError(f"必剪 API 调用失败：{e}")
        except Exception as e:
            logger.warning(f"BcutASR 识别异常：{e}")
            callback(-1, f"错误：{str(e)}")
            raise


# ==============================================================================
# 剪映 ASR 后端
# ==============================================================================

JIANYING_API_SUBMIT = (
    "https://lv-pc-api-sinfonlinec.ulikecam.com/lv/v1/audio_subtitle/submit"
)
JIANYING_API_QUERY = (
    "https://lv-pc-api-sinfonlinec.ulikecam.com/lv/v1/audio_subtitle/query"
)
JIANYING_API_UPLOAD_SIGN = (
    "https://lv-pc-api-sinfonlinec.ulikecam.com/lv/v1/upload_sign"
)
JIANYING_API_UPLOAD = "https://vod.bytedanceapi.com/"
JIANYING_API_SIGN_SERVICE = "https://asrtools-update.bkfeng.top/sign"

JIANYING_SUPPORTED_FORMATS = {"flac", "m4a", "mp3", "wav"}


def _aws_sign_key(secret_key: str, date_stamp: str, region: str,
                  service: str) -> bytes:
    """生成 AWS 签名密钥。"""
    def _sign(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    return _sign(k_service, "aws4_request")


def _aws_signature(secret_key: str, request_parameters: str,
                   headers: Dict[str, str], region: str = "cn",
                   service: str = "vod") -> str:
    """生成 AWS V4 签名。"""
    canonical_uri = "/"
    canonical_querystring = request_parameters
    canonical_headers = (
        "\n".join(f"{k}:{v}" for k, v in headers.items()) + "\n"
    )
    signed_headers = ";".join(headers.keys())
    payload_hash = hashlib.sha256(b"").hexdigest()
    canonical_request = (
        f"GET\n{canonical_uri}\n{canonical_querystring}\n"
        f"{canonical_headers}\n{signed_headers}\n{payload_hash}"
    )

    amzdate = headers["x-amz-date"]
    datestamp = amzdate.split("T")[0]
    algorithm = "AWS4-HMAC-SHA256"
    credential_scope = f"{datestamp}/{region}/{service}/aws4_request"
    string_to_sign = (
        f"{algorithm}\n{amzdate}\n{credential_scope}\n"
        f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    )

    signing_key = _aws_sign_key(secret_key, datestamp, region, service)
    signature = hmac.new(
        signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return signature


class JianYingASR:
    """剪映（ByteDance JianYing）语音识别后端。

    免费 API，需外部签名服务。支持中英文识别。

    Args:
        audio_input: 音频文件路径或字节数据
        need_word_time_stamp: 是否需要词级时间戳（默认句子级）

    Raises:
        FileNotFoundError: 音频文件不存在
        ValueError: 不支持的音频格式
    """

    VERSION = "1.0.0"

    def __init__(self, audio_input: Union[str, bytes],
                 need_word_time_stamp: bool = False):
        self.audio_input = audio_input
        self.need_word_time_stamp = need_word_time_stamp

        self.session_token: Optional[str] = None
        self.secret_key: Optional[str] = None
        self.access_key: Optional[str] = None
        self.store_uri: Optional[str] = None
        self.auth: Optional[str] = None
        self.upload_id: Optional[str] = None
        self.session_key: Optional[str] = None
        self.upload_hosts: Optional[str] = None
        self.file_binary: Optional[bytes] = None
        self.crc32_hex: Optional[str] = None
        self.tdid: str = self._generate_tdid()

        self._load_audio()

    @staticmethod
    def _generate_tdid() -> str:
        """生成设备 ID。"""
        i = str(datetime.now().year)[3]
        fr = 390 + int(i)
        ed = ("3278516897751" if int(i) % 2 != 0
              else f"{uuid.getnode():013d}")
        return f"{fr}{ed}"

    def _load_audio(self):
        """加载音频数据并计算 CRC32。"""
        if isinstance(self.audio_input, bytes):
            self.file_binary = self.audio_input
        elif isinstance(self.audio_input, str):
            ext = self.audio_input.rsplit(".", 1)[-1].lower()
            if ext not in JIANYING_SUPPORTED_FORMATS:
                raise ValueError(
                    f"不支持的音频格式：.{ext}，"
                    f"剪映后端支持：{', '.join(sorted(JIANYING_SUPPORTED_FORMATS))}"
                )
            validate_file_exists(self.audio_input)
            with open(self.audio_input, "rb") as f:
                self.file_binary = f.read()
        else:
            raise ValueError("audio_input 必须是文件路径或字节数据")

        crc32_val = zlib.crc32(self.file_binary) & 0xFFFFFFFF
        self.crc32_hex = format(crc32_val, "08x")

    def _get_sign(self, url: str, pf: str = "4",
                  appvr: str = "6.6.0") -> Tuple[str, str]:
        """通过外部服务获取请求签名。"""
        current_time = str(int(time.time()))
        data = {
            "url": url,
            "current_time": current_time,
            "pf": pf,
            "appvr": appvr,
            "tdid": self.tdid,
        }
        headers = {
            "User-Agent": f"MediaFlow/{self.VERSION}",
            "tdid": self.tdid,
            "t": current_time,
        }

        try:
            resp = requests.post(JIANYING_API_SIGN_SERVICE, json=data,
                                 headers=headers)
            resp.raise_for_status()
            sign = resp.json().get("sign")
            if not sign:
                raise ValueError("签名服务返回为空")
            return sign.lower(), current_time
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"获取剪映签名失败：{e}")

    def _build_headers(self, device_time: str, sign: str) -> Dict[str, str]:
        """构建带签名的请求头。"""
        return {
            "User-Agent": (
                "Cronet/TTNetVersion:d4572e53 2024-06-12 "
                "QuicVersion:4bf243e0 2023-04-17"
            ),
            "appvr": "6.6.0",
            "device-time": str(device_time),
            "pf": "4",
            "sign": sign,
            "sign-ver": "1",
            "tdid": self.tdid,
        }

    def _upload_headers(self) -> Dict[str, str]:
        """构建上传请求头。"""
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/81.0.4044.138 Safari/537.36 Thea/1.0.1"
            ),
            "Authorization": self.auth or "",
            "Content-CRC32": self.crc32_hex or "",
        }

    def _upload_sign(self):
        """获取上传凭证。"""
        sign, device_time = self._get_sign("/lv/v1/upload_sign")
        headers = self._build_headers(device_time, sign)
        resp = requests.post(
            JIANYING_API_UPLOAD_SIGN,
            data=json.dumps({"biz": "pc-recognition"}),
            headers=headers,
        )
        resp.raise_for_status()
        login_data = resp.json()

        self.access_key = login_data["data"]["access_key_id"]
        self.secret_key = login_data["data"]["secret_access_key"]
        self.session_token = login_data["data"]["session_token"]

    def _upload_auth(self):
        """获取上传授权。"""
        file_size = len(self.file_binary)
        params = (
            f"Action=ApplyUploadInner&FileSize={file_size}"
            f"&FileType=object&IsInner=1"
            f"&SpaceName=lv-mac-recognition&Version=2020-11-19&s=5y0udbjapi"
        )

        t = datetime.now(timezone.utc)
        amz_date = t.strftime("%Y%m%dT%H%M%SZ")
        datestamp = t.strftime("%Y%m%d")
        aws_headers = {
            "x-amz-date": amz_date,
            "x-amz-security-token": self.session_token,
        }

        signature = _aws_signature(
            self.secret_key, params, aws_headers,
            region="cn", service="vod",
        )
        authorization = (
            f"AWS4-HMAC-SHA256 "
            f"Credential={self.access_key}/{datestamp}/cn/vod/aws4_request, "
            f"SignedHeaders=x-amz-date;x-amz-security-token, "
            f"Signature={signature}"
        )
        aws_headers["authorization"] = authorization

        resp = requests.get(f"{JIANYING_API_UPLOAD}?{params}",
                            headers=aws_headers)
        resp.raise_for_status()
        store_infos = resp.json()

        result = store_infos["Result"]["UploadAddress"]
        self.store_uri = result["StoreInfos"][0]["StoreUri"]
        self.auth = result["StoreInfos"][0]["Auth"]
        self.upload_id = result["StoreInfos"][0]["UploadID"]
        self.session_key = result["SessionKey"]
        self.upload_hosts = result["UploadHosts"][0]

    def _upload_file(self):
        """上传音频文件。"""
        url = (f"https://{self.upload_hosts}/{self.store_uri}"
               f"?partNumber=1&uploadID={self.upload_id}")
        resp = requests.put(url, data=self.file_binary,
                            headers=self._upload_headers())
        resp.raise_for_status()
        resp_data = resp.json()
        if resp_data.get("success") != 0:
            raise RuntimeError(f"剪映文件上传失败：{resp.text}")

    def _upload_check(self):
        """检查上传结果。"""
        url = (f"https://{self.upload_hosts}/{self.store_uri}"
               f"?uploadID={self.upload_id}")
        payload = f"1:{self.crc32_hex}"
        headers = self._upload_headers()
        resp = requests.post(url, data=payload, headers=headers)
        resp.raise_for_status()

    def _upload_commit(self) -> str:
        """提交上传完成。"""
        url = (f"https://{self.upload_hosts}/{self.store_uri}"
               f"?uploadID={self.upload_id}"
               f"&partNumber=1&x-amz-security-token={self.session_token}")
        headers = self._upload_headers()
        requests.put(url, data=self.file_binary, headers=headers)
        return self.store_uri

    def _upload(self) -> str:
        """完整上传流程。"""
        self._upload_sign()
        self._upload_auth()
        self._upload_file()
        self._upload_check()
        return self._upload_commit()

    def _submit(self) -> str:
        """提交 ASR 任务。"""
        payload = {
            "adjust_endtime": 200,
            "audio": self.store_uri,
            "caption_type": 2,
            "client_request_id": str(uuid.uuid4()),
            "max_lines": 1,
            "songs_info": [
                {"end_time": 6000, "id": "", "start_time": 0}
            ],
            "words_per_line": 16,
        }

        sign, device_time = self._get_sign("/lv/v1/audio_subtitle/submit")
        headers = self._build_headers(device_time, sign)
        resp = requests.post(JIANYING_API_SUBMIT, json=payload,
                             headers=headers)
        resp.raise_for_status()
        resp_data = resp.json()

        if resp_data.get("ret") != "0":
            raise RuntimeError(
                f"剪映提交失败：{resp_data.get('errmsg', '未知错误')}"
            )
        return resp_data["data"]["id"]

    def _query(self, query_id: str) -> dict:
        """查询任务状态。"""
        payload = {"id": query_id,
                   "pack_options": {"need_attribute": True}}
        sign, device_time = self._get_sign("/lv/v1/audio_subtitle/query")
        headers = self._build_headers(device_time, sign)
        resp = requests.post(JIANYING_API_QUERY, json=payload,
                             headers=headers)
        resp.raise_for_status()
        resp_data = resp.json()

        if resp_data.get("ret") != "0":
            raise RuntimeError(
                f"剪映查询失败：{resp_data.get('errmsg', '未知错误')}"
            )
        return resp_data

    def _make_segments(self, resp_data: dict) -> List[ASRDataSeg]:
        """将 API 响应解析为片段列表。"""
        if self.need_word_time_stamp:
            return [
                ASRDataSeg(w["text"].strip(), w["start_time"], w["end_time"])
                for u in resp_data["data"]["utterances"]
                for w in u["words"]
            ]
        else:
            return [
                ASRDataSeg(u["text"], u["start_time"], u["end_time"])
                for u in resp_data["data"]["utterances"]
            ]

    def run(self, callback: Optional[Callable[[int, str], None]] = None,
            timeout: int = 600) -> ASRData:
        """执行语音识别。

        Args:
            callback: 进度回调 (progress: 0-100, message: str)
            timeout: 超时时间（秒）

        Returns:
            ASRData: 识别结果

        Raises:
            RuntimeError: API 调用失败或超时
        """
        if callback is None:
            callback = lambda p, m: None

        logger.info("JianYingASR 开始识别")

        try:
            callback(10, "正在获取上传凭证...")
            logger.debug("JianYingASR 上传音频")
            self._upload()

            callback(40, "正在提交识别任务...")
            logger.debug("JianYingASR 提交识别任务")
            query_id = self._submit()

            callback(60, "正在识别中...")
            logger.debug("JianYingASR 等待识别结果")
            for _ in range(timeout):
                result = self._query(query_id)
                if result["data"].get("status") == 1:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("剪映语音识别超时")

            callback(90, "正在处理结果...")
            logger.debug("JianYingASR 处理识别结果")
            segments = self._make_segments(result)

            callback(100, "识别完成")
            logger.info("JianYingASR 识别完成")
            return ASRData(segments)

        except requests.exceptions.RequestException as e:
            logger.warning(f"JianYingASR API 调用失败：{e}")
            raise RuntimeError(f"剪映 API 调用失败：{e}")
        except Exception as e:
            logger.warning(f"JianYingASR 识别异常：{e}")
            callback(-1, f"错误：{str(e)}")
            raise


# ==============================================================================
# Whisper-CPP 本地 ASR 后端
# ==============================================================================

class _StreamReader:
    """子进程输出流异步读取器。"""

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self._queue: Queue = Queue()
        self._threads: List[Thread] = []

    def start(self):
        """启动异步读取 stdout 和 stderr。"""
        if self.process.stdout:
            t = Thread(target=self._read, args=(self.process.stdout,),
                       daemon=True)
            t.start()
            self._threads.append(t)
        if self.process.stderr:
            t = Thread(target=self._read, args=(self.process.stderr,),
                       daemon=True)
            t.start()
            self._threads.append(t)

    def _read(self, stream):
        try:
            for line in iter(stream.readline, ""):
                if line:
                    self._queue.put(line)
        except Exception:
            pass
        finally:
            stream.close()

    def get(self, timeout: float = 0.1) -> Optional[str]:
        """获取一行输出。"""
        try:
            return self._queue.get(timeout=timeout)
        except Exception:
            return None

    def drain(self) -> List[str]:
        """获取队列中所有剩余输出。"""
        lines = []
        while not self._queue.empty():
            try:
                lines.append(self._queue.get_nowait())
            except Exception:
                break
        return lines


def _detect_whisper_executable() -> str:
    """检测可用的 whisper-cpp 可执行文件。"""
    for name in ("whisper-cli", "whisper-cpp"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError(
        "未找到 whisper-cpp 可执行文件，请下载后通过 whisper_cpp_path 指定。\n"
        "下载地址：https://github.com/ggerganov/whisper.cpp/releases"
    )


def _get_audio_duration(filepath: str) -> int:
    """通过 ffmpeg 获取音频时长（秒）。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", filepath],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace",
            creationflags=(subprocess.CREATE_NO_WINDOW
                           if os.name == "nt" else 0),
        )
        if result.returncode == 0 and result.stdout.strip():
            return int(float(result.stdout.strip()))
    except Exception:
        pass
    return 600


class WhisperCppASR:
    """Whisper.cpp 本地语音识别后端。

    无需联网，需要 whisper-cpp 可执行文件和 ggml 模型文件。

    Args:
        audio_input: 音频文件路径或字节数据
        language: 语言代码，如 "zh"、"en"、"auto"
        whisper_cpp_path: whisper-cpp 可执行文件路径（为 None 时自动检测）
        whisper_model: ggml 模型文件路径

    Raises:
        FileNotFoundError: 音频文件或模型文件不存在
        RuntimeError: 未找到 whisper-cpp 可执行文件
    """

    def __init__(self, audio_input: Union[str, bytes],
                 language: str = "auto",
                 whisper_cpp_path: Optional[str] = None,
                 whisper_model: Optional[str] = None):
        self.audio_input = audio_input
        self.file_binary: Optional[bytes] = None
        self.language = language

        if isinstance(audio_input, str):
            validate_file_exists(audio_input)
            self.file_binary = None
        else:
            self.file_binary = audio_input

        if whisper_cpp_path is None:
            whisper_cpp_path = _detect_whisper_executable()

        if not whisper_model:
            raise ValueError("whisper_model 不能为空，请指定 ggml 模型文件路径")

        model_path = Path(whisper_model)
        if not model_path.exists():
            # 尝试在当前目录查找
            candidates = list(Path(".").glob(f"*ggml*{whisper_model}*.bin"))
            if not candidates:
                raise FileNotFoundError(
                    f"模型文件未找到：{whisper_model}"
                )
            model_path = candidates[0]

        self.model_path = str(model_path)
        self.whisper_cpp_path = whisper_cpp_path
        self._process: Optional[subprocess.Popen] = None

    def _build_command(self, wav_path: Path, output_path: Path,
                       is_const_me: bool) -> List[str]:
        """构建 whisper-cpp 命令行参数。"""
        cmd = [
            self.whisper_cpp_path,
            "-m", self.model_path,
            "-f", str(wav_path),
            "-l", self.language or "auto",
            "--output-srt",
        ]

        if not is_const_me:
            if sys.platform != "darwin":
                cmd.append("--no-gpu")
            cmd.extend(["--output-file", str(output_path.with_suffix(""))])

        return cmd

    def run(self, callback: Optional[Callable[[int, str], None]] = None,
            **kwargs) -> ASRData:
        """执行语音识别。

        Args:
            callback: 进度回调 (progress: 0-100, message: str)

        Returns:
            ASRData: 识别结果

        Raises:
            RuntimeError: whisper-cpp 执行失败
        """
        if callback is None:
            callback = lambda p, m: None

        logger.info("WhisperCppASR 开始识别")
        logger.debug(f"WhisperCppASR 参数：模型={self.model_path}, 语言={self.language}")

        is_const_me = os.name == "nt"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav_path = tmp / "whisper_audio.wav"
            srt_path = wav_path.with_suffix(".srt")

            try:
                # 准备音频文件
                if isinstance(self.audio_input, str):
                    shutil.copy2(self.audio_input, wav_path)
                elif self.file_binary:
                    wav_path.write_bytes(self.file_binary)
                else:
                    raise ValueError("没有可用的音频数据")

                # 构建命令
                cmd = self._build_command(wav_path, srt_path, is_const_me)
                logger.debug(f"WhisperCppASR 命令：{' '.join(cmd)}")

                # 获取音频时长
                total_duration = _get_audio_duration(str(wav_path))
                logger.debug(f"WhisperCppASR 音频时长：{total_duration}s")

                callback(5, "正在启动 whisper-cpp...")

                # 启动进程
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )

                reader = _StreamReader(self._process)
                reader.start()
                last_progress = 0

                while True:
                    if self._process.poll() is not None:
                        reader.drain()
                        break

                    line = reader.get(timeout=0.1)
                    if line and " --> " in line and "[" in line:
                        try:
                            time_str = (line.split("[")[1]
                                        .split(" -->")[0].strip())
                            parts = time_str.split(":")
                            current = sum(
                                float(x) * y
                                for x, y in zip(reversed(parts),
                                                [1, 60, 3600])
                            )
                            progress = int(
                                min(current / total_duration * 100, 98)
                            )
                            if progress > last_progress:
                                last_progress = progress
                                callback(progress, f"识别中 {progress}%")
                        except Exception:
                            pass

                if self._process.returncode != 0:
                    raise RuntimeError(
                        f"Whisper.cpp 执行失败，返回码：{self._process.returncode}"
                    )

                callback(99, "正在生成结果...")

                # 读取结果文件
                if not srt_path.exists():
                    raise RuntimeError(f"输出文件未生成：{srt_path}")

                srt_content = srt_path.read_text(encoding="utf-8")
                segments = self._parse_segments(srt_content)

                callback(100, "识别完成")
                logger.info("WhisperCppASR 识别完成")
                return ASRData(segments)

            except Exception as e:
                logger.warning(f"WhisperCppASR 识别异常：{e}")
                if self._process and self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait()
                raise RuntimeError(f"Whisper 本地识别失败：{e}")

    @staticmethod
    def _parse_segments(srt_text: str) -> List[ASRDataSeg]:
        """从 SRT 文本解析片段。"""
        asr_data = ASRData.from_srt(srt_text)
        # 过滤包含括号标记的无效片段
        return [
            seg for seg in asr_data.segments
            if not seg.text.strip().startswith(("【", "[", "(", "（"))
        ]

    @staticmethod
    def from_srt(srt_str: str) -> "ASRData":
        """从 SRT 格式字符串创建 ASRData。"""
        return ASRData.from_srt(srt_str)


# ==============================================================================
# Whisper Python 本地语音识别后端
# ==============================================================================

class WhisperPythonASR:
    """基于 OpenAI Whisper（支持 faster-whisper）的本地语音识别后端。

    自动检测 faster-whisper（pip install faster-whisper），
    未安装时自动 fallback 到 openai-whisper（pip install openai-whisper）。

    faster-whisper 额外支持 compute_type（int8 量化加速）和 vad_filter 参数。

    Args:
        audio_input: 音频文件路径或字节数据
        model_name: Whisper 模型名称，可选 tiny/base/small/medium/large（默认 base）
        language: 语言代码，如 "zh"、"en"（为 None 时自动检测）
        device: 运行设备，可选 "auto"（默认，自动选择 GPU/CPU）、"cpu"、"cuda"、"mps"
        beam_size: 束搜索宽度（默认 5）
        temperature: 解码温度（默认 0.0）
        vad_filter: 是否启用 VAD 过滤（仅 faster-whisper 有效，默认 False）
        compute_type: 计算类型（仅 faster-whisper 有效），可选 "float16"/"int8"/"float32"（默认 "float16"）

    Raises:
        FileNotFoundError: 音频文件不存在
        ImportError: whisper 库未安装
    """

    def __init__(self, audio_input: Union[str, bytes],
                 model_name: str = "base",
                 language: Optional[str] = None,
                 device: str = "auto",
                 beam_size: int = 5,
                 temperature: float = 0.0,
                 vad_filter: bool = True,
                 compute_type: str = "float16"):
        self.audio_input = audio_input
        self.model_name = model_name
        self.language = language
        self.device = device
        self.beam_size = beam_size
        self.temperature = temperature
        self.vad_filter = vad_filter
        self.compute_type = compute_type
        self._model = None
        self._using_faster = False

        if isinstance(audio_input, str):
            validate_file_exists(audio_input)
            self.file_binary: Optional[bytes] = None
        else:
            self.file_binary = audio_input

    def _load_model(self):
        """加载 Whisper 模型，优先使用 faster-whisper，fallback 到 openai-whisper。"""
        if self._model is not None:
            return

        compute_device = "cpu"
        if self.device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    compute_device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    compute_device = "mps"
            except ImportError:
                pass
        else:
            compute_device = self.device

        # 优先使用 faster-whisper（支持 compute_type/vad_filter）
        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.model_name,
                device=compute_device,
                compute_type=self.compute_type,
            )
            self._using_faster = True
            return
        except ImportError:
            pass

        # fallback: openai-whisper
        import whisper
        self._model = whisper.load_model(self.model_name, device=compute_device)
        self._using_faster = False

    def run(self, callback: Optional[Callable[[int, str], None]] = None,
            **kwargs) -> ASRData:
        """执行语音识别。

        Args:
            callback: 进度回调 (progress: 0-100, message: str)

        Returns:
            ASRData: 识别结果

        Raises:
            ImportError: whisper 库未安装
            RuntimeError: 识别失败
        """
        if callback is None:
            callback = lambda p, m: None

        logger.info("WhisperPythonASR 开始识别")
        logger.debug(f"WhisperPythonASR 参数：模型={self.model_name}, 语言={self.language}, 设备={self.device}")

        try:
            import whisper
        except ImportError:
            raise ImportError(
                "请安装 openai-whisper 库: pip install openai-whisper\n"
                "注意：首次运行会自动下载模型文件，需要稳定的网络连接。"
            )

        callback(5, "正在加载 Whisper 模型...")
        self._load_model()
        logger.debug(f"WhisperPythonASR 模型加载完成，使用 {'faster-whisper' if self._using_faster else 'openai-whisper'} 引擎")

        # 准备音频路径
        if isinstance(self.audio_input, str):
            audio_path = self.audio_input
        elif self.file_binary:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.write(self.file_binary)
            tmp.close()
            audio_path = tmp.name
        else:
            raise ValueError("没有可用的音频数据")

        callback(20, "正在识别音频内容...")

        try:
            transcribe_kwargs = {}
            if self.language:
                transcribe_kwargs["language"] = self.language

            # 中文引导输出简体字

            # V2.0: 新增解码参数调优
            if self.beam_size is not None:
                transcribe_kwargs["beam_size"] = self.beam_size
            if self.temperature is not None:
                transcribe_kwargs["temperature"] = self.temperature

            if self._using_faster:
                # faster-whisper API：transcribe() 返回 (segments_generator, info)
                transcribe_kwargs["vad_filter"] = self.vad_filter
                logger.debug("WhisperPythonASR 使用 faster-whisper 引擎进行转写")
                segments_gen, info = self._model.transcribe(
                    audio_path, **transcribe_kwargs
                )
                detected_language = info.language

                callback(80, f"检测到语言：{detected_language}，正在生成字幕...")

                segments = []
                for seg in segments_gen:
                    text = seg.text.strip()
                    if not text:
                        continue
                    start_ms = int(seg.start * 1000)
                    end_ms = int(seg.end * 1000)
                    segments.append(ASRDataSeg(text, start_ms, end_ms))

                callback(100, "识别完成")
                logger.info("WhisperPythonASR 识别完成（faster-whisper）")
                return ASRData(segments, language=detected_language)
            else:
                # openai-whisper API：transcribe() 返回 dict
                transcribe_kwargs["word_timestamps"] = True
                logger.debug("WhisperPythonASR 使用 openai-whisper 引擎进行转写")
                result = self._model.transcribe(audio_path, **transcribe_kwargs)

                callback(80, f"检测到语言：{result.get('language', 'unknown')}，正在生成字幕...")

                segments = []
                for seg in result.get("segments", []):
                    text = seg.get("text", "").strip()
                    if not text:
                        continue
                    start_ms = int(seg["start"] * 1000)
                    end_ms = int(seg["end"] * 1000)
                    segments.append(ASRDataSeg(text, start_ms, end_ms))

                callback(100, "识别完成")
                logger.info("WhisperPythonASR 识别完成（openai-whisper）")
                return ASRData(segments, language=result.get("language"))

        finally:
            # 清理临时文件
            if not isinstance(self.audio_input, str) and 'audio_path' in dir():
                try:
                    os.unlink(audio_path)
                except Exception:
                    pass


# ==============================================================================
# 统一 ASR 管理器
# ==============================================================================

class ASRManager:
    """统一 ASR 管理器，根据 backend 参数自动选择后端。

    Args:
        audio_input: 音频文件路径
        backend: 后端名称，可选 "bcut"（默认）、"jianying"、"whisper-cpp"、"whisper-python"
        **kwargs: 传递给具体后端的参数

    Raises:
        ValueError: 未知的后端名称
        FileNotFoundError: 音频文件不存在
    """

    BACKENDS = {
        "bcut": BcutASR,
        "jianying": JianYingASR,
        "whisper-cpp": WhisperCppASR,
        "whisper-python": WhisperPythonASR,
    }

    def __init__(self, audio_input: str, backend: str = "bcut", **kwargs):
        if backend not in self.BACKENDS:
            raise ValueError(
                f"未知的后端：{backend}，可选：{', '.join(self.BACKENDS)}"
            )
        validate_file_exists(audio_input)

        logger.debug(f"ASRManager 初始化：后端={backend}，音频={audio_input}")
        cls = self.BACKENDS[backend]
        self._backend: Union[BcutASR, JianYingASR, WhisperCppASR] = cls(
            audio_input, **kwargs
        )
        self.backend_name = backend

    def run(self, callback: Optional[Callable[[int, str], None]] = None,
            timeout: int = 600) -> ASRData:
        """执行语音识别。

        Args:
            callback: 进度回调 (progress: 0-100, message: str)
            timeout: 超时时间（秒），仅在线后端有效

        Returns:
            ASRData: 识别结果
        """
        logger.debug(f"ASRManager 开始运行：{self.backend_name}")
        return self._backend.run(callback=callback, timeout=timeout)

    @classmethod
    def run_batch(cls, file_list: List[str], backend: str = "bcut",
                  callback: Optional[Callable[[int, str, Any], None]] = None,
                  **kwargs) -> Dict[str, ASRData]:
        """批量处理多个音频文件。

        Args:
            file_list: 音频文件路径列表
            backend: 后端名称
            callback: 进度回调 (index, total, filepath, ASRData)
            **kwargs: 传递给后端的参数

        Returns:
            Dict[str, ASRData]: 文件路径到识别结果的映射
        """
        results = {}
        total = len(file_list)

        logger.info(f"ASRManager 批量处理开始，共 {total} 个文件，后端={backend}")

        for idx, filepath in enumerate(file_list, 1):
            try:
                logger.info(f"批量处理 [{idx}/{total}]：{filepath}")
                manager = cls(filepath, backend=backend, **kwargs)
                asr_data = manager.run()

                if callback:
                    callback(idx, total, filepath, asr_data)

                results[filepath] = asr_data
                logger.info(f"批量处理 [{idx}/{total}] 完成")
            except Exception as e:
                logger.warning(f"批量处理 [{idx}/{total}] 失败：{filepath}，错误：{e}")
                if callback:
                    callback(idx, total, filepath, e)
                raise

        return results
