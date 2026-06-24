# MediaFlow（流媒工坊）

一站式轻量音视频处理工具箱，专注于自动字幕生成。基于 FFmpeg 开发，集成 Whisper、Gradio 等现代技术栈，支持命令行与 Web 图形界面两种使用方式。

## 功能列表

### 核心功能：自动字幕

一键完成「提取音频 → 音频预处理 → ASR 语音识别 → 生成 SRT → 翻译（可选）→ 嵌入字幕」全流程，支持硬字幕（嵌入画面）和软字幕（独立轨道）。

### 语音识别（独立 ASR）

支持四种识别后端，输出 SRT / TXT / JSON 格式。

### 视频字幕

为已有字幕文件（SRT / ASS / LRC）嵌入视频，支持自定义字体、字号、颜色。

### 视频截取

基于时间戳精准截取片段，支持无损剪辑（流复制，速度快不损失画质）。

### 音频提取

从视频中提取音频轨道，支持 MP3 / WAV / FLAC / AAC 格式。

### 视频格式转换

支持 MP4 / MOV / MKV / FLV / AVI / WebM 互转，内置短视频、高清、省流量三套预设模板。

### 音频格式转换

支持 MP3 / WAV / FLAC / M4A / OGG / AAC 六种格式互转，可自定义采样率、比特率、声道数。

### 音视频合成

替换或混合视频音轨，支持无底版视频（空白画布生成视频）。

### 歌词嵌入

将 LRC 歌词写入音频元数据标签，或生成带歌词封面的音频文件。

## 安装

### 前置条件

- Python >= 3.8
- FFmpeg（需安装在系统 PATH 中）

### 安装步骤

```bash
# 1. 克隆仓库
git clone https://github.com/your-username/mediaflow.git
cd mediaflow

# 2. 安装依赖
pip install -r requirements.txt
```

## 快速开始

### 自动字幕（核心功能）

```bash
python -m src.cli auto-subtitle video.mp4 --backend whisper-python
```

### 启动 Web 图形界面

```bash
python -m src.cli webui
```

浏览器打开 http://127.0.0.1:7860 即可使用。

## CLI 使用说明

### 命令列表

| 命令 | 功能 |
|---|---|
| `auto-subtitle` | 一键视频自动加字幕 |
| `asr` | 语音识别，输出字幕文件 |
| `subtitle` | 为已有字幕文件嵌入视频 |
| `clip` | 视频截取 |
| `extract` | 音频提取 |
| `video-convert` | 视频格式转换 |
| `audio-convert` | 音频格式转换 |
| `merge` | 音视频合成 |
| `lyric` | 音频歌词嵌入 |
| `webui` | 启动 Gradio 图形界面 |

### auto-subtitle 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `video` | str（位置参数） | 必填 | 视频文件路径，支持 glob 通配符批量匹配 |
| `--backend` / `-b` | str | `bcut` | ASR 识别引擎：bcut / jianying / whisper-cpp / whisper-python |
| `--output` / `-o` | str | 自动生成 | 输出目录 |
| `--language` / `-l` | str | 自动检测 | ASR 语言代码，如 zh / en / ja |
| `--model` / `-m` | str | 后端默认 | Whisper 模型名称：tiny / base / small / medium / large，或 ggml 模型路径 |
| `--whisper-path` | str | 无 | whisper-cpp 可执行文件路径（仅 whisper-cpp 后端） |
| `--device` / `-d` | str | `auto` | 运行设备：auto / cpu / cuda / mps（仅 whisper-python 后端） |
| `--keep-temp` | bool | `False` | 保留中间临时音频文件 |
| `--word-timestamp` / `-w` | bool | `False` | 启用词级时间戳（仅 bcut / jianying 后端） |
| `--font-name` | str | `Microsoft YaHei` | 字幕字体名称 |
| `--font-size` | int | `60` | 字幕字号 |
| `--font-color` | str | `white` | 字幕颜色 |
| `--target-lang` / `-t` | str | 无 | 翻译目标语言，如：英语 / 日语 / 韩语（不指定则不翻译） |
| `--subtitle-mode` / `-sm` | str | `hard` | 字幕模式：hard（硬字幕CPU）/ hard-cuda（硬字幕GPU加速）/ soft（软字幕独立轨道） |
| `--nvenc-preset` | str | `p4` | NVENC 编码预设 p1~p7（仅 hard-cuda 模式） |
| `--denoise` | bool | `False` | 启用降噪滤镜（highpass + lowpass 过滤背景噪音） |
| `--highpass` | float | `200` | 高通滤波器频率 (Hz)，仅 --denoise 时生效 |
| `--lowpass` | float | `3000` | 低通滤波器频率 (Hz)，仅 --denoise 时生效 |
| `--normalize` | bool | `False` | 启用音量标准化（loudnorm 统一响度） |
| `--split-silence` | bool | `False` | 启用静音分割（取最长人声片段） |
| `--beam-size` | int | `5` | Whisper 束搜索宽度（1-10，越大越准但越慢） |
| `--temperature` | float | `0.0` | Whisper 解码温度（0=最确定稳定） |
| `--vad-filter` | bool | `False` | 启用 VAD 过滤（自动跳过静音段落，需 faster-whisper 后端） |
| `--temp-format` | str | `mp3` | 临时音频格式：mp3（省磁盘）/ wav |
| `--compute-type` | str | `float16` | 计算类型：float16（半精度）/ float32（全精度）/ int8（量化，需 faster-whisper） |
| `--verbose` / `-v` | bool | `False` | 开启详细日志输出 |

### 更多 CLI 示例

```bash
# 1. 自动字幕：使用 whisper-python 本地识别，medium 模型，GPU 加速
python -m src.cli auto-subtitle video.mp4 \
    --backend whisper-python \
    --model medium \
    --device cuda \
    --language zh \
    --subtitle-mode hard-cuda

# 2. 自动字幕：使用 whisper-cpp，带降噪和翻译
python -m src.cli auto-subtitle video.mp4 \
    --backend whisper-cpp \
    --whisper-path ./whisper-cli \
    --model ./ggml-medium.bin \
    --denoise \
    --target-lang 英语

# 3. 独立语音识别（不嵌入视频）
python -m src.cli asr audio.mp3 \
    --backend whisper-python \
    --model base \
    --output transcript.srt

# 4. 视频截取（00:00:10 ~ 00:01:30）
python -m src.cli clip video.mp4 --start 00:00:10 --end 00:01:30

# 5. 批量转换视频格式
python -m src.cli video-convert "*.mov" --target-format mp4 --preset hd

# 6. 提取音频
python -m src.cli extract video.mp4 --format mp3 --bitrate 320k

# 7. 音视频合成（替换原视频音轨）
python -m src.cli merge audio.mp3 --video video.mp4 --mute-original

# 8. 歌词嵌入
python -m src.cli lyric song.mp3 lyrics.lrc --mode metadata
```

## WebUI 使用

启动图形界面：

```bash
python -m src.cli webui
```

默认访问 http://127.0.0.1:7860。可用参数：

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--port` / `-p` | int | `7860` | 端口号 |
| `--host` / `-H` | str | `127.0.0.1` | 绑定地址 |
| `--share` / `-s` | bool | `False` | 创建公开共享链接（Gradio 内网穿透） |

WebUI 包含 9 个功能标签页：自动字幕、语音识别、视频字幕、视频截取、音频提取、视频转换、音频转换、音视频合成、歌词嵌入。

## ASR 后端对比

| 后端 | 类型 | 联网 | GPU | 特点 |
|---|---|---|---|---|
| bcut | 在线 API | 需要 | 无 | 免费，依赖必剪软件 |
| jianying | 在线 API | 需要 | 无 | 免费，依赖剪映软件 |
| whisper-python | 本地 | 不需要 | 支持 CUDA | 自动检测 faster-whisper 获得更高性能，推荐 GPU |
| whisper-cpp | 本地 | 不需要 | CPU 优化好 | 轻量，无需 Python ML 生态 |

## V2.0 优化特性

- 音频预处理：降噪（highpass + lowpass 滤镜）、音量标准化（loudnorm）、静音分割
- Whisper 解码参数调优：beam_size、temperature、VAD 过滤、compute_type
- int8 量化支持（faster-whisper）
- MP3 临时文件节省磁盘（相比 WAV 节省约 90%）
- NVENC 硬编码加速（hard-cuda 模式）
- 翻译流水线：支持将识别结果翻译为多国语言

## 硬件要求

- **推荐**：NVIDIA GPU（CUDA），用于 whisper-python 后端加速
- **最低**：无 GPU 也可用 CPU 运行，推荐使用 whisper-cpp 后端获得更好 CPU 性能

## 常见问题

**Q：如何安装 FFmpeg？**

A：从 [FFmpeg 官网](https://ffmpeg.org/download.html) 下载对应系统版本，将可执行文件所在目录添加到系统 PATH 环境变量。

**Q：Whisper 模型下载慢怎么办？**

A：whisper-python 会自动下载模型。如果网络受限，可手动下载模型文件放入缓存目录（Windows: `%USERPROFILE%\.cache\whisper`，Linux: `~/.cache/whisper`）。

**Q：bcut / jianying 后端报错？**

A：这两个后端依赖对应软件的 API。bcut 需要安装必剪，jianying 需要安装剪映。如无对应软件，建议切换至 whisper-python 或 whisper-cpp 后端。

**Q：如何处理多个视频？**

A：所有命令都支持 glob 通配符批量匹配，例如 `python -m src.cli auto-subtitle "*.mp4"`。

**Q：输出文件在哪里？**

A：默认输出到视频文件同级的 `output/` 目录，可通过 `--output` 参数自定义。

## License

MIT
