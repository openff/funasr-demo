# FunASR 说话人识别 (Speaker Diarization) 工具

这是一个基于FunASR speech_campplus_speaker-diarization_common模型的说话人识别工具，可以在音频文件中识别不同的说话人并标记他们的时间段。

## 功能特性

- 🎙️ **说话人识别**: 自动识别音频中的不同说话人
- ⏰ **时间标记**: 精确标记每个说话人的开始和结束时间
- 📊 **统计分析**: 提供每个说话人的片段数量和总时长统计
- 💾 **结果保存**: 支持将结果保存到文件
- 🔧 **灵活配置**: 支持本地模型和在线模型，可指定先验说话人数量

## 安装要求

### 环境准备
```bash
cd /home/jbj/openai/python/FunASR
source funasr-venv/bin/activate
```

### 依赖包
脚本会自动检查并提示安装以下依赖：
- modelscope
- funasr
- backports.zoneinfo (Python 3.8)
- addict
- datasets
- simplejson
- sortedcontainers
- hdbscan

## 使用方法

### 基本用法
```bash
python speaker-audio.py <音频文件路径>
```

### 指定说话人数量（推荐）
```bash
python speaker-audio.py <音频文件路径> --speakers 2
```

### 保存结果到文件
```bash
python speaker-audio.py <音频文件路径> --speakers 2 --output result.txt
```

### 使用在线模型
```bash
python speaker-audio.py <音频文件路径> --model-path ""
```

### 详细日志模式
```bash
python speaker-audio.py <音频文件路径> --verbose
```

## 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `audio_file` | 必需 | - | 输入音频文件路径 |
| `--model-path` | 可选 | `/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common` | 本地模型路径 |
| `--speakers` | 可选 | - | 先验说话人数量，提供此参数可获得更准确的结果 |
| `--device` | 可选 | `cpu` | 计算设备 (`cpu` 或 `cuda`) |
| `--output` | 可选 | - | 输出文件路径 |
| `--verbose` | 可选 | - | 显示详细日志信息 |

## 使用示例

### 示例1：使用示例音频文件
```bash
python speaker-audio.py /home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav --speakers 2
```

### 示例2：处理自定义音频并保存结果
```bash
python speaker-audio.py /path/to/your/audio.wav --speakers 3 --output speaker_analysis.txt
```

### 示例3：使用GPU加速（如果可用）
```bash
python speaker-audio.py /path/to/your/audio.wav --device cuda --verbose
```
## 文档结构
```bash
/home/jbj/openai/python/FunASR/
├── speaker-audio.py                    # 主要脚本
├── README_speaker_diarization.md       # 使用文档
├── test_speaker_diarization.py         # 测试脚本
├── speaker_result.txt                  # 示例输出文件
├── speaker_diarization.log            # 日志文件
└── funasr-venv/                       # 虚拟环境
```
## 输出格式

### 控制台输出
```
🎙️ 说话人识别结果
============================================================
👥 检测到 2 个说话人

说话人0: 0.1秒 - 23.8秒
说话人1: 24.1秒 - 32.2秒
说话人1: 32.5秒 - 34.7秒
说话人0: 34.7秒 - 41.0秒
说话人1: 41.0秒 - 48.6秒
说话人0: 48.6秒 - 51.6秒

============================================================
📊 按说话人汇总:
说话人0: 3个片段, 总时长: 33.1秒
说话人1: 3个片段, 总时长: 17.9秒
============================================================
```

### 文件输出
如果指定了 `--output` 参数，结果会以相同格式保存到指定文件中。

## 支持的音频格式

- WAV (推荐)
- MP3
- FLAC
- M4A
- 其他常见音频格式

## 性能说明

- **处理速度**: 取决于音频长度和硬件性能
- **内存使用**: 模型加载需要约1-2GB内存
- **准确性**: 提供先验说话人数量可显著提高识别准确性

## 故障排除

### 常见问题

1. **模块导入错误**
   ```
   解决方案: 确保在正确的虚拟环境中运行脚本
   source funasr-venv/bin/activate
   ```

2. **模型下载失败**
   ```
   解决方案: 检查网络连接，或使用本地模型路径
   ```

3. **音频文件不存在**
   ```
   解决方案: 检查音频文件路径是否正确
   ```

4. **内存不足**
   ```
   解决方案: 关闭其他程序释放内存，或使用较短的音频文件
   ```

## 技术细节

- **模型**: speech_campplus_speaker-diarization_common
- **框架**: ModelScope + FunASR
- **算法**: CAM++ + 聚类算法
- **支持语言**: 中文（主要）、英文

## 更新日志

- **v1.0.0** (2025-09-10): 初始版本发布
  - 基本说话人识别功能
  - 支持本地和在线模型
  - 命令行界面
  - 结果保存功能

## 许可证

本工具基于ModelScope和FunASR开源项目构建，遵循相应的开源许可证。

## 联系方式

如有问题或建议，请联系开发团队。

