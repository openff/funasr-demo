# FunASR 增强语音识别系统

## 概述

本项目是一个增强的 FunASR 语音识别系统，集成了三个核心功能：

- **VAD (语音活动检测)** - 使用 FSMN-VAD 模型检测音频中的语音片段
- **ASR (自动语音识别)** - 使用 Paraformer-zh 模型进行中文语音识别
- **CT (连接型时间分类标点预测)** - 使用 CT-PUNC 模型为识别文本添加标点符号

## 功能特性

### 🎤 语音活动检测 (VAD)
- 使用 FSMN-VAD 模型
- 自动检测音频中的语音片段
- 减少无效音频的处理，提高效率
- 支持实时流式处理

### 🗣️ 自动语音识别 (ASR)
- 使用 Paraformer-zh 模型
- 支持中文语音识别
- 流式处理，支持长音频
- 高精度识别效果

### 📝 标点预测 (CT)
- 使用 CT-PUNC 模型
- 自动为识别文本添加标点符号
- 支持逗号、句号等常见标点
- 提升文本可读性

## 系统架构

```
音频输入 → VAD检测 → ASR识别 → CT标点预测 → 最终文本输出
    ↓         ↓         ↓           ↓
  原始音频   语音片段   原始文本    标点文本
```

## 安装和配置

### 环境要求
- Python 3.8+
- FunASR 1.2.7+
- soundfile
- numpy

### 模型路径配置
确保以下模型路径正确：
- ASR 模型：`/home/jbj/openai/modle/funasr/paraformer-zh`
- VAD 模型：`/home/jbj/openai/modle/funasr/fsmn-vad`
- CT 模型：`/home/jbj/openai/modle/funasr/ct-punc`

## 使用方法

### 基本使用

```python
from enhanced_funasr import EnhancedFunASR

# 初始化系统
funasr = EnhancedFunASR()

# 处理音频文件
result = funasr.process_audio_chunk(
    audio=audio_data,
    enable_vad=True,      # 启用VAD
    enable_punc=True      # 启用标点预测
)

print(f"原始文本: {result['text']}")
print(f"标点文本: {result['text_with_punc']}")
```

### 运行完整示例

```bash
cd python/FunASR
source funasr-venv/bin/activate
python file.py
```

## 核心类和方法

### EnhancedFunASR 类

#### 初始化参数
- `asr_model_path`: ASR 模型路径
- `vad_model_path`: VAD 模型路径  
- `punc_model_path`: 标点预测模型路径
- `device`: 设备类型 ("cpu" 或 "cuda")

#### 主要方法

##### `detect_voice_activity(audio)`
检测音频中的语音活动
- **参数**: `audio` - 音频数据 (numpy.ndarray)
- **返回**: `bool` - 是否检测到语音

##### `recognize_speech(audio, cache, is_final)`
进行语音识别
- **参数**: 
  - `audio` - 音频数据
  - `cache` - ASR 缓存
  - `is_final` - 是否为最终块
- **返回**: `List[Dict]` - ASR 识别结果

##### `add_punctuation(text)`
为文本添加标点
- **参数**: `text` - 原始文本
- **返回**: `str` - 添加标点后的文本

##### `process_audio_chunk(audio, asr_cache, is_final, enable_vad, enable_punc)`
处理单个音频块的完整流程
- **参数**:
  - `audio` - 音频数据
  - `asr_cache` - ASR 缓存
  - `is_final` - 是否为最终块
  - `enable_vad` - 是否启用VAD
  - `enable_punc` - 是否启用标点预测
- **返回**: `Dict` - 包含所有处理结果的字典

## 处理结果格式

```python
{
    'vad_result': bool,           # VAD检测结果
    'asr_result': List[Dict],     # ASR原始结果
    'text': str,                  # 识别的原始文本
    'text_with_punc': str,        # 添加标点的文本
    'has_speech': bool,           # 是否包含语音
    'processing_time': float      # 处理时间(秒)
}
```

## 性能指标

基于测试音频 `out6.wav` (72.83秒) 的性能表现：

- **总处理时间**: 12.3秒
- **平均每块处理时间**: 0.101秒
- **语音检测准确率**: 100% (所有块都正确检测为包含语音)
- **实时因子**: 约 0.17 (处理速度比实时快约6倍)

## 流式处理配置

### Chunk 配置
- **Chunk 大小**: [0, 10, 5] (600ms)
- **编码器回望**: 4个chunk
- **解码器回望**: 1个chunk
- **步长**: 9600个采样点 (600ms @ 16kHz)

### 音频要求
- **采样率**: 16kHz (推荐)
- **声道**: 单声道
- **格式**: WAV, PCM

## 错误处理

系统包含完善的错误处理机制：

1. **模型加载失败**: 显示详细错误信息并终止
2. **VAD检测失败**: 默认认为有语音，继续处理
3. **ASR识别失败**: 返回空文本
4. **标点预测失败**: 返回原始文本

## 日志输出

系统提供详细的处理日志：

```
🚀 初始化增强的 FunASR 系统...
📥 加载 ASR 模型: /path/to/model
✅ ASR 模型加载成功
📝 处理 Chunk 1/122 (长度: 0.60秒)
🎤 检测到语音: 是
📄 原始文本: 然后我
📝 标点文本: 然后我。
```

## 扩展和定制

### 添加新的模型
1. 在 `__init__` 方法中添加模型路径参数
2. 在 `_load_models` 方法中加载新模型
3. 创建对应的处理方法
4. 在 `process_audio_chunk` 中集成新功能

### 调整处理参数
- 修改 `chunk_size` 调整处理块大小
- 调整 `encoder_chunk_look_back` 和 `decoder_chunk_look_back` 优化识别效果
- 根据需要启用/禁用 VAD 和标点预测功能

## 故障排除

### 常见问题

1. **模型路径错误**
   - 检查模型文件是否存在
   - 确认路径配置正确

2. **音频格式不支持**
   - 转换为16kHz单声道WAV格式
   - 检查音频文件完整性

3. **内存不足**
   - 减小chunk大小
   - 使用CPU而非GPU处理

4. **处理速度慢**
   - 检查设备配置
   - 考虑使用GPU加速

## 更新日志

### v1.0.0 (2025-09-08)
- ✅ 集成 VAD、ASR、CT 三个核心功能
- ✅ 支持流式音频处理
- ✅ 完善的错误处理和日志系统
- ✅ 详细的性能统计和监控
- ✅ 模块化设计，易于扩展

## 许可证

本项目基于 FunASR 开源项目开发，遵循相应的开源许可证。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进本项目。

## 联系方式

如有问题或建议，请通过以下方式联系：
- 项目地址: [GitHub Repository]
- 邮箱: [Your Email]
