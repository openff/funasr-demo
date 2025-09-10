# CAM++ 说话人分离系统使用说明

## 概述

本项目实现了基于CAM++模型的说话人分离功能，能够从包含多个说话人的音频中分离出不同说话人的语音。

## 功能特性

- **说话人嵌入提取**: 使用CAM++模型和备用音频特征提取说话人特征
- **智能聚类分离**: 支持K-means和DBSCAN聚类算法
- **自动说话人检测**: 自动估计说话人数量
- **音频分离输出**: 将不同说话人的语音保存为独立文件
- **质量分析**: 提供分离效果的详细统计信息

## 文件结构

```
python/FunASR/
├── cam.py                    # 主程序文件
├── separated_speakers/       # 输出目录
│   ├── speaker_0.wav        # 说话人0的音频
│   └── speaker_1.wav        # 说话人1的音频
├── requirements.txt          # 依赖项
└── README_CAM.md            # 本说明文档
```

## 依赖项

### 核心依赖
- `funasr>=1.2.0` - FunASR语音处理框架
- `soundfile>=0.12.0` - 音频文件读写
- `numpy>=1.21.0` - 数值计算
- `scikit-learn>=1.3.2` - 机器学习算法

### 模型路径
- CAM++模型: `/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common`

## 安装和配置

### 1. 激活虚拟环境
```bash
cd /home/jbj/openai/python/FunASR
source funasr-venv/bin/activate
```

### 2. 安装依赖（如果需要）
```bash
pip install scikit-learn>=1.3.2
```

### 3. 验证模型路径
确保以下路径存在：
- `/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common`

## 使用方法

### 基本使用

```bash
# 激活虚拟环境
source funasr-venv/bin/activate

# 运行说话人分离
python cam.py
```

### 测试功能

```bash
# 测试模型加载
python cam.py --test-model

# 测试音频加载
python cam.py --test-audio

# 运行所有测试
python cam.py --test
```

### 程序参数配置

在 `cam.py` 中可以调整以下参数：

```python
# 初始化参数
separator = SpeakerSeparator(
    model_path="/path/to/model",     # 模型路径
    device="cpu",                    # 设备类型
    sample_rate=16000               # 采样率
)

# 分离参数
separator.window_size = 3.0         # 窗口大小（秒）
separator.hop_size = 1.5            # 跳跃大小（秒）
separator.min_segment_length = 1.0  # 最小段长度（秒）

# 聚类参数
separator.clustering_method = "kmeans"  # "kmeans" 或 "dbscan"
separator.similarity_threshold = 0.7    # 相似度阈值
```

### 自定义音频文件

修改 `main()` 函数中的音频文件路径：

```python
audio_file = "/path/to/your/audio.wav"
```

## 输出结果

### 1. 控制台输出
程序运行时会显示详细的处理信息：
- 模型加载状态
- 音频分割进度
- 说话人聚类结果
- 分离质量统计

### 2. 音频文件
分离后的音频文件保存在 `separated_speakers/` 目录：
- `speaker_0.wav` - 第一个说话人的音频
- `speaker_1.wav` - 第二个说话人的音频
- 更多说话人会生成对应的文件

### 3. 统计信息
- 检测到的说话人数量
- 各说话人的时长和占比
- 处理时间和性能指标

## 性能优化

### 参数调优建议

1. **窗口大小 (window_size)**
   - 较大值：更好的上下文信息，但可能混合多个说话人
   - 较小值：更精确的分离，但可能丢失上下文
   - 推荐：2.0-5.0秒

2. **跳跃大小 (hop_size)**
   - 应为窗口大小的1/2到2/3
   - 较小值：更多重叠，更平滑的分离
   - 较大值：更快处理，但可能丢失信息

3. **聚类方法**
   - K-means：适合已知说话人数量的情况
   - DBSCAN：适合自动检测说话人数量

### 硬件要求
- CPU：推荐4核以上
- 内存：推荐8GB以上
- 存储：确保有足够空间存储输出文件

## 故障排除

### 常见问题

1. **模型加载失败**
   ```
   ❌ CAM++模型加载失败: invalid load key, 'v'.
   ```
   - 检查模型路径是否正确
   - 确保模型文件完整（不是Git LFS占位符）

2. **音频文件读取失败**
   ```
   ❌ 音频文件读取失败
   ```
   - 检查音频文件路径
   - 确保音频格式支持（推荐WAV格式）

3. **分离效果不佳**
   - 调整窗口大小和跳跃大小
   - 尝试不同的聚类方法
   - 检查输入音频质量

### 调试模式

在代码中添加调试信息：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 技术原理

### 说话人分离流程

1. **音频预处理**
   - 转换为单声道
   - 重采样到16kHz
   - 分割为重叠窗口

2. **特征提取**
   - 使用CAM++模型提取说话人嵌入
   - 备用音频特征提取

3. **聚类分析**
   - K-means或DBSCAN聚类
   - 自动估计说话人数量

4. **音频重构**
   - 根据聚类结果分组音频段
   - 生成分离后的音频文件

### 算法特点

- **鲁棒性**: 支持多种音频格式和质量
- **自适应**: 自动调整参数以适应不同场景
- **可扩展**: 易于添加新的特征提取和聚类方法

## 扩展功能

### 自定义特征提取

```python
def custom_feature_extractor(self, audio):
    # 实现自定义特征提取
    return features
```

### 集成其他模型

```python
# 可以替换为其他说话人识别模型
self.model = YourCustomModel(model_path)
```

## 许可证

本项目基于开源许可证，请遵守相关条款。

## 联系方式

如有问题或建议，请联系开发团队。

---

**注意**: 本系统主要用于研究和开发目的，在生产环境中使用前请进行充分测试。
