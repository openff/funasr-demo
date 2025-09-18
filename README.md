# FunASR 实时语音识别与会议总结系统

<div align="center">

![FunASR Logo](https://img.shields.io/badge/FunASR-实时语音识别-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-green?style=for-the-badge&logo=python)
![WebSocket](https://img.shields.io/badge/WebSocket-实时通信-orange?style=for-the-badge)
![AI](https://img.shields.io/badge/AI-Qwen2.5-red?style=for-the-badge)

**基于 FunASR 的实时语音识别和智能会议总结系统**

[功能特性](#功能特性) • [快速开始](#快速开始) • [使用指南](#使用指南) • [项目结构](#项目结构) • [配置说明](#配置说明)

</div>

## 📋 项目简介

本项目是一个基于 **FunASR** 的实时语音识别和智能会议总结系统，集成了多项先进的 AI 技术，为用户提供完整的语音处理解决方案。系统支持实时语音转录、说话人识别、智能摘要生成和会议总结等功能。

### 🎯 核心价值

- **实时性**：毫秒级语音识别响应
- **智能化**：AI 驱动的摘要和总结
- **易用性**：Web 界面，开箱即用
- **准确性**：多模型融合，识别精度高
- **完整性**：从语音到总结的全流程解决方案

## 🏗️ 技术架构

### 核心技术栈

- **语音识别**: FunASR Paraformer (阿里达摩院)
- **语音活动检测**: FSMN-VAD
- **标点预测**: CT-PUNC
- **说话人识别**: CamPPlus + 3D-Speaker
- **文本摘要**: Qwen2.5-1.5B-Instruct
- **实时通信**: WebSocket
- **前端**: HTML5 + JavaScript + Web Audio API
- **后端**: Python + AsyncIO

### 系统架构图

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web 客户端    │    │  WebSocket 服务  │    │   AI 模型层     │
│                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ 音频采集    │ │◄──►│ │ 音频处理    │ │◄──►│ │ FunASR      │ │
│ │ 实时显示    │ │    │ │ 流式识别    │ │    │ │ VAD/CT      │ │
│ │ 用户交互    │ │    │ │ 说话人识别  │ │    │ │ Speaker     │ │
│ └─────────────┘ │    │ │ 摘要生成    │ │    │ │ Qwen2.5     │ │
└─────────────────┘    │ └─────────────┘ │    │ └─────────────┘ │
                       └─────────────────┘    └─────────────────┘
```

## ✨ 功能特性

### 🎤 实时语音转录
- **流式语音识别**：基于 FunASR Paraformer 模型
- **语音活动检测**：FSMN-VAD 自动检测语音片段
- **标点预测**：CT-PUNC 模型自动添加标点符号
- **多格式支持**：支持 WAV、MP3、FLAC 等音频格式

### 👥 说话人识别
- **实时说话人分离**：基于 CamPPlus 模型
- **增强说话人识别**：K-means 聚类优化
- **多说话人支持**：自动识别和区分不同说话人
- **说话人标记**：实时显示说话人信息

### 📊 智能摘要
- **阶段性摘要**：实时生成对话摘要
- **AI 驱动**：基于 Qwen2.5 大语言模型
- **内容精炼**：自动提取关键信息
- **格式化输出**：结构化摘要展示

### 📋 会议总结 (新功能)
- **二次汇总**：基于多个摘要片段的智能整合
- **结构化报告**：包含会议概览、主要议题、关键决策等
- **自动保存**：会议总结自动保存到文件
- **完整性保证**：确保重要信息无遗漏

### 🌐 Web 界面
- **现代化设计**：响应式 Web 界面
- **实时显示**：语音识别结果实时展示
- **操作简便**：一键开始/停止录音
- **多功能面板**：摘要、总结、统计信息

## 🚀 快速开始

### 环境要求

- **Python**: 3.8+
- **操作系统**: Linux / macOS / Windows
- **内存**: 建议 8GB+
- **存储**: 建议 20GB+ (用于模型文件)
- **浏览器**: Chrome 88+ / Firefox 85+ / Safari 14+
- **网络**: 支持 WebSocket 连接

### 安装步骤

#### 1. 克隆项目
```bash
git clone <repository-url>
cd python/FunASR
```

#### 2. 创建虚拟环境
```bash
python -m venv funasr-venv
source funasr-venv/bin/activate  # Linux/macOS
# 或
funasr-venv\Scripts\activate     # Windows
```

#### 3. 安装依赖
```bash
# 安装核心依赖
pip install -r requirements.txt

# 安装 WebSocket 服务依赖
pip install -r webstream/requirements.txt
```

#### 4. 下载模型文件
```bash
# 创建模型目录
mkdir -p /home/jbj/openai/modle/funasr

# 下载 FunASR 模型 (需要根据实际情况调整路径)
# - paraformer-zh-streaming (ASR模型)
# - fsmn-vad (VAD模型)
# - ct-punc (标点预测模型)
# - speech_campplus_speaker-diarization_common (说话人识别模型)
# - speech_campplus_sv_zh-cn_16k-common (说话人向量模型)

# 下载 Qwen2.5 模型
# - Qwen2.5-1.5B-Instruct (文本摘要模型)
```

#### 5. 启动服务
```bash
cd webstream
python websocket_server.py
```

#### 6. 打开客户端
在浏览器中打开 `webstream/index.html` 文件

## 📖 使用指南

### 基本操作流程

1. **启动服务器**
   ```bash
   cd webstream
   python websocket_server.py
   ```

2. **打开 Web 界面**
   - 在浏览器中打开 `index.html`
   - 确保使用 HTTPS 或 localhost 访问

3. **连接服务器**
   - 点击"连接服务器"按钮
   - 等待连接成功提示

4. **开始录音**
   - 点击"开始录音"按钮
   - 授权麦克风访问权限
   - 开始说话，查看实时转录结果

5. **生成摘要**
   - 在对话过程中点击"生成摘要"
   - 查看阶段性摘要结果

6. **会议总结**
   - 会议结束后点击"会议总结"
   - 获取完整的会议总结报告

### 高级功能

#### 自定义配置
```python
# 修改 websocket_server.py 中的配置
server = EnhancedWebSocketASRServer(
    asr_model_path="your/asr/model/path",
    vad_model_path="your/vad/model/path",
    host="0.0.0.0",
    port=8765
)
```

#### 批量处理
```bash
# 使用命令行工具进行批量处理
python batch_process.py --input_dir /path/to/audio --output_dir /path/to/results
```

## 📁 项目结构

```
python/FunASR/
├── README.md                    # 项目说明文档
├── requirements.txt             # 核心依赖
├── .gitignore                  # Git 忽略规则
├── webstream/                  # WebSocket 服务模块
│   ├── websocket_server.py     # 主服务器文件
│   ├── qwen25_model.py         # Qwen2.5 模型封装
│   ├── enhanced_speaker_recognition.py  # 增强说话人识别
│   ├── index.html              # Web 客户端界面
│   ├── app.js                  # 客户端 JavaScript
│   ├── requirements.txt        # WebSocket 服务依赖
│   ├── doc/                    # 文档目录
│   │   ├── MEETING_SUMMARY_GUIDE.md      # 会议总结使用指南
│   │   ├── IMPLEMENTATION_SUMMARY.md     # 实现总结
│   │   └── ...                 # 其他技术文档
│   ├── test/                   # 测试文件
│   │   ├── test_meeting_summary.py       # 会议总结功能测试
│   │   ├── demo_meeting_summary.py       # 演示脚本
│   │   └── ...                 # 其他测试文件
│   └── output/                 # 输出文件目录
├── 3D-Speaker-main/            # 3D-Speaker 说话人识别
├── qwen2.5-1.5b/              # Qwen2.5 模型相关
├── output/                     # 全局输出目录
└── ...                        # 其他模块和文件
```

## ⚙️ 配置说明

### 服务器配置

#### 基本配置
```python
# websocket_server.py
class EnhancedWebSocketASRServer:
    def __init__(self,
                 asr_model_path="/path/to/paraformer-zh-streaming",
                 vad_model_path="/path/to/fsmn-vad", 
                 punc_model_path="/path/to/ct-punc",
                 speaker_model_path="/path/to/speech_campplus_speaker-diarization_common",
                 output_dir="./output",
                 host="172.25.2.118",
                 port=8765,
                 device="cpu"):
```

#### 模型路径配置
确保以下模型文件存在：
- **ASR 模型**: `/home/jbj/openai/modle/funasr/paraformer-zh-streaming`
- **VAD 模型**: `/home/jbj/openai/modle/funasr/fsmn-vad`
- **标点模型**: `/home/jbj/openai/modle/funasr/ct-punc`
- **说话人模型**: `/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common`
- **Qwen2.5 模型**: `/home/jbj/openai/modle/txtModle/Qwen2.5-1.5B-Instruct`

### 客户端配置

#### WebSocket 连接
```javascript
// app.js
const serverUrl = "ws://172.25.2.118:8765";  // 修改为实际服务器地址
```

#### 音频参数
```javascript
// 音频配置
this.sampleRate = 16000;  // 采样率
this.channels = 1;        // 声道数
this.chunkSize = 1024;    // 音频块大小
```

## 🔧 故障排除

### 常见问题

#### 1. 连接失败
**问题**: WebSocket 连接失败
**解决方案**:
- 检查服务器是否启动
- 确认防火墙设置
- 验证 IP 地址和端口

#### 2. 麦克风权限
**问题**: 无法访问麦克风
**解决方案**:
- 使用 HTTPS 或 localhost 访问
- 检查浏览器麦克风权限设置
- 尝试刷新页面重新授权

#### 3. 模型加载失败
**问题**: 模型文件加载错误
**解决方案**:
- 检查模型文件路径
- 确认模型文件完整性
- 检查磁盘空间

#### 4. 识别效果差
**问题**: 语音识别准确率低
**解决方案**:
- 确保环境安静
- 调整麦克风音量
- 检查音频质量

### 日志查看
```bash
# 查看服务器日志
tail -f webstream/output/websocket_server.log

# 查看错误日志
tail -f webstream/output/websocket_server_error.log
```

## 🧪 测试

### 运行测试
```bash
# 功能测试
cd webstream
python test/test_meeting_summary.py

# 演示脚本
python test/demo_meeting_summary.py

# 服务器测试
python test/test_enhanced_server.py
```

### 性能测试
```bash
# 压力测试
python test/stress_test.py

# 延迟测试
python test/latency_test.py
```

## 🚀 部署指南

### 生产环境部署

#### 1. 系统要求
- **CPU**: 4核心以上
- **内存**: 16GB+
- **存储**: SSD 50GB+
- **网络**: 稳定的网络连接

#### 2. 服务器配置
```bash
# 使用 systemd 管理服务
sudo cp scripts/funasr.service /etc/systemd/system/
sudo systemctl enable funasr
sudo systemctl start funasr
```

#### 3. 负载均衡
```nginx
# Nginx 配置示例
upstream funasr_backend {
    server 127.0.0.1:8765;
    server 127.0.0.1:8766;
}

server {
    listen 80;
    server_name your-domain.com;

    location /ws {
        proxy_pass http://funasr_backend;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

### Docker 部署

#### 1. 构建镜像
```bash
# 构建 Docker 镜像
docker build -t funasr-server .

# 运行容器
docker run -d \
  --name funasr-server \
  -p 8765:8765 \
  -v /path/to/models:/app/models \
  funasr-server
```

#### 2. Docker Compose
```yaml
version: '3.8'
services:
  funasr-server:
    build: .
    ports:
      - "8765:8765"
    volumes:
      - ./models:/app/models
      - ./output:/app/output
    environment:
      - DEVICE=cpu
      - LOG_LEVEL=INFO
```

## 📊 性能优化

### 模型优化
- **量化**: 使用 INT8 量化减少内存占用
- **并行**: 多进程处理提高吞吐量
- **缓存**: 模型预加载和结果缓存

### 系统优化
- **内存管理**: 及时释放音频缓冲区
- **网络优化**: WebSocket 连接池管理
- **存储优化**: 定期清理临时文件

## 🔒 安全考虑

### 数据安全
- **传输加密**: 使用 WSS (WebSocket Secure)
- **数据脱敏**: 敏感信息自动过滤
- **访问控制**: IP 白名单和认证机制

### 隐私保护
- **本地处理**: 音频数据本地处理，不上传云端
- **数据清理**: 自动清理临时音频文件
- **用户控制**: 用户可控制数据保存策略

## 📡 API 文档

### WebSocket API

#### 连接
```javascript
const ws = new WebSocket('ws://localhost:8765');
```

#### 消息格式

##### 1. 音频数据发送
```json
{
  "type": "audio_data",
  "data": "base64_encoded_audio",
  "timestamp": "2025-09-18T07:00:00.000Z"
}
```

##### 2. 请求摘要
```json
{
  "type": "request_summary",
  "timestamp": "2025-09-18T07:00:00.000Z"
}
```

##### 3. 请求会议总结
```json
{
  "type": "request_meeting_summary",
  "timestamp": "2025-09-18T07:00:00.000Z"
}
```

#### 响应格式

##### 1. 识别结果
```json
{
  "type": "recognition_result",
  "text": "识别的文本内容",
  "speaker_id": 0,
  "timestamp": "2025-09-18T07:00:00.000Z",
  "is_final": false
}
```

##### 2. 摘要结果
```json
{
  "type": "summary_result",
  "summary": "生成的摘要内容",
  "timestamp": "2025-09-18T07:00:00.000Z"
}
```

##### 3. 会议总结结果
```json
{
  "type": "meeting_summary_result",
  "meeting_summary": "完整的会议总结报告",
  "timestamp": "2025-09-18T07:00:00.000Z"
}
```

### REST API (计划中)

#### 批量处理接口
```bash
POST /api/v1/transcribe
Content-Type: multipart/form-data

# 上传音频文件进行批量转录
curl -X POST \
  -F "audio=@meeting.wav" \
  -F "options={\"enable_summary\":true}" \
  http://localhost:8765/api/v1/transcribe
```

## 🤝 贡献指南

### 开发环境设置
1. Fork 项目
2. 创建功能分支: `git checkout -b feature/new-feature`
3. 提交更改: `git commit -am 'Add new feature'`
4. 推送分支: `git push origin feature/new-feature`
5. 创建 Pull Request

### 代码规范
- 遵循 PEP 8 Python 代码规范
- 添加适当的注释和文档
- 编写单元测试
- 更新相关文档

### 问题报告
请使用 GitHub Issues 报告问题，包含：
- 详细的问题描述
- 复现步骤
- 环境信息
- 错误日志

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

- [FunASR](https://github.com/alibaba-damo-academy/FunASR) - 语音识别核心引擎
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) - 文本摘要模型
- [ModelScope](https://modelscope.cn/) - 模型托管平台
- [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker) - 说话人识别

## 📞 联系方式

- **项目维护者**: AI Assistant
- **技术支持**: 查看项目 Issues
- **文档**: [项目文档](webstream/doc/)

---

<div align="center">

**⭐ 如果这个项目对您有帮助，请给我们一个 Star！⭐**

</div>
