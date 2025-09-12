# FunASR WebSocket 增强实时语音识别系统

基于WebSocket的FunASR增强实时语音识别系统，集成了语音活动检测(VAD)、说话人识别、连接时序分类标点预测(CT)和会话摘要生成功能。

## 🚀 功能特性

### 核心功能
- 🎤 **实时语音识别 (ASR)**: 基于Paraformer-zh-streaming模型的流式语音识别
- 🔊 **语音活动检测 (VAD)**: 使用FSMN-VAD模型检测语音活动
- 👥 **说话人识别**: 使用speech_campplus_speaker-diarization_common模型进行实时说话人分离
- 📝 **标点预测 (CT)**: 使用CT-PUNC模型进行连接时序分类标点预测
- 📊 **会话摘要**: 对整个会话的转录内容进行智能摘要生成

### 界面功能
- 🌐 基于WebSocket的实时通信
- 📱 响应式Web界面
- 💾 音频和转录结果自动保存
- 🎨 说话人可视化区分
- 📋 一键生成会话摘要

## 📋 系统要求

### 后端依赖
```bash
pip install numpy websockets funasr
```

### 前端要求
- 现代浏览器（支持WebRTC和WebSocket）
- 麦克风权限

## 🚀 快速开始

### 1. 安装依赖
```bash
# 安装Python依赖
pip install numpy websockets funasr

# 确保FunASR模型已下载到指定路径
# 默认路径: /home/jbj/openai/modle/funasr/paraformer-zh-streaming
```

### 2. 启动系统
```bash
# 方式1: 使用启动脚本（推荐）
python start_system.py

# 方式2: 分别启动服务
python websocket_server.py &
python http_server.py
```

### 3. 访问前端界面
打开浏览器访问: http://localhost:8000/index.html

### 4. 开始使用
1. 点击"连接服务器"建立WebSocket连接
2. 点击"开始录音"开始语音识别
3. 说话，实时查看识别结果
4. 点击"停止录音"结束识别

## 📁 文件结构

```
webstream/
├── websocket_server.py    # WebSocket服务器
├── http_server.py         # HTTP文件服务器
├── start_system.py        # 系统启动脚本
├── index.html            # 前端HTML界面
├── app.js                # 前端JavaScript逻辑
├── output/               # 输出目录（自动创建）
│   ├── recording_*.wav   # 音频文件
│   └── transcript_*.txt  # 转录文件
└── README.md             # 说明文档
```

## ⚙️ 配置选项

### WebSocket服务器配置
```bash
python websocket_server.py \
    --model /path/to/funasr/model \
    --output ./output \
    --host localhost \
    --port 8765
```

### HTTP服务器配置
```bash
python http_server.py \
    --host localhost \
    --port 8000
```

### 系统启动脚本配置
```bash
python start_system.py \
    --model /path/to/funasr/model \
    --output ./output \
    --ws-host localhost \
    --ws-port 8765 \
    --http-host localhost \
    --http-port 8000
```

## 🔧 技术架构

### 后端架构
- **WebSocket服务器**: 基于`websockets`库，处理客户端连接和音频数据
- **FunASR集成**: 保持原有的流式识别逻辑和配置
- **音频处理**: PCM 16kHz 单声道音频处理
- **文件保存**: 自动保存WAV音频文件和TXT转录文件

### 前端架构
- **音频采集**: 使用Web Audio API和ScriptProcessor
- **WebSocket通信**: 实时双向通信
- **Base64编码**: 音频数据编码传输
- **响应式界面**: 现代化CSS设计

### 通信协议
```json
// 前端发送音频数据
{
  "type": "audio_data",
  "data": "base64_encoded_audio",
  "timestamp": "2024-01-01T12:00:00.000Z"
}

// 后端返回识别结果
{
  "type": "recognition_result",
  "text": "识别的文本内容",
  "timestamp": "2024-01-01T12:00:00.000Z",
  "is_final": false
}
```

## 📊 性能优化

### 音频配置
- **采样率**: 16kHz（与FunASR模型匹配）
- **声道数**: 单声道
- **块大小**: 1024样本（约64ms）
- **流式处理**: 600ms音频块处理

### 网络优化
- **Base64编码**: 高效的二进制数据传输
- **WebSocket**: 低延迟实时通信
- **心跳机制**: 保持连接稳定

## 🐛 故障排除

### 常见问题

1. **模型加载失败**
   - 检查模型路径是否正确
   - 确保FunASR依赖已正确安装

2. **WebSocket连接失败**
   - 检查服务器是否启动
   - 确认端口未被占用
   - 检查防火墙设置

3. **麦克风权限问题**
   - 确保浏览器已授权麦克风权限
   - 使用HTTPS协议（生产环境）

4. **音频质量问题**
   - 检查麦克风设备
   - 调整音频增益设置
   - 减少背景噪音

### 调试模式
```bash
# 启用详细日志
python websocket_server.py --verbose

# 查看浏览器控制台日志
# F12 -> Console
```

## 🔒 安全考虑

- **CORS配置**: HTTP服务器支持跨域访问
- **输入验证**: 服务器端验证音频数据格式
- **错误处理**: 完善的异常处理机制
- **资源限制**: 防止内存泄漏和资源滥用

## 📈 扩展功能

### 可扩展特性
- **多客户端支持**: 同时处理多个WebSocket连接
- **音频格式支持**: 可扩展支持更多音频格式
- **识别结果后处理**: 可添加文本处理和分析
- **数据库集成**: 可保存识别结果到数据库

### 部署建议
- **生产环境**: 使用HTTPS和WSS协议
- **负载均衡**: 支持多实例部署
- **监控告警**: 添加系统监控和日志

## 📝 更新日志

### v1.0.0 (2024-01-01)
- 初始版本发布
- 基础WebSocket实时语音识别功能
- Web前端界面
- 音频文件保存功能

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 📄 许可证

本项目基于MIT许可证开源。
