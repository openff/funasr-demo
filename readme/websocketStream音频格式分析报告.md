# FunASR WebSocket实时语音转录系统音频格式深度技术分析报告

## 1. 音频数据流转链路分析

### 1.1 完整数据流链路追踪

```
浏览器麦克风 → Web Audio API → ScriptProcessor → Float32Array → Base64编码 
    ↓
WebSocket传输 → Python服务端 → Base64解码 → numpy.float32 → FunASR模型
    ↓
识别结果 → WebSocket返回 → 前端显示 + 本地文件保存
```

### 1.2 前端音频采集实现分析 (app.js)

#### 1.2.1 音频配置参数
```javascript
// 核心音频参数配置
this.sampleRate = 16000;    // 16kHz采样率
this.channels = 1;          // 单声道
this.chunkSize = 1024;      // 音频块大小：1024样本 ≈ 64ms
```

#### 1.2.2 麦克风采集实现
```javascript
// getUserMedia配置
this.mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
        sampleRate: this.sampleRate,     // 16000Hz
        channelCount: this.channels,     // 1声道
        echoCancellation: true,          // 回声消除
        noiseSuppression: true,          // 噪声抑制
        autoGainControl: true            // 自动增益控制
    }
});
```

#### 1.2.3 音频处理器配置
```javascript
// ScriptProcessor配置（已弃用但兼容性最好）
const processor = this.audioContext.createScriptProcessor(
    this.chunkSize,    // 1024样本缓冲区
    this.channels,     // 1个输入声道
    this.channels      // 1个输出声道
);

// 音频处理回调
processor.onaudioprocess = (event) => {
    const inputBuffer = event.inputBuffer;
    const audioData = inputBuffer.getChannelData(0); // Float32Array
    this.sendAudioData(audioData);
};
```

#### 1.2.4 数据编码传输
```javascript
sendAudioData(audioData) {
    // Float32Array → ArrayBuffer → Base64
    const buffer = new ArrayBuffer(audioData.length * 4); // 4字节/样本
    const view = new Float32Array(buffer);
    view.set(audioData);
    
    const base64Data = this.arrayBufferToBase64(buffer);
    
    const message = {
        type: "audio_data",
        data: base64Data,
        timestamp: new Date().toISOString()
    };
    
    this.websocket.send(JSON.stringify(message));
}
```

### 1.3 后端音频接收处理分析 (websocket_server.py)

#### 1.3.1 音频参数配置
```python
# 音频参数配置
self.sample_rate = 16000      # 16kHz采样率
self.channels = 1             # 单声道
self.dtype = np.float32       # 音频数据类型

# 流式处理配置（已修改为3秒）
self.chunk_size_config = [0, 50, 5]  # [0, 50, 5] 3000ms (3秒)
self.chunk_stride = self.chunk_size_config[1] * 960  # 48000样本 = 3秒
```

#### 1.3.2 WebSocket数据接收解码
```python
if data.get("type") == "audio_data":
    # 解码音频数据
    audio_base64 = data.get("data", "")
    if audio_base64:
        # Base64解码
        audio_bytes = base64.b64decode(audio_base64)
        # 转换为numpy数组
        audio_data = np.frombuffer(audio_bytes, dtype=np.float32)
```

#### 1.3.3 音频缓冲和流式处理
```python
async def _process_audio_chunk(self, client_id: str, audio_data: np.ndarray):
    # 添加到音频缓冲区
    client_data['audio_buffer'].append(audio_data)
    
    # 保存到WAV文件（Float32 → Int16转换）
    audio_int16 = (audio_data * 32767).astype(np.int16)
    if client_data['wav_file']:
        client_data['wav_file'].writeframes(audio_int16.tobytes())
    
    # 检查是否达到处理阈值
    current_buffer_length = sum(len(chunk) for chunk in client_data['audio_buffer'])
    if current_buffer_length >= self.chunk_stride:  # 48000样本
        return await self._process_streaming_chunk(client_id)
```

## 2. 当前音频格式技术规格确认

### 2.1 精确音频参数规格

| 参数 | 前端(JavaScript) | 后端(Python) | FunASR模型 | WAV文件保存 |
|------|------------------|--------------|------------|-------------|
| **采样率** | 16000 Hz | 16000 Hz | 16000 Hz | 16000 Hz |
| **声道数** | 1 (单声道) | 1 (单声道) | 1 (单声道) | 1 (单声道) |
| **数据类型** | Float32 | np.float32 | np.float32 | Int16 |
| **位深度** | 32位浮点 | 32位浮点 | 32位浮点 | 16位整数 |
| **数值范围** | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-32768, 32767] |
| **字节序** | Little-endian | Little-endian | Little-endian | Little-endian |

### 2.2 WebSocket消息格式分析

#### 2.2.1 音频数据消息结构
```json
{
    "type": "audio_data",
    "data": "Base64编码的Float32PCM数据",
    "timestamp": "2024-01-01T12:00:00.000Z"
}
```

#### 2.2.2 Base64编码的PCM数据格式
- **原始格式**: Float32Array (JavaScript)
- **字节长度**: 样本数 × 4字节/样本
- **编码方式**: Base64编码
- **解码后**: numpy.float32数组 (Python)

### 2.3 数据类型一致性验证

#### 2.3.1 JavaScript → Python数据转换
```javascript
// JavaScript端：Float32Array → ArrayBuffer
const buffer = new ArrayBuffer(audioData.length * 4);
const view = new Float32Array(buffer);
view.set(audioData);  // 复制Float32数据
```

```python
# Python端：Base64 → bytes → numpy.float32
audio_bytes = base64.b64decode(audio_base64)
audio_data = np.frombuffer(audio_bytes, dtype=np.float32)
```

#### 2.3.2 WAV文件保存格式转换
```python
# Float32 [-1.0, 1.0] → Int16 [-32768, 32767]
audio_int16 = (audio_data * 32767).astype(np.int16)

# WAV文件配置
wav_file.setnchannels(self.channels)    # 1声道
wav_file.setsampwidth(2)                # 16位 = 2字节
wav_file.setframerate(self.sample_rate) # 16000Hz
```

**验证结果**: 实际保存的WAV文件格式为 `RIFF WAVE audio, Microsoft PCM, 16 bit, mono 16000 Hz`

## 3. FunASR模型兼容性和扩展性分析

### 3.1 FunASR模型输入要求分析

#### 3.1.1 模型输入格式要求
```python
# FunASR模型期望的输入格式
result = self.model.generate(
    input=speech_chunk,                    # np.float32数组
    cache=client_data['recognition_cache'], # 流式缓存
    is_final=False,                        # 是否最终块
    chunk_size=self.chunk_size_config,     # [0, 50, 5]
    encoder_chunk_look_back=4,             # 编码器回望
    decoder_chunk_look_back=1              # 解码器回望
)
```

#### 3.1.2 音频数据约束条件
- **数据类型**: 必须为 `numpy.float32`
- **数值范围**: [-1.0, 1.0] 浮点数
- **采样率**: 16000 Hz (固定要求)
- **声道数**: 1 (单声道)
- **音频长度**: 流式处理，当前配置为3秒块 (48000样本)

#### 3.1.3 流式处理配置分析
```python
# 当前配置 (已修改)
chunk_size_config = [0, 50, 5]  # 3000ms
chunk_stride = 50 * 960 = 48000  # 3秒对应的样本数

# 标准配置选项
# [0, 10, 5] = 600ms  (9600样本)
# [0, 8, 4]  = 480ms  (7680样本)
# [0, 50, 5] = 3000ms (48000样本) - 当前使用
```

### 3.2 压缩音频格式支持分析

#### 3.2.1 FunASR原生格式支持
**当前支持**:
- ✅ PCM Float32 (16kHz, 单声道)
- ✅ WAV文件 (通过soundfile库)

**不直接支持**:
- ❌ Opus编解码
- ❌ PCMA (G.711 A-law)
- ❌ PCMU (G.711 μ-law)
- ❌ MP3/AAC等压缩格式

#### 3.2.2 扩展支持技术方案

##### 方案1: FFmpeg集成
```python
import ffmpeg

def decode_opus_to_pcm(opus_data: bytes) -> np.ndarray:
    """Opus → PCM Float32转换"""
    process = (
        ffmpeg
        .input('pipe:', format='opus')
        .output('pipe:', format='f32le', acodec='pcm_f32le', 
                ar=16000, ac=1)
        .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True)
    )
    
    stdout, stderr = process.communicate(input=opus_data)
    audio_data = np.frombuffer(stdout, dtype=np.float32)
    return audio_data
```

##### 方案2: pydub集成
```python
from pydub import AudioSegment
import io

def decode_compressed_audio(audio_data: bytes, format: str) -> np.ndarray:
    """通用音频格式解码"""
    audio_segment = AudioSegment.from_file(
        io.BytesIO(audio_data), 
        format=format
    )
    
    # 转换为16kHz单声道
    audio_segment = audio_segment.set_frame_rate(16000).set_channels(1)
    
    # 转换为Float32
    samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
    samples = samples / 32768.0  # Int16 → Float32
    
    return samples
```

### 3.3 实时转码性能影响分析

#### 3.3.1 延迟影响评估

| 格式 | 解码延迟 | CPU占用 | 内存占用 | 推荐场景 |
|------|----------|---------|----------|----------|
| **PCM Float32** | ~0.1ms | 极低 | 低 | 当前使用 |
| **Opus** | ~2-5ms | 中等 | 中等 | 高质量压缩 |
| **G.711** | ~0.5ms | 低 | 低 | 电话系统兼容 |
| **MP3** | ~5-10ms | 高 | 高 | 不推荐实时 |

#### 3.3.2 带宽对比分析

```
1秒音频数据量对比 (16kHz单声道):
- PCM Float32: 16000 × 4 = 64KB/秒
- PCM Int16:   16000 × 2 = 32KB/秒  
- Opus 32kbps: 4KB/秒 (压缩比 16:1)
- G.711:       8KB/秒 (压缩比 8:1)
```

## 4. 技术改进建议

### 4.1 音频格式优化建议

#### 4.1.1 短期优化 (保持当前架构)
1. **前端优化**:
   - 使用AudioWorklet替代ScriptProcessor
   - 实现自适应音频质量
   - 添加音频压缩选项

2. **传输优化**:
   - 实现音频数据压缩 (gzip)
   - 优化Base64编码效率
   - 添加数据完整性校验

#### 4.1.2 中期扩展 (格式支持)
1. **多格式支持**:
   ```python
   # 扩展WebSocket消息格式
   {
       "type": "audio_data",
       "format": "opus|pcm|g711a|g711u",
       "data": "编码数据",
       "sample_rate": 16000,
       "channels": 1
   }
   ```

2. **服务端解码器**:
   ```python
   class AudioDecoder:
       def __init__(self):
           self.decoders = {
               'opus': self._decode_opus,
               'g711a': self._decode_g711a,
               'pcm': self._decode_pcm
           }
       
       def decode(self, data: bytes, format: str) -> np.ndarray:
           return self.decoders[format](data)
   ```

### 4.2 性能优化建议

#### 4.2.1 流式处理优化
```python
# 异步音频处理
async def process_audio_stream(self, client_id: str):
    while self.is_running:
        try:
            # 非阻塞音频处理
            audio_chunk = await self.get_audio_chunk(client_id)
            if audio_chunk is not None:
                # 并行处理多个客户端
                asyncio.create_task(
                    self._process_single_chunk(client_id, audio_chunk)
                )
        except Exception as e:
            logger.error(f"音频流处理错误: {e}")
```

#### 4.2.2 内存管理优化
```python
# 音频缓冲区大小限制
MAX_BUFFER_SIZE = 160000  # 10秒音频
if len(client_data['audio_buffer']) > MAX_BUFFER_SIZE:
    # 移除最旧的数据
    client_data['audio_buffer'] = client_data['audio_buffer'][-MAX_BUFFER_SIZE:]
```

## 5. 扩展方案建议

### 5.1 多编解码器支持架构
```python
class AudioCodecManager:
    def __init__(self):
        self.codecs = {
            'pcm_f32': PCMFloat32Codec(),
            'opus': OpusCodec(),
            'g711a': G711ACodec(),
            'g711u': G711UCodec()
        }
    
    async def decode_audio(self, data: bytes, codec: str) -> np.ndarray:
        if codec not in self.codecs:
            raise ValueError(f"不支持的编解码器: {codec}")
        return await self.codecs[codec].decode(data)
```

### 5.2 自适应音频质量
```javascript
// 前端自适应编码
class AdaptiveAudioEncoder {
    constructor() {
        this.networkQuality = 'high';
        this.codecPreference = ['pcm', 'opus', 'g711a'];
    }
    
    selectOptimalCodec() {
        switch(this.networkQuality) {
            case 'high': return 'pcm';
            case 'medium': return 'opus';
            case 'low': return 'g711a';
        }
    }
}
```

### 5.3 实时质量监控
```python
class AudioQualityMonitor:
    def __init__(self):
        self.metrics = {
            'latency': [],
            'packet_loss': 0,
            'audio_quality': 1.0
        }
    
    def analyze_audio_quality(self, audio_data: np.ndarray) -> float:
        # 信噪比计算
        signal_power = np.mean(audio_data ** 2)
        noise_floor = np.percentile(np.abs(audio_data), 10)
        snr = 10 * np.log10(signal_power / (noise_floor ** 2 + 1e-10))
        return min(max(snr / 30.0, 0.0), 1.0)
```

## 6. 结论

当前FunASR WebSocket系统采用了标准的PCM Float32格式，具有良好的音质和兼容性。主要技术特点：

1. **音频链路完整**: 从浏览器到FunASR模型的数据流转清晰可靠
2. **格式一致性**: 全链路Float32格式保证了数据精度
3. **实时性能**: 当前3秒块处理配置平衡了延迟和准确性
4. **扩展潜力**: 架构支持多种音频格式的集成扩展

**建议优先级**:
1. 短期: 优化现有PCM传输效率
2. 中期: 集成Opus压缩支持
3. 长期: 构建完整的多编解码器框架
