#!/usr/bin/env python3
"""
增强WebSocket服务器测试脚本
测试优化后的音频处理流程：
1. audio_data请求: audio_buffer → FSMN-VAD → speaker-diarization → paraformer-zh-streaming
2. request_summary请求: 对累积的ASR转录数据进行CT-PUNC标点预测处理
"""

import asyncio
import websockets
import json
import base64
import numpy as np
import wave
import sys
import time
from pathlib import Path

class EnhancedServerTester:
    def __init__(self, server_url="ws://172.25.2.118:8765"):
        self.server_url = server_url
        self.websocket = None
        
    async def connect(self):
        """连接到WebSocket服务器"""
        try:
            print(f"🔗 连接到服务器: {self.server_url}")
            self.websocket = await websockets.connect(self.server_url)
            print("✅ 连接成功")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    async def send_audio_file(self, audio_file_path):
        """发送音频文件进行测试"""
        if not self.websocket:
            print("❌ 未连接到服务器")
            return
            
        try:
            # 读取音频文件
            print(f"📁 读取音频文件: {audio_file_path}")
            with wave.open(audio_file_path, 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                frames = wav_file.readframes(wav_file.getnframes())
                
            # 转换为numpy数组
            audio_data = np.frombuffer(frames, dtype=np.int16)
            if channels == 2:
                audio_data = audio_data[::2]  # 取单声道
            audio_data = audio_data.astype(np.float32) / 32768.0
            
            duration = len(audio_data) / sample_rate
            print(f"🎵 音频信息: 长度={duration:.2f}秒, 采样率={sample_rate}Hz")
            
            # 分块发送音频数据
            chunk_size = 1024  # 每次发送1024个样本
            total_chunks = len(audio_data) // chunk_size + (1 if len(audio_data) % chunk_size else 0)
            
            print(f"📦 开始发送音频数据，共{total_chunks}个块...")
            
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i+chunk_size]
                
                # 转换为bytes并编码为base64
                chunk_bytes = chunk.tobytes()
                chunk_base64 = base64.b64encode(chunk_bytes).decode('utf-8')
                
                # 发送音频数据
                message = {
                    "type": "audio_data",
                    "data": chunk_base64
                }
                
                await self.websocket.send(json.dumps(message))
                
                # 显示进度
                progress = (i // chunk_size + 1) / total_chunks * 100
                print(f"📊 发送进度: {progress:.1f}%")
                
                # 稍微延迟模拟实时流
                await asyncio.sleep(0.1)
            
            print("✅ 音频发送完成")
            
        except Exception as e:
            print(f"❌ 发送音频失败: {e}")
    
    async def request_summary(self):
        """请求生成摘要"""
        if not self.websocket:
            print("❌ 未连接到服务器")
            return
            
        try:
            print("📊 请求生成摘要...")
            message = {"type": "request_summary"}
            await self.websocket.send(json.dumps(message))
            print("✅ 摘要请求已发送")
        except Exception as e:
            print(f"❌ 请求摘要失败: {e}")
    
    async def listen_responses(self, duration=30):
        """监听服务器响应"""
        if not self.websocket:
            print("❌ 未连接到服务器")
            return
            
        print("👂 开始监听服务器响应...")
        start_time = time.time()
        
        try:
            while time.time() - start_time < duration:
                try:
                    # 设置超时
                    response = await asyncio.wait_for(
                        self.websocket.recv(), 
                        timeout=1.0
                    )
                    
                    data = json.loads(response)
                    await self._handle_response(data)
                    
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    print("🔌 连接已关闭")
                    break
                    
        except Exception as e:
            print(f"❌ 监听响应失败: {e}")
    
    async def _handle_response(self, data):
        """处理服务器响应"""
        response_type = data.get("type", "unknown")

        if response_type == "connection_success":
            print(f"🤝 {data.get('message', '连接成功')}")

        elif response_type == "recognition_result":
            # 测试音频处理流程的输出格式
            text = data.get("text", "")
            speaker_id = data.get("speaker_id")
            asr_text = data.get("asr_text", "")
            has_punctuation = data.get("has_punctuation", False)

            print(f"🎤 识别结果: {text}")
            if speaker_id is not None:
                print(f"   📊 说话人ID: {speaker_id} (增强识别)")
            if asr_text:
                print(f"   📝 原始ASR文本: {asr_text}")
            print(f"   🔧 是否添加标点: {has_punctuation}")

        elif response_type == "summary_result":
            # 测试摘要生成的CT-PUNC处理和说话人统计
            summary = data.get("summary", "")
            print(f"📋 摘要结果:")
            print(summary)

            # 检查是否包含增强说话人识别统计
            if "增强说话人识别统计" in summary:
                print("✅ 增强说话人识别统计信息已包含在摘要中")

        else:
            print(f"📨 收到响应: {response_type}")
            print(f"   内容: {data}")
    
    async def close(self):
        """关闭连接"""
        if self.websocket:
            await self.websocket.close()
            print("🔌 连接已关闭")

async def main():
    """主测试函数"""
    print("🚀 开始增强WebSocket服务器测试")
    print("=" * 60)
    
    # 默认测试音频文件
    default_audio = "/home/jbj/openai/whisper/test/out7hcf.wav"
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        audio_file = default_audio
    
    # 检查音频文件是否存在
    if not Path(audio_file).exists():
        print(f"❌ 音频文件不存在: {audio_file}")
        return
    
    # 创建测试器
    tester = EnhancedServerTester()
    
    try:
        # 连接服务器
        if not await tester.connect():
            return
        
        # 创建监听任务
        listen_task = asyncio.create_task(tester.listen_responses(60))
        
        # 等待连接稳定
        await asyncio.sleep(1)
        
        # 发送音频文件
        await tester.send_audio_file(audio_file)
        
        # 等待处理完成
        await asyncio.sleep(5)
        
        # 请求生成摘要（测试CT-PUNC处理）
        await tester.request_summary()
        
        # 等待摘要响应
        await asyncio.sleep(5)
        
        # 取消监听任务
        listen_task.cancel()
        
    except KeyboardInterrupt:
        print("\n⏹️ 用户中断测试")
    except Exception as e:
        print(f"❌ 测试过程中出错: {e}")
    finally:
        await tester.close()
    
    print("=" * 60)
    print("🎉 测试完成")

if __name__ == "__main__":
    asyncio.run(main())
