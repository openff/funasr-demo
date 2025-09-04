#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于本地paraformer-zh-streaming模型的实时语音识别
"""

import pyaudio
import numpy as np
from funasr import AutoModel
import threading
import queue
import time
from datetime import datetime

class RealTimeStreamASR:
    def __init__(self, model_path="/home/jbj/openai/modle/funasr/paraformer-zh-streaming"):
        # 音频参数
        self.CHUNK = 960  # 60ms音频块 (16000 * 0.06)
        self.FORMAT = pyaudio.paFloat32
        self.CHANNELS = 1
        self.RATE = 16000
        
        # FunASR流式配置
        self.chunk_size = [0, 10, 5]  # 600ms实时显示，300ms未来信息
        self.encoder_chunk_look_back = 4
        self.decoder_chunk_look_back = 1
        
        # 初始化本地模型
        print(f"正在加载本地模型: {model_path}")
        try:
            self.model = AutoModel(
                model=model_path,
                model_hub="local",  # 明确指定使用本地模型
                device="cpu",
                trust_remote_code=True
            )
            print("✅ 本地paraformer-zh-streaming模型加载成功")
        except Exception as e:
            print(f"❌ 本地模型加载失败: {e}")
            print("尝试使用在线模型...")
            self.model = AutoModel(
                model="paraformer-zh-streaming",
                model_hub="ms",
                device="cpu"
            )
        
        # 音频队列和控制变量
        self.audio_queue = queue.Queue(maxsize=50)
        self.result_queue = queue.Queue()
        self.is_recording = False
        self.cache = {}
        
    def audio_callback(self, in_data, frame_count, time_info, status):
        """音频输入回调函数"""
        if status:
            print(f"音频状态警告: {status}")
        
        # 转换音频数据
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        
        try:
            self.audio_queue.put_nowait(audio_data)
        except queue.Full:
            # 队列满时丢弃最旧的数据
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_data)
            except queue.Empty:
                pass
        
        return (in_data, pyaudio.paContinue)
    
    def process_audio_stream(self):
        """音频流处理线程"""
        chunk_count = 0
        last_result = ""
        
        print("🎤 开始实时语音识别...")
        
        while self.is_recording or not self.audio_queue.empty():
            try:
                # 获取音频块
                audio_chunk = self.audio_queue.get(timeout=1.0)
                chunk_count += 1
                
                # 执行流式识别
                start_time = time.time()
                res = self.model.generate(
                    input=audio_chunk,
                    cache=self.cache,
                    is_final=False,
                    chunk_size=self.chunk_size,
                    encoder_chunk_look_back=self.encoder_chunk_look_back,
                    decoder_chunk_look_back=self.decoder_chunk_look_back
                )
                process_time = time.time() - start_time
                
                # 处理识别结果
                if res and len(res) > 0 and 'text' in res[0]:
                    text = res[0]['text'].strip()
                    if text and text != last_result:
                        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                        result_info = {
                            'timestamp': timestamp,
                            'chunk_id': chunk_count,
                            'text': text,
                            'process_time': f"{process_time*1000:.1f}ms"
                        }
                        
                        self.result_queue.put(result_info)
                        print(f"[{timestamp}] #{chunk_count}: {text} ({process_time*1000:.1f}ms)")
                        last_result = text
                
                self.audio_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 音频处理错误: {e}")
                continue
    
    def start_real_time_recognition(self):
        """启动实时识别"""
        print("=== FUNASR实时流式语音识别 ===")
        print(f"模型: paraformer-zh-streaming")
        print(f"采样率: {self.RATE}Hz")
        print(f"延迟配置: {self.chunk_size} (约{self.chunk_size[1]*60}ms)")
        print("按 Ctrl+C 停止录音")
        print("-" * 50)
        
        # 初始化PyAudio
        pa = pyaudio.PyAudio()
        
        # 显示可用音频设备
        self.show_audio_devices(pa)
        
        try:
            # 打开音频流
            stream = pa.open(
                format=self.FORMAT,
                channels=self.CHANNELS,
                rate=self.RATE,
                input=True,
                frames_per_buffer=self.CHUNK,
                stream_callback=self.audio_callback,
                start=False
            )
            
            # 启动处理线程
            self.is_recording = True
            process_thread = threading.Thread(target=self.process_audio_stream)
            process_thread.daemon = True
            process_thread.start()
            
            # 启动音频流
            stream.start_stream()
            
            # 主循环 - 等待用户中断
            try:
                while stream.is_active() and self.is_recording:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n⏹️  用户中断，正在停止...")
            
            # 清理资源
            self.is_recording = False
            stream.stop_stream()
            stream.close()
            
            # 等待处理线程结束
            print("等待音频处理完成...")
            process_thread.join(timeout=3.0)
            
            print("✅ 实时识别已停止")
            
        except Exception as e:
            print(f"❌ 音频流错误: {e}")
        finally:
            pa.terminate()
    
    def show_audio_devices(self, pa):
        """显示可用音频设备"""
        print("\n📱 可用音频设备:")
        device_count = pa.get_device_count()
        
        for i in range(device_count):
            device_info = pa.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:  # 输入设备
                print(f"  设备 {i}: {device_info['name']} "
                      f"(输入通道: {device_info['maxInputChannels']}, "
                      f"采样率: {int(device_info['defaultSampleRate'])}Hz)")
        print()

# 使用示例
if __name__ == "__main__":
    # 创建实时识别器
    asr = RealTimeStreamASR(
        model_path="/home/jbj/openai/modle/funasr/paraformer-zh-streaming"
    )
    
    # 启动实时识别
    asr.start_real_time_recognition()
