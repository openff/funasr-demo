#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR 实时语音转录系统
======================

这个脚本实现了基于FunASR的实时语音识别功能，包括：
- 实时麦克风音频采集
- 流式语音识别
- 音频和转录结果保存
- 实时显示和控制

作者: AI Assistant
日期: 2024
"""

import os
import sys
import time
import wave
import queue
import threading
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import signal

# 检查并导入必要的依赖
try:
    import sounddevice as sd
    import numpy as np
    from funasr import AutoModel
except ImportError as e:
    print(f"❌ 错误：缺少必要的依赖包 - {e}")
    print("📦 请安装依赖包：")
    print("   pip install sounddevice numpy funasr")
    sys.exit(1)


class RealTimeASR:
    """实时语音识别系统"""

    def __init__(self, model_path: str, output_dir: str = "./output", audio_device: int = None):
        """
        初始化实时语音识别系统

        Args:
            model_path: FunASR流式模型路径
            output_dir: 输出文件目录
            audio_device: 音频设备ID，None表示使用默认设备
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.audio_device = audio_device

        # 音频参数配置
        self.sample_rate = 16000  # 16kHz采样率
        self.channels = 1         # 单声道
        self.chunk_size = 1024    # 音频块大小
        self.dtype = np.float32   # 音频数据类型

        # 系统状态
        self.is_recording = False
        self.is_running = False
        self.model = None

        # 数据存储
        self.audio_queue = queue.Queue()
        self.audio_buffer = []
        self.transcript_buffer = []

        # 文件相关
        self.session_timestamp = None
        self.audio_file_path = None
        self.transcript_file_path = None
        self.wav_file = None

        # 统计信息
        self.stats = {
            'start_time': None,
            'total_duration': 0.0,
            'total_chunks': 0,
            'recognition_count': 0,
            'audio_file_size': 0
        }

        # 流式处理配置
        self.chunk_size_config = [0, 10, 5]  # [0, 10, 5] 600ms
        self.encoder_chunk_look_back = 4  # encoder自注意力回望的chunk数量
        self.decoder_chunk_look_back = 1  # decoder交叉注意力回望的encoder chunk数量
        self.chunk_stride = self.chunk_size_config[1] * 960  # 600ms对应的采样点数
        self.recognition_cache = {}  # 流式处理缓存

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 设置信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """处理中断信号"""
        print(f"\n🛑 接收到中断信号 ({signum})，正在安全退出...")
        self.stop_recording()
        sys.exit(0)

    def _print_header(self):
        """打印程序头部信息"""
        print("=" * 80)
        print("🎤 FunASR 实时语音转录系统")
        print("=" * 80)
        print(f"📁 模型路径: {self.model_path}")
        print(f"📂 输出目录: {self.output_dir}")
        print(f"🔊 音频配置: {self.sample_rate}Hz, {self.channels}声道")
        print(f"⏱️  处理间隔: 3秒音频块 (47个音频块)")
        print(f"🔄 重叠处理: 1秒重叠 (16个音频块)")
        if self.audio_device is not None:
            print(f"🎤 指定设备: {self.audio_device}")
        print(f"⏰ 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

    def load_model(self) -> bool:
        """
        加载FunASR流式模型

        Returns:
            bool: 加载是否成功
        """
        print("\n🔄 正在加载FunASR流式模型...")

        if not self.model_path.exists():
            print(f"❌ 错误：模型路径不存在 - {self.model_path}")
            return False

        try:
            # 尝试不同的模型加载方式
            print("🔄 尝试标准加载方式...")
            try:
                self.model = AutoModel(
                    model=str(self.model_path),
                    trust_remote_code=False,
                    device="cpu",  # 可以改为 "cuda" 如果有GPU
                    #disable_update=True
                )
                print("✅ 标准方式加载成功")

                # 测试模型调用
                print("🧪 测试模型调用...")
                test_audio = np.zeros(1600, dtype=np.float32)  # 0.1秒的静音
                test_result = self.model.generate(input=test_audio)
                print(f"🧪 测试结果类型: {type(test_result)}")
                print(f"🧪 测试结果: {test_result}")

                return True

            except Exception as standard_error:
                print(f"❌ 标准方式失败: {standard_error}")

                # 尝试其他加载方式
                print("🔄 尝试备用加载方式...")
                self.model = AutoModel(
                    model=str(self.model_path),
                    trust_remote_code=True,
                    device="cpu"
                )
                print("✅ 备用方式加载成功")
                return True

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False

    def _check_audio_devices(self):
        """检查可用的音频设备"""
        print("\n🔍 检查音频设备...")
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]

            if not input_devices:
                print("❌ 错误：未找到可用的音频输入设备")
                return False

            print(f"✅ 找到 {len(input_devices)} 个音频输入设备:")
            for i, device in enumerate(input_devices):
                default_mark = " (默认)" if device == sd.query_devices(kind='input') else ""
                print(f"   {i}: {device['name']}{default_mark}")

            # 如果指定了音频设备，检查其兼容性
            if self.audio_device is not None:
                if self.audio_device < len(input_devices):
                    selected_device = input_devices[self.audio_device]
                    print(f"🔍 检查指定设备兼容性: {selected_device['name']}")
                    
                    # 检查是否支持单声道
                    if selected_device['max_input_channels'] < self.channels:
                        print(f"⚠️  设备 {self.audio_device} 不支持 {self.channels} 声道录音")
                        print(f"   设备最大支持 {selected_device['max_input_channels']} 声道")
                        print("🔄 回退到默认音频设备")
                        self.audio_device = None
                    else:
                        # 测试采样率兼容性
                        try:
                            print(f"🧪 测试设备兼容性...")
                            test_stream = sd.InputStream(
                                device=self.audio_device,
                                channels=self.channels,
                                samplerate=self.sample_rate,
                                dtype=self.dtype,
                                blocksize=self.chunk_size
                            )
                            test_stream.close()
                            print(f"✅ 设备兼容，支持 {self.sample_rate}Hz 采样率")
                        except Exception as test_error:
                            print(f"⚠️  设备不兼容: {test_error}")
                            print(f"   设备默认采样率: {selected_device['default_samplerate']}Hz")
                            print("🔄 回退到默认音频设备")
                            self.audio_device = None
                else:
                    print(f"⚠️  设备索引 {self.audio_device} 超出范围，回退到默认设备")
                    self.audio_device = None

            return True

        except Exception as e:
            print(f"❌ 音频设备检查失败: {e}")
            return False

    def _initialize_files(self):
        """初始化输出文件"""
        self.session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 音频文件路径
        self.audio_file_path = self.output_dir / f"recording_{self.session_timestamp}.wav"

        # 转录文件路径
        self.transcript_file_path = self.output_dir / f"transcript_{self.session_timestamp}.txt"

        try:
            # 初始化WAV文件
            self.wav_file = wave.open(str(self.audio_file_path), 'wb')
            self.wav_file.setnchannels(self.channels)
            self.wav_file.setsampwidth(2)  # 16位
            self.wav_file.setframerate(self.sample_rate)

            # 创建转录文件并写入头部信息
            with open(self.transcript_file_path, 'w', encoding='utf-8') as f:
                f.write(f"# FunASR 实时语音转录结果\n")
                f.write(f"# 录制时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 音频文件: {self.audio_file_path.name}\n")
                f.write(f"# 模型: {self.model_path.name}\n")
                f.write("# " + "="*50 + "\n\n")

            print(f"📁 音频文件: {self.audio_file_path}")
            print(f"📄 转录文件: {self.transcript_file_path}")

            return True

        except Exception as e:
            print(f"❌ 文件初始化失败: {e}")
            return False

    def _audio_callback(self, indata, frames, time, status):
        """
        音频回调函数

        Args:
            indata: 输入音频数据
            frames: 帧数
            time: 时间信息
            status: 状态信息
        """
        if status:
            print(f"⚠️  音频状态警告: {status}")

        if self.is_recording:
            # 将音频数据添加到队列
            audio_chunk = indata.copy()
            self.audio_queue.put(audio_chunk)

            # 更新统计信息
            self.stats['total_chunks'] += 1

    def _audio_processing_thread(self):
        """音频处理线程"""
        print("🎵 音频处理线程已启动")

        while self.is_running:
            try:
                # 从队列获取音频数据（超时1秒）
                audio_chunk = self.audio_queue.get(timeout=1.0)

                # 保存到缓冲区
                self.audio_buffer.append(audio_chunk)

                # 转换为16位整数并保存到WAV文件
                audio_int16 = (audio_chunk * 32767).astype(np.int16)
                if self.wav_file:
                    self.wav_file.writeframes(audio_int16.tobytes())

                # 当缓冲区达到一个chunk的大小时进行语音识别
                # chunk_stride = 9600 (600ms * 16000Hz / 1000ms)
                current_buffer_length = sum(len(chunk) for chunk in self.audio_buffer)
                if current_buffer_length >= self.chunk_stride:
                    self._process_streaming_chunk()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 音频处理错误: {e}")
                break

        print("🎵 音频处理线程已停止")

    def _process_streaming_chunk(self):
        """按照流式模型要求处理固定大小的音频chunk"""
        try:
            if not self.audio_buffer:
                return

            # 合并当前缓冲区的音频数据
            audio_data = np.concatenate(self.audio_buffer)
            
            # 将2D音频数据flatten为1D (sounddevice格式是(frames, channels))
            if len(audio_data.shape) == 2:
                audio_data = audio_data.flatten()
            
            # 提取一个chunk的数据
            if len(audio_data) >= self.chunk_stride:
                # 提取当前chunk
                speech_chunk = audio_data[:self.chunk_stride]
                
                # 检查音频数据质量
                max_amplitude = np.max(np.abs(speech_chunk))
                if max_amplitude < 0.001:  # 静音检测
                    print(f"⚠️  音频信号很弱 (最大振幅: {max_amplitude:.6f})，跳过识别")
                else:
                    print(f"🔊 处理音频chunk: 长度={len(speech_chunk)}, 最大振幅={max_amplitude:.4f}")
                    
                    # 调试音频数据格式
                    print(f"🔍 音频数据调试信息:")
                    print(f"   - 类型: {type(speech_chunk)}")
                    print(f"   - shape: {speech_chunk.shape}")
                    print(f"   - dtype: {speech_chunk.dtype}")
                    print(f"   - 范围: [{speech_chunk.min():.6f}, {speech_chunk.max():.6f}]")
                    
                    # 执行流式识别
                    try:
                        print(f"🔄 开始识别 {len(speech_chunk)/16000:.1f}秒音频chunk...")
                        
                        result = self.model.generate(
                            input=speech_chunk,
                            cache=self.recognition_cache,
                            is_final=False,  # 非最终结果
                            chunk_size=self.chunk_size_config,
                            encoder_chunk_look_back=self.encoder_chunk_look_back,
                            decoder_chunk_look_back=self.decoder_chunk_look_back
                        )

                        print(f"📝 识别完成，结果类型: {type(result)}")
                        
                        # 处理识别结果
                        if result:
                            text = self._extract_text_from_result(result)
                            if text and text.strip():
                                timestamp = datetime.now().strftime('%H:%M:%S')
                                print(f"✅ [{timestamp}] {text}")
                                self._save_transcript(timestamp, text)
                                self.stats['recognition_count'] += 1
                            else:
                                print("⚠️  识别结果为空文本")
                        else:
                            print("⚠️  模型未返回结果")
                    
                    except Exception as model_error:
                        print(f"❌ 模型调用失败: {model_error}")
                        import traceback
                        print(f"📋 详细错误:\n{traceback.format_exc()}")
                
                # 更新缓冲区：保留剩余的音频数据
                remaining_audio = audio_data[self.chunk_stride:]
                if len(remaining_audio) > 0:
                    # 将剩余音频重新组织为chunks
                    self.audio_buffer = []
                    chunk_size = 1024  # 原始chunk大小
                    for i in range(0, len(remaining_audio), chunk_size):
                        chunk = remaining_audio[i:i+chunk_size]
                        if len(chunk) == chunk_size:  # 只保留完整的chunk
                            self.audio_buffer.append(chunk)
                else:
                    self.audio_buffer = []
                    
        except Exception as e:
            print(f"❌ 流式识别错误: {e}")
            import traceback
            print(f"📋 详细错误信息:\n{traceback.format_exc()}")

    def _process_audio_chunk(self):
        """处理音频块进行语音识别"""
        try:
            # 合并音频缓冲区
            if not self.audio_buffer:
                return

            audio_data = np.concatenate(self.audio_buffer)

            # 将2D音频数据flatten为1D (sounddevice格式是(frames, channels))
            if len(audio_data.shape) == 2:
                audio_data = audio_data.flatten()

            # 检查音频数据质量
            max_amplitude = np.max(np.abs(audio_data))
            if max_amplitude < 0.0005:  # 降低阈值，因为3秒音频应该有足够信号
                print(f"⚠️  音频信号很弱 (最大振幅: {max_amplitude:.6f})，跳过识别")
                # 清空部分缓冲区，保留更多重叠用于3秒处理
                overlap_size = 10  # 增加重叠大小
                self.audio_buffer = self.audio_buffer[-overlap_size:] if len(self.audio_buffer) > overlap_size else []
                return

            print(f"🔊 处理音频: 长度={len(audio_data)}, 最大振幅={max_amplitude:.4f}")

            # 执行语音识别 - 使用正确的流式处理参数
            try:
                print(f"🔄 开始识别 {len(audio_data)/16000:.1f}秒音频...")
                
                # 初始化缓存（如果不存在）
                if not hasattr(self, 'recognition_cache'):
                    self.recognition_cache = {}
                
                # 流式配置参数
                chunk_size = [0, 10, 5]  # [0, 10, 5] 600ms
                encoder_chunk_look_back = 4  # encoder自注意力回望的chunk数量
                decoder_chunk_look_back = 1  # decoder交叉注意力回望的encoder chunk数量
                
                # 调用流式模型的正确方式
                result = self.model.generate(
                    input=audio_data,
                    cache=self.recognition_cache,
                    is_final=False,  # 非最终结果
                    chunk_size=chunk_size,
                    encoder_chunk_look_back=encoder_chunk_look_back,
                    decoder_chunk_look_back=decoder_chunk_look_back
                )

                print(f"📝 识别完成，结果类型: {type(result)}")
                if result:
                    print(f"📝 结果内容: {result}")
                else:
                    print("⚠️  模型返回空结果")

            except Exception as model_error:
                print(f"❌ 模型调用失败: {model_error}")
                import traceback
                print(f"📋 详细错误:\n{traceback.format_exc()}")
                result = None

            # 处理识别结果
            if result:
                print(f"🔍 结果分析: 类型={type(result)}")
                if hasattr(result, '__len__'):
                    print(f"🔍 结果长度: {len(result)}")

                # 详细分析结果结构
                text = self._extract_text_from_result(result)

                if text and text.strip():  # 确保文本不为空
                    timestamp = datetime.now().strftime('%H:%M:%S')

                    # 显示实时结果
                    print(f"✅ [{timestamp}] {text}")

                    # 保存到转录文件
                    self._save_transcript(timestamp, text)

                    # 更新统计
                    self.stats['recognition_count'] += 1
                else:
                    print("⚠️  识别结果为空文本")
                    print(f"🔍 可能原因: 音频太短、无语音内容或背景噪音")
                    print(f"🔍 建议: 说话更清晰、增加音量或减少背景噪音")
            else:
                print("⚠️  模型未返回结果")

            # 清空部分缓冲区（保留重叠）
            # 对于3秒处理，保留1秒的重叠 = 16个块
            overlap_size = 16
            self.audio_buffer = self.audio_buffer[-overlap_size:] if len(self.audio_buffer) > overlap_size else []

        except Exception as e:
            print(f"❌ 语音识别错误: {e}")
            import traceback
            print(f"📋 详细错误信息:\n{traceback.format_exc()}")

    def _extract_text_from_result(self, result):
        """
        从模型结果中提取文本

        Args:
            result: 模型返回的结果

        Returns:
            str: 提取的文本，如果没有则返回None
        """
        try:
            text = None

            print(f"🔍 开始解析结果: {type(result)}")

            # 情况1: 结果是列表
            if isinstance(result, list):
                print(f"🔍 列表长度: {len(result)}")
                if len(result) > 0:
                    first_item = result[0]
                    print(f"🔍 第一个元素类型: {type(first_item)}")

                    if isinstance(first_item, dict):
                        print(f"🔍 字典键: {list(first_item.keys())}")
                        # 尝试不同的键名
                        for key in ['text', 'transcript', 'result', 'output']:
                            if key in first_item:
                                text = first_item[key]
                                print(f"🔍 找到文本键 '{key}': {text}")
                                break
                    elif isinstance(first_item, str):
                        text = first_item
                        print(f"🔍 直接字符串: {text}")
                    elif isinstance(first_item, list) and len(first_item) > 0:
                        # 嵌套列表情况
                        if isinstance(first_item[0], dict):
                            for key in ['text', 'transcript', 'result', 'output']:
                                if key in first_item[0]:
                                    text = first_item[0][key]
                                    print(f"🔍 嵌套字典找到文本键 '{key}': {text}")
                                    break

            # 情况2: 结果是字典
            elif isinstance(result, dict):
                print(f"🔍 字典键: {list(result.keys())}")
                for key in ['text', 'transcript', 'result', 'output', 'sentence']:
                    if key in result:
                        text = result[key]
                        print(f"🔍 找到文本键 '{key}': {text}")
                        break

            # 情况3: 结果是字符串
            elif isinstance(result, str):
                text = result
                print(f"🔍 直接字符串结果: {text}")

            # 清理文本
            if text:
                if isinstance(text, str):
                    text = text.strip()
                    if text:
                        print(f"✅ 成功提取文本: '{text}'")
                        return text
                else:
                    print(f"⚠️  文本不是字符串类型: {type(text)}")

            print("❌ 未能提取到有效文本")
            return None

        except Exception as e:
            print(f"❌ 文本提取错误: {e}")
            import traceback
            print(f"📋 详细错误:\n{traceback.format_exc()}")
            return None

    def _save_transcript(self, timestamp: str, text: str):
        """
        保存转录结果到文件

        Args:
            timestamp: 时间戳
            text: 识别文本
        """
        try:
            with open(self.transcript_file_path, 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {text}\n")
                f.flush()
        except Exception as e:
            print(f"❌ 转录保存错误: {e}")

    def start_recording(self) -> bool:
        """
        开始录音和识别

        Returns:
            bool: 启动是否成功
        """
        if self.is_recording:
            print("⚠️  录音已在进行中")
            return False

        print("\n🚀 启动实时语音转录...")

        # 检查音频设备
        if not self._check_audio_devices():
            return False

        # 初始化文件
        if not self._initialize_files():
            return False

        try:
            # 设置状态
            self.is_recording = True
            self.is_running = True
            self.stats['start_time'] = time.time()

            # 启动音频处理线程
            self.processing_thread = threading.Thread(target=self._audio_processing_thread)
            self.processing_thread.daemon = True
            self.processing_thread.start()

            # 启动音频流
            stream_params = {
                'samplerate': self.sample_rate,
                'channels': self.channels,
                'dtype': self.dtype,
                'blocksize': self.chunk_size,
                'callback': self._audio_callback
            }

            # 如果指定了音频设备，添加设备参数
            if self.audio_device is not None:
                stream_params['device'] = self.audio_device
                print(f"🎤 使用指定音频设备: {self.audio_device}")

            try:
                self.audio_stream = sd.InputStream(**stream_params)
                self.audio_stream.start()
                print("✅ 录音已开始")
            except Exception as device_error:
                print(f"❌ 指定设备启动失败: {device_error}")
                
                # 如果指定设备失败，尝试使用默认设备
                if self.audio_device is not None:
                    print("🔄 尝试使用默认音频设备...")
                    stream_params_default = stream_params.copy()
                    stream_params_default.pop('device', None)  # 移除设备指定
                    
                    try:
                        self.audio_stream = sd.InputStream(**stream_params_default)
                        self.audio_stream.start()
                        print("✅ 使用默认设备录音已开始")
                        self.audio_device = None  # 标记为使用默认设备
                    except Exception as default_error:
                        print(f"❌ 默认设备也启动失败: {default_error}")
                        raise default_error
                else:
                    raise device_error

            print("💡 按 Ctrl+C 停止录音")
            print("-" * 50)

            return True

        except Exception as e:
            print(f"❌ 录音启动失败: {e}")
            self.is_recording = False
            self.is_running = False
            return False

    def stop_recording(self):
        """停止录音和识别"""
        if not self.is_recording:
            print("⚠️  录音未在进行中")
            return

        print("\n🛑 正在停止录音...")

        try:
            # 停止录音状态
            self.is_recording = False
            self.is_running = False

            # 停止音频流
            if hasattr(self, 'audio_stream') and self.audio_stream:
                self.audio_stream.stop()
                self.audio_stream.close()

            # 等待处理线程结束
            if hasattr(self, 'processing_thread') and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=3.0)

            # 处理剩余的音频数据
            self._process_remaining_audio()

            # 关闭文件
            if self.wav_file:
                self.wav_file.close()
                self.wav_file = None

            # 计算统计信息
            self._calculate_final_stats()

            print("✅ 录音已停止")

        except Exception as e:
            print(f"❌ 停止录音时出错: {e}")

    def _process_remaining_audio(self):
        """处理剩余的音频数据"""
        try:
            # 处理队列中剩余的音频
            while not self.audio_queue.empty():
                try:
                    audio_chunk = self.audio_queue.get_nowait()
                    self.audio_buffer.append(audio_chunk)

                    # 保存到WAV文件
                    audio_int16 = (audio_chunk * 32767).astype(np.int16)
                    if self.wav_file:
                        self.wav_file.writeframes(audio_int16.tobytes())

                except queue.Empty:
                    break

            # 处理最后的音频缓冲区
            if self.audio_buffer:
                print("🔄 处理剩余音频数据...")
                # 合并所有剩余音频
                audio_data = np.concatenate(self.audio_buffer)
                
                # 将2D音频数据flatten为1D
                if len(audio_data.shape) == 2:
                    audio_data = audio_data.flatten()
                
                if len(audio_data) > 0:
                    try:
                        # 最后一次识别，设置is_final=True
                        result = self.model.generate(
                            input=audio_data,
                            cache=self.recognition_cache,
                            is_final=True,  # 最终结果
                            chunk_size=self.chunk_size_config,
                            encoder_chunk_look_back=self.encoder_chunk_look_back,
                            decoder_chunk_look_back=self.decoder_chunk_look_back
                        )
                        
                        if result:
                            text = self._extract_text_from_result(result)
                            if text and text.strip():
                                timestamp = datetime.now().strftime('%H:%M:%S')
                                print(f"✅ [最终] [{timestamp}] {text}")
                                self._save_transcript(timestamp, f"[最终] {text}")
                                self.stats['recognition_count'] += 1
                                
                    except Exception as e:
                        print(f"❌ 最终识别失败: {e}")

        except Exception as e:
            print(f"❌ 处理剩余音频时出错: {e}")

    def _calculate_final_stats(self):
        """计算最终统计信息"""
        try:
            if self.stats['start_time']:
                self.stats['total_duration'] = time.time() - self.stats['start_time']

            if self.audio_file_path and self.audio_file_path.exists():
                self.stats['audio_file_size'] = self.audio_file_path.stat().st_size

        except Exception as e:
            print(f"❌ 统计计算错误: {e}")

    def print_final_stats(self):
        """打印最终统计信息"""
        print("\n" + "=" * 80)
        print("📊 录音会话统计信息")
        print("=" * 80)

        # 时间统计
        duration = self.stats.get('total_duration', 0)
        print(f"⏱️  录音时长: {duration:.2f} 秒 ({duration/60:.1f} 分钟)")

        # 文件统计
        if self.audio_file_path and self.audio_file_path.exists():
            file_size_mb = self.stats.get('audio_file_size', 0) / 1024 / 1024
            print(f"📁 音频文件: {self.audio_file_path}")
            print(f"📏 文件大小: {file_size_mb:.2f} MB")

        if self.transcript_file_path and self.transcript_file_path.exists():
            print(f"📄 转录文件: {self.transcript_file_path}")

        # 处理统计
        print(f"🎵 音频块数: {self.stats.get('total_chunks', 0)}")
        print(f"🎤 识别次数: {self.stats.get('recognition_count', 0)}")

        # 平均统计
        if duration > 0:
            chunks_per_sec = self.stats.get('total_chunks', 0) / duration
            recognition_per_min = self.stats.get('recognition_count', 0) / (duration / 60)
            print(f"📈 平均处理: {chunks_per_sec:.1f} 块/秒")
            print(f"📈 平均识别: {recognition_per_min:.1f} 次/分钟")

        print("=" * 80)

    def run_interactive_mode(self):
        """运行交互模式"""
        try:
            while self.is_recording:
                # 显示实时状态
                if self.stats['start_time']:
                    current_duration = time.time() - self.stats['start_time']
                    print(f"\r🎤 录音中... {current_duration:.1f}s | "
                          f"识别: {self.stats['recognition_count']} 次 | "
                          f"音频块: {self.stats['total_chunks']}", end='', flush=True)

                time.sleep(1.0)

        except KeyboardInterrupt:
            pass  # 由信号处理器处理


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="FunASR 实时语音转录系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python stream.py                                    # 使用默认模型路径
  python stream.py -m /path/to/model                  # 指定模型路径
  python stream.py -o ./recordings                    # 指定输出目录
  python stream.py -m /path/to/model -o ./output      # 指定模型和输出目录

注意:
  - 确保麦克风设备可用
  - 模型路径应指向FunASR流式模型目录
  - 按 Ctrl+C 停止录音
        """
    )

    parser.add_argument(
        '-m', '--model',
        type=str,
        default='/home/jbj/openai/modle/funasr/paraformer-zh-streaming',
        help='FunASR流式模型路径 (默认: /home/jbj/openai/modle/funasr/paraformer-zh-streaming)'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./output',
        help='输出文件目录 (默认: ./output)'
    )

    parser.add_argument(
        '--compute-device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cpu',
        help='推理设备 (默认: cpu)'
    )

    parser.add_argument(
        '--sample-rate',
        type=int,
        default=16000,
        help='音频采样率 (默认: 16000)'
    )

    parser.add_argument(
        '--chunk-size',
        type=int,
        default=1024,
        help='音频块大小 (默认: 1024)'
    )

    parser.add_argument(
        '--list-devices',
        action='store_true',
        help='列出可用的音频设备并退出'
    )

    parser.add_argument(
        '-ad', '--audio-device',
        type=int,
        default=None,
        help='指定音频输入设备ID (使用 --list-devices 查看可用设备)'
    )

    args = parser.parse_args()

    # 列出音频设备
    if args.list_devices:
        print("🔍 可用的音频设备:")
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]

            for i, device in enumerate(input_devices):
                default_mark = " (默认)" if device == sd.query_devices(kind='input') else ""
                print(f"  {i}: {device['name']}{default_mark}")
                print(f"     最大输入声道: {device['max_input_channels']}")
                print(f"     默认采样率: {device['default_samplerate']}")
                print()
        except Exception as e:
            print(f"❌ 获取设备列表失败: {e}")
        return

    # 创建实时ASR系统
    asr_system = RealTimeASR(
        model_path=args.model,
        output_dir=args.output,
        audio_device=args.audio_device
    )

    # 更新配置
    asr_system.sample_rate = args.sample_rate
    asr_system.chunk_size = args.chunk_size

    try:
        # 打印头部信息
        asr_system._print_header()

        # 加载模型
        if not asr_system.load_model():
            print("❌ 模型加载失败，程序退出")
            return 1

        # 开始录音
        if not asr_system.start_recording():
            print("❌ 录音启动失败，程序退出")
            return 1

        # 运行交互模式
        asr_system.run_interactive_mode()

    except KeyboardInterrupt:
        print("\n🛑 用户中断")
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
        return 1
    finally:
        # 停止录音
        asr_system.stop_recording()

        # 打印统计信息
        asr_system.print_final_stats()

        print("\n👋 程序已退出")

    return 0


if __name__ == "__main__":
    sys.exit(main())