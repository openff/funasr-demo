#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR WebSocket 实时语音转录服务器
=================================

基于WebSocket的FunASR实时语音识别服务器，支持：
- WebSocket接收前端音频流
- 流式语音识别
- 音频和转录结果保存
- 实时结果返回

作者: AI Assistant
日期: 2024
"""

import os
import sys
import time
import wave
import asyncio
import json
import base64
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import signal

# 检查并导入必要的依赖
try:
    import numpy as np
    import websockets
    from funasr import AutoModel
except ImportError as e:
    print(f"❌ 错误：缺少必要的依赖包 - {e}")
    print("📦 请安装依赖包：")
    print("   pip install numpy websockets funasr")
    sys.exit(1)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class WebSocketASRServer:
    """WebSocket实时语音识别服务器"""

    def __init__(self, model_path: str, output_dir: str = "./output", host: str = "localhost", port: int = 8765):
        """
        初始化WebSocket ASR服务器

        Args:
            model_path: FunASR流式模型路径
            output_dir: 输出文件目录
            host: WebSocket服务器主机
            port: WebSocket服务器端口
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.host = host
        self.port = port

        # 音频参数配置
        self.sample_rate = 16000  # 16kHz采样率
        self.channels = 1         # 单声道
        self.dtype = np.float32   # 音频数据类型

        # 系统状态
        self.model = None
        self.is_running = False

        # 流式处理配置
        self.chunk_size_config = [0, 5, 5]  # [0, 50, 5] 3000ms (3秒) 默认60ms 50*60=3000ms
        self.encoder_chunk_look_back = 5  # encoder自注意力回望的chunk数量
        self.decoder_chunk_look_back = 5  # decoder交叉注意力回望的encoder chunk数量
        self.chunk_stride = self.chunk_size_config[1] * 960  # 3000ms对应的采样点数  50*960=48000/16000=3

        # 客户端连接管理
        self.clients = {}  # 存储每个客户端的状态

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 设置信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """处理中断信号"""
        logger.info(f"接收到中断信号 ({signum})，正在安全退出...")
        self.is_running = False
        sys.exit(0)

    def _print_header(self):
        """打印程序头部信息"""
        print("=" * 80)
        print("🎤 FunASR WebSocket 实时语音转录服务器")
        print("=" * 80)
        print(f"📁 模型路径: {self.model_path}")
        print(f"📂 输出目录: {self.output_dir}")
        print(f"🔊 音频配置: {self.sample_rate}Hz, {self.channels}声道")
        print(f"🌐 服务器地址: ws://{self.host}:{self.port}")
        print(f"⏰ 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

    async def load_model(self) -> bool:
        """
        加载FunASR流式模型

        Returns:
            bool: 加载是否成功
        """
        logger.info("正在加载FunASR流式模型...")

        if not self.model_path.exists():
            logger.error(f"模型路径不存在: {self.model_path}")
            return False

        try:
            # 尝试加载模型
            logger.info("尝试标准加载方式...")
            self.model = AutoModel(
                model=str(self.model_path),
                trust_remote_code=False,
                device="cpu",  # 可以改为 "cuda" 如果有GPU
            )
            logger.info("标准方式加载成功")

            # 测试模型调用
            logger.info("测试模型调用...")
            test_audio = np.zeros(1600, dtype=np.float32)  # 0.1秒的静音
            test_result = self.model.generate(input=test_audio)
            logger.info(f"测试结果类型: {type(test_result)}")

            return True

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False

    def _initialize_client_session(self, client_id: str):
        """初始化客户端会话"""
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 音频文件路径
        audio_file_path = self.output_dir / f"recording_{client_id}_{session_timestamp}.wav"
        
        # 转录文件路径
        transcript_file_path = self.output_dir / f"transcript_{client_id}_{session_timestamp}.txt"

        try:
            # 初始化WAV文件
            wav_file = wave.open(str(audio_file_path), 'wb')
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(2)  # 16位
            wav_file.setframerate(self.sample_rate)

            # 创建转录文件并写入头部信息
            with open(transcript_file_path, 'w', encoding='utf-8') as f:
                f.write(f"# FunASR WebSocket 实时语音转录结果\n")
                f.write(f"# 录制时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 音频文件: {audio_file_path.name}\n")
                f.write(f"# 客户端ID: {client_id}\n")
                f.write(f"# 模型: {self.model_path.name}\n")
                f.write("# " + "="*50 + "\n\n")

            # 存储客户端状态
            self.clients[client_id] = {
                'audio_file_path': audio_file_path,
                'transcript_file_path': transcript_file_path,
                'wav_file': wav_file,
                'audio_buffer': [],
                'recognition_cache': {},
                'stats': {
                    'start_time': time.time(),
                    'total_chunks': 0,
                    'recognition_count': 0
                }
            }

            logger.info(f"客户端 {client_id} 会话初始化成功")
            logger.info(f"音频文件: {audio_file_path}")
            logger.info(f"转录文件: {transcript_file_path}")

            return True

        except Exception as e:
            logger.error(f"客户端 {client_id} 会话初始化失败: {e}")
            return False

    def _cleanup_client_session(self, client_id: str):
        """清理客户端会话"""
        if client_id in self.clients:
            client_data = self.clients[client_id]
            
            # 关闭WAV文件
            if 'wav_file' in client_data and client_data['wav_file']:
                client_data['wav_file'].close()
            
            # 处理剩余音频数据
            self._process_remaining_audio(client_id)
            
            # 删除客户端数据
            del self.clients[client_id]
            
            logger.info(f"客户端 {client_id} 会话已清理")

    def _process_remaining_audio(self, client_id: str):
        """处理剩余的音频数据"""
        if client_id not in self.clients:
            return
            
        client_data = self.clients[client_id]
        audio_buffer = client_data['audio_buffer']
        
        if not audio_buffer:
            return
            
        try:
            # 合并所有剩余音频
            audio_data = np.concatenate(audio_buffer)
            
            if len(audio_data) > 0:
                # 最后一次识别，设置is_final=True
                result = self.model.generate(
                    input=audio_data,
                    cache=client_data['recognition_cache'],
                    is_final=True,  # 最终结果
                    chunk_size=self.chunk_size_config,
                    encoder_chunk_look_back=self.encoder_chunk_look_back,
                    decoder_chunk_look_back=self.decoder_chunk_look_back
                )
                
                if result:
                    text = self._extract_text_from_result(result)
                    if text and text.strip():
                        timestamp = datetime.now().strftime('%H:%M:%S')
                        logger.info(f"客户端 {client_id} 最终识别: {text}")
                        self._save_transcript(client_id, timestamp, f"[最终] {text}")
                        client_data['stats']['recognition_count'] += 1
                        
        except Exception as e:
            logger.error(f"处理客户端 {client_id} 剩余音频时出错: {e}")

    def _extract_text_from_result(self, result):
        """从模型结果中提取文本"""
        try:
            text = None

            # 情况1: 结果是列表
            if isinstance(result, list):
                if len(result) > 0:
                    first_item = result[0]
                    if isinstance(first_item, dict):
                        # 尝试不同的键名
                        for key in ['text', 'transcript', 'result', 'output']:
                            if key in first_item:
                                text = first_item[key]
                                break
                    elif isinstance(first_item, str):
                        text = first_item
                    elif isinstance(first_item, list) and len(first_item) > 0:
                        # 嵌套列表情况
                        if isinstance(first_item[0], dict):
                            for key in ['text', 'transcript', 'result', 'output']:
                                if key in first_item[0]:
                                    text = first_item[0][key]
                                    break

            # 情况2: 结果是字典
            elif isinstance(result, dict):
                for key in ['text', 'transcript', 'result', 'output', 'sentence']:
                    if key in result:
                        text = result[key]
                        break

            # 情况3: 结果是字符串
            elif isinstance(result, str):
                text = result

            # 清理文本
            if text and isinstance(text, str):
                text = text.strip()
                if text:
                    return text

            return None

        except Exception as e:
            logger.error(f"文本提取错误: {e}")
            return None

    def _save_transcript(self, client_id: str, timestamp: str, text: str):
        """保存转录结果到文件"""
        if client_id not in self.clients:
            return

        try:
            client_data = self.clients[client_id]
            with open(client_data['transcript_file_path'], 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {text}\n")
                f.flush()
        except Exception as e:
            logger.error(f"转录保存错误: {e}")

    async def _process_audio_chunk(self, client_id: str, audio_data: np.ndarray):
        """处理音频块进行语音识别"""
        if client_id not in self.clients:
            return None

        client_data = self.clients[client_id]

        try:
            # 添加到音频缓冲区
            client_data['audio_buffer'].append(audio_data)

            # 保存到WAV文件
            audio_int16 = (audio_data * 32767).astype(np.int16)
            if client_data['wav_file']:
                client_data['wav_file'].writeframes(audio_int16.tobytes())

            # 当缓冲区达到一个chunk的大小时进行语音识别
            current_buffer_length = sum(len(chunk) for chunk in client_data['audio_buffer'])
            if current_buffer_length >= self.chunk_stride:
                return await self._process_streaming_chunk(client_id)

            return None

        except Exception as e:
            logger.error(f"音频处理错误: {e}")
            return None

    async def _process_streaming_chunk(self, client_id: str):
        """按照流式模型要求处理固定大小的音频chunk"""
        if client_id not in self.clients:
            return None

        client_data = self.clients[client_id]
        audio_buffer = client_data['audio_buffer']

        try:
            if not audio_buffer:
                return None

            # 合并当前缓冲区的音频数据
            audio_data = np.concatenate(audio_buffer)

            # 提取一个chunk的数据
            if len(audio_data) >= self.chunk_stride:
                # 提取当前chunk
                speech_chunk = audio_data[:self.chunk_stride]

                # 检查音频数据质量
                max_amplitude = np.max(np.abs(speech_chunk))
                if max_amplitude < 0.001:  # 静音检测
                    logger.debug(f"客户端 {client_id} 音频信号很弱，跳过识别")
                    result_text = None
                else:
                    logger.debug(f"客户端 {client_id} 处理音频chunk: 长度={len(speech_chunk)}, 最大振幅={max_amplitude:.4f}")

                    # 执行流式识别
                    try:
                        result = self.model.generate(
                            input=speech_chunk,
                            cache=client_data['recognition_cache'],
                            is_final=False,  # 非最终结果
                            chunk_size=self.chunk_size_config,
                            encoder_chunk_look_back=self.encoder_chunk_look_back,
                            decoder_chunk_look_back=self.decoder_chunk_look_back
                        )

                        # 处理识别结果
                        result_text = None
                        if result:
                            text = self._extract_text_from_result(result)
                            if text and text.strip():
                                timestamp = datetime.now().strftime('%H:%M:%S')
                                logger.info(f"客户端 {client_id} 识别结果: {text}")
                                self._save_transcript(client_id, timestamp, text)
                                client_data['stats']['recognition_count'] += 1
                                result_text = text

                    except Exception as model_error:
                        logger.error(f"模型调用失败: {model_error}")
                        result_text = None

                # 更新缓冲区：保留剩余的音频数据
                remaining_audio = audio_data[self.chunk_stride:]
                if len(remaining_audio) > 0:
                    # 将剩余音频重新组织为chunks
                    client_data['audio_buffer'] = []
                    chunk_size = 1024  # 原始chunk大小
                    for i in range(0, len(remaining_audio), chunk_size):
                        chunk = remaining_audio[i:i+chunk_size]
                        if len(chunk) == chunk_size:  # 只保留完整的chunk
                            client_data['audio_buffer'].append(chunk)
                else:
                    client_data['audio_buffer'] = []

                return result_text

        except Exception as e:
            logger.error(f"流式识别错误: {e}")
            return None

    async def handle_client(self, websocket, path):
        """处理客户端WebSocket连接"""
        client_id = f"{websocket.remote_address[0]}_{websocket.remote_address[1]}_{int(time.time())}"
        logger.info(f"新客户端连接: {client_id}")

        try:
            # 初始化客户端会话
            if not self._initialize_client_session(client_id):
                await websocket.send(json.dumps({
                    "type": "error",
                    "message": "会话初始化失败",
                    "timestamp": datetime.now().isoformat()
                }))
                return

            # 发送连接成功消息
            await websocket.send(json.dumps({
                "type": "connection_established",
                "client_id": client_id,
                "message": "连接成功，可以开始发送音频数据",
                "timestamp": datetime.now().isoformat()
            }))

            # 处理客户端消息
            async for message in websocket:
                try:
                    data = json.loads(message)

                    if data.get("type") == "audio_data":
                        # 解码音频数据
                        audio_base64 = data.get("data", "")
                        if audio_base64:
                            # Base64解码
                            audio_bytes = base64.b64decode(audio_base64)
                            # 转换为numpy数组
                            audio_data = np.frombuffer(audio_bytes, dtype=np.float32)

                            # 处理音频数据
                            result_text = await self._process_audio_chunk(client_id, audio_data)

                            # 如果有识别结果，发送给客户端
                            if result_text:
                                await websocket.send(json.dumps({
                                    "type": "recognition_result",
                                    "text": result_text,
                                    "timestamp": datetime.now().isoformat(),
                                    "is_final": False
                                }))

                    elif data.get("type") == "ping":
                        # 心跳响应
                        await websocket.send(json.dumps({
                            "type": "pong",
                            "timestamp": datetime.now().isoformat()
                        }))

                    else:
                        logger.warning(f"未知消息类型: {data.get('type')}")

                except json.JSONDecodeError:
                    logger.error("JSON解析错误")
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": "JSON格式错误",
                        "timestamp": datetime.now().isoformat()
                    }))
                except Exception as e:
                    logger.error(f"处理消息时出错: {e}")
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": f"处理错误: {str(e)}",
                        "timestamp": datetime.now().isoformat()
                    }))

        except websockets.exceptions.ConnectionClosed:
            logger.info(f"客户端 {client_id} 连接已关闭")
        except Exception as e:
            logger.error(f"客户端 {client_id} 处理错误: {e}")
        finally:
            # 清理客户端会话
            self._cleanup_client_session(client_id)

    async def start_server(self):
        """启动WebSocket服务器"""
        self.is_running = True
        logger.info(f"启动WebSocket服务器: ws://{self.host}:{self.port}")

        async with websockets.serve(self.handle_client, self.host, self.port):
            logger.info("WebSocket服务器已启动，等待客户端连接...")
            # 保持服务器运行
            while self.is_running:
                await asyncio.sleep(1)

    async def run(self):
        """运行服务器"""
        try:
            # 打印头部信息
            self._print_header()

            # 加载模型
            if not await self.load_model():
                logger.error("模型加载失败，程序退出")
                return 1

            # 启动WebSocket服务器
            await self.start_server()

        except KeyboardInterrupt:
            logger.info("用户中断")
        except Exception as e:
            logger.error(f"程序异常: {e}")
            return 1
        finally:
            self.is_running = False
            logger.info("服务器已停止")

        return 0


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="FunASR WebSocket 实时语音转录服务器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python websocket_server.py                                    # 使用默认配置
  python websocket_server.py -m /path/to/model                  # 指定模型路径
  python websocket_server.py -o ./recordings                    # 指定输出目录
  python websocket_server.py --host 0.0.0.0 --port 8765        # 指定服务器地址

注意:
  - 确保模型路径指向FunASR流式模型目录
  - 前端需要连接到指定的WebSocket地址
  - 按 Ctrl+C 停止服务器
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
        '--host',
        type=str,
        default='localhost',
        help='WebSocket服务器主机 (默认: localhost)'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=8765,
        help='WebSocket服务器端口 (默认: 8765)'
    )

    args = parser.parse_args()

    # 创建WebSocket ASR服务器
    server = WebSocketASRServer(
        model_path=args.model,
        output_dir=args.output,
        host=args.host,
        port=args.port
    )

    try:
        # 运行服务器
        return asyncio.run(server.run())
    except KeyboardInterrupt:
        logger.info("用户中断")
        return 0
    except Exception as e:
        logger.error(f"程序异常: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
