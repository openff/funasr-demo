#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR WebSocket 增强实时语音转录服务器
=====================================

基于WebSocket的FunASR增强实时语音识别服务器，支持：
- WebSocket接收前端音频流
- 流式语音识别 (ASR)
- 语音活动检测 (VAD)
- 实时说话人识别 (Speaker Diarization)
- 连接时序分类标点预测 (CT)
- 会话级文本累积和摘要生成
- 音频和转录结果保存
- 实时结果返回

作者: AI Assistant
日期: 2025-09-10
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
from typing import Optional, Dict, Any, List, Tuple
import signal

from qwen25_model import Qwen25Model

# 检查并导入必要的依赖
try:
    import numpy as np
    import websockets
    from funasr import AutoModel
    # 处理Python 3.8的zoneinfo兼容性问题
    try:
        import zoneinfo
    except ImportError:
        try:
            from backports import zoneinfo
            sys.modules['zoneinfo'] = zoneinfo
        except ImportError:
            print("⚠️ 警告: 无法导入zoneinfo，某些功能可能受限")

    # 导入说话人识别相关模块
    try:
        from modelscope.pipelines import pipeline
    except ImportError:
        print("⚠️ 警告: 无法导入ModelScope，说话人识别功能将被禁用")
        pipeline = None

    # 导入增强说话人识别模块
    try:
        from enhanced_speaker_recognition import EnhancedSpeakerRecognition
        print("✅ 增强说话人识别模块导入成功")
    except ImportError:
        print("⚠️ 警告：无法导入增强说话人识别模块，将使用原有实现")
        EnhancedSpeakerRecognition = None

except ImportError as e:
    print(f"❌ 错误：缺少必要的依赖包 - {e}")
    print("📦 请安装依赖包：")
    print("   pip install numpy websockets funasr modelscope scikit-learn")
    sys.exit(1)

# 初始化日志记录器（稍后在服务器初始化时配置）
logger = logging.getLogger(__name__)


class EnhancedWebSocketASRServer:
    """增强的WebSocket实时语音识别服务器，集成VAD、说话人识别、CT和摘要功能"""

    def __init__(self,
                 asr_model_path: str = "/home/jbj/openai/modle/funasr/paraformer-zh-streaming",
                 vad_model_path: str = "/home/jbj/openai/modle/funasr/fsmn-vad",
                 punc_model_path: str = "/home/jbj/openai/modle/funasr/ct-punc",
                 speaker_model_path: str = "/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common",
                 output_dir: str = "./output",
                 host: str = "172.25.2.118",
                 port: int = 8765,
                 device: str = "cpu"):
        """
        初始化增强的WebSocket ASR服务器

        Args:
            asr_model_path: FunASR流式模型路径
            vad_model_path: VAD模型路径
            punc_model_path: 标点预测模型路径
            speaker_model_path: 说话人识别模型路径
            output_dir: 输出文件目录
            host: WebSocket服务器主机
            port: WebSocket服务器端口
            device: 设备类型 ("cpu" 或 "cuda")
        """
        # 模型路径配置
        self.asr_model_path = Path(asr_model_path)
        self.vad_model_path = Path(vad_model_path)
        self.punc_model_path = Path(punc_model_path)
        self.speaker_model_path = Path(speaker_model_path)
        self.output_dir = Path(output_dir)
        self.host = host
        self.port = port
        self.device = device

        # 音频参数配置
        self.sample_rate = 16000  # 16kHz采样率
        self.channels = 1         # 单声道
        self.dtype = np.float32   # 音频数据类型

        # 模型实例
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_pipeline = None
        self.enhanced_speaker_recognizer = None  # 增强说话人识别器
        self.qwen25_model = Qwen25Model()
        self.qwen25_prompt_prefix = """
你是一个专业的会议记录员，需要对提供的会议转录文本进行高度精炼且全面的总结。
**核心要求：**
1.  **内容全面：** 总结必须完全覆盖文本中的所有核心事件、观点、批评和事实依据。要点数量**不设上限，完全由文本的信息量决定**，确保无重要信息遗漏。
2.  **格式严格：** 输出必须严格遵循“**总体标题**”后接“**数字序号列表**”的格式。列表前不允许有任何其他文字。
3.  **语言风格：** 语言需极度简洁、专业，直接陈述事实与结论，并保留原文中的**关键人物姓名、具体引用和核心论据**。
总结格式模板：
**[此处填写总体标题]**
1.  [第一条要点，包含具体细节]
2.  [第二条要点，包含具体细节]
3.  [第三条要点，包含具体细节]
... (根据内容动态增加更多要点)
请总结以下转录文本：
"""

        # 会议总结的提示词模板
        self.meeting_summary_prompt_prefix = """
你是一个专业的会议记录员，需要对提供的会议转录文本进行高度精炼且全面的总结。
**核心要求：**
1.  **内容全面：** 总结必须完全覆盖文本中的所有核心事件、观点、批评和事实依据。要点数量**不设上限，完全由文本的信息量决定**，确保无重要信息遗漏。
2.  **格式严格：** 输出必须严格遵循“**总体标题**”后接“**数字序号列表**”的格式。列表前不允许有任何其他文字。
3.  **语言风格：** 语言需极度简洁、专业，直接陈述事实与结论，并保留原文中的**关键人物姓名、具体引用和核心论据**。
**总结格式模板：**
**[此处填写总体标题]**
🎯 **主要议题**
1. [议题一]
2. [议题二]
3. [议题三]
✅ **关键决策与结论**
1. [决策一]
2. [决策二]
3. [决策三]
⏰ **重要时间节点**
1. [时间节点一]
2. [时间节点二]
👥 **责任人分配**
1. [责任人一]：[具体任务]
2. [责任人二]：[具体任务]
📝 **后续行动项**
1. [行动项一]
2. [行动项二]
... (根据内容动态增加更多要点)
请总结以下转录文本：
"""
        # 系统状态
        self.is_running = False

        # 流式处理配置
        self.chunk_size_config = [0, 50, 5]  # [0, 50, 5] 3000ms (3秒)
        self.encoder_chunk_look_back = 40  # encoder自注意力回望的chunk数量
        self.decoder_chunk_look_back = 10  # decoder交叉注意力回望的encoder chunk数量
        self.chunk_stride = self.chunk_size_config[1] * 960  # 3000ms对应的采样点数

        # VAD配置
        self.vad_chunk_size = [0, 10, 5]  # VAD chunk配置

        # 说话人识别配置
        self.speaker_buffer_duration = 10.0  # 说话人识别缓冲区时长(秒)
        self.speaker_buffer_size = int(self.speaker_buffer_duration * self.sample_rate)

        # 客户端连接管理
        self.clients = {}  # 存储每个客户端的状态

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 配置日志系统
        self._setup_logging()

        # 设置信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _setup_logging(self):
        """配置日志系统"""
        try:
            # 清除现有的处理器
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)

            # 设置日志级别
            logger.setLevel(logging.INFO)

            # 创建格式化器
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )

            # 控制台处理器
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

            # 文件处理器
            log_file_path = self.output_dir / "websocket_server.log"
            file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)  # 文件记录更详细的日志
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            # 错误日志文件处理器
            error_log_path = self.output_dir / "websocket_server_error.log"
            error_handler = logging.FileHandler(error_log_path, encoding='utf-8')
            error_handler.setLevel(logging.ERROR)
            error_handler.setFormatter(formatter)
            logger.addHandler(error_handler)

            # 防止日志传播到根记录器（避免重复日志）
            logger.propagate = False

            logger.info(f"日志系统已配置 - 日志文件: {log_file_path}")
            logger.info(f"错误日志文件: {error_log_path}")

        except Exception as e:
            print(f"日志配置失败: {e}")
            # 回退到基本配置
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )

    def _signal_handler(self, signum, frame):
        """处理中断信号"""
        logger.info(f"接收到中断信号 ({signum})，正在安全退出...")
        self.is_running = False
        sys.exit(0)

    def test_logging(self):
        """测试日志功能"""
        logger.info("🧪 测试日志功能...")
        logger.debug("这是一条DEBUG级别的日志")
        logger.info("这是一条INFO级别的日志")
        logger.warning("这是一条WARNING级别的日志")
        logger.error("这是一条ERROR级别的日志")
        logger.info("✅ 日志功能测试完成")

    def _print_header(self):
        """打印程序头部信息"""
        print("=" * 80)
        print("🎤 FunASR WebSocket 实时语音转录服务器")
        print("=" * 80)
        #print(f"📁 模型路径: {self.model_path}")
        print(f"📂 输出目录: {self.output_dir}")
        print(f"🔊 音频配置: {self.sample_rate}Hz, {self.channels}声道")
        print(f"🌐 服务器地址: ws://{self.host}:{self.port}")
        print(f"⏰ 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

        # 测试日志功能
        self.test_logging()

    async def load_models(self) -> bool:
        """
        加载所有模型：ASR、VAD、CT、说话人识别

        Returns:
            bool: 加载是否成功
        """
        logger.info("🔄 正在加载所有模型...")

        try:
            # 1. 加载ASR模型
            logger.info(f"📥 加载ASR模型: {self.asr_model_path}")
            if not self.asr_model_path.exists():
                logger.error(f"ASR模型路径不存在: {self.asr_model_path}")
                return False

            self.asr_model = AutoModel(
                model=str(self.asr_model_path),
                trust_remote_code=False,
                device=self.device,
                disable_update=True,
                model_revision="v2.0.4"
            )
            logger.info("✅ ASR模型加载成功")

            # 2. 加载VAD模型
            logger.info(f"📥 加载VAD模型: {self.vad_model_path}")
            if self.vad_model_path.exists():
                self.vad_model = AutoModel(
                    model=str(self.vad_model_path),
                    device=self.device,
                    disable_update=True,
                    model_revision="v2.0.4"
                )
                logger.info("✅ VAD模型加载成功")
            else:
                logger.warning(f"⚠️ VAD模型路径不存在: {self.vad_model_path}")

            # 3. 加载标点预测模型
            logger.info(f"📥 加载标点预测模型: {self.punc_model_path}")
            if self.punc_model_path.exists():
                self.punc_model = AutoModel(
                    model=str(self.punc_model_path),
                    device=self.device,
                    disable_update=True,
                    model_revision="v2.0.4"
                )
                logger.info("✅ 标点预测模型加载成功")
            else:
                logger.warning(f"⚠️ 标点预测模型路径不存在: {self.punc_model_path}")

            # 4. 加载说话人识别模型
            logger.info(f"📥 加载说话人识别模型: {self.speaker_model_path}")
            if pipeline and self.speaker_model_path.exists():
                try:
                    self.speaker_pipeline = pipeline(
                        task='speaker-diarization',
                        model=str(self.speaker_model_path),
                        device=self.device
                        # ,params={
                        #     'vad.min_speech_length': 0.3,
                        #     'segment.window_size': 0.5
                        # }
                    )
                    logger.info("✅ 说话人识别模型加载成功")
                except Exception as e:
                    logger.warning(f"⚠️ 说话人识别模型加载失败: {e}")
                    self.speaker_pipeline = None
            else:
                logger.warning("⚠️ 说话人识别功能不可用")

            # 5. 初始化增强说话人识别器
            if EnhancedSpeakerRecognition:
                try:
                    logger.info("📥 初始化增强说话人识别器...")
                    # 使用speech_campplus_sv模型路径
                    sv_model_path = "/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common"
                    self.enhanced_speaker_recognizer = EnhancedSpeakerRecognition(
                        model_path=sv_model_path,
                        device=self.device,
                        output_dir=str(self.output_dir),
                        max_speakers=10,
                        min_speakers=1
                    )
                    logger.info("✅ 增强说话人识别器初始化成功")
                except Exception as e:
                    logger.warning(f"⚠️ 增强说话人识别器初始化失败: {e}")
                    self.enhanced_speaker_recognizer = None
            else:
                logger.warning("⚠️ 增强说话人识别器不可用")

            # 测试ASR模型
            logger.info("🧪 测试ASR模型调用...")
            test_audio = np.zeros(1600, dtype=np.float32)  # 0.1秒的静音
            test_result = self.asr_model.generate(input=test_audio)
            logger.info(f"测试结果类型: {type(test_result)}")

            logger.info("🎉 所有模型加载完成！")
            return True

        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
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
                f.write(f"# FunASR WebSocket 增强实时语音转录结果\n")
                f.write(f"# 录制时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 音频文件: {audio_file_path.name}\n")
                f.write(f"# 客户端ID: {client_id}\n")
                f.write(f"# ASR模型: {self.asr_model_path.name}\n")
                f.write(f"# VAD模型: {self.vad_model_path.name if self.vad_model else 'N/A'}\n")
                f.write(f"# 标点模型: {self.punc_model_path.name if self.punc_model else 'N/A'}\n")
                f.write(f"# 说话人模型: {self.speaker_model_path.name if self.speaker_pipeline else 'N/A'}\n")
                f.write("# " + "="*50 + "\n\n")

            # 存储客户端状态
            self.clients[client_id] = {
                'audio_file_path': audio_file_path,
                'transcript_file_path': transcript_file_path,
                'wav_file': wav_file,
                'audio_buffer': [],
                'recognition_cache': {},
                'speaker_buffer': [],  # 说话人识别音频缓冲区
                'accumulated_text': [],  # 累积的文本用于摘要
                'parent_summary' : [], #累计每次总结。
                'speaker_segments': [],  # 说话人分段信息
                'current_speaker': None,  # 当前说话人
                'stats': {
                    'start_time': time.time(),
                    'total_chunks': 0,
                    'recognition_count': 0,
                    'speaker_changes': 0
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

            # 保存说话人embedding数据
            try:
                if self.enhanced_speaker_recognizer:
                    embedding_file = self.save_speaker_embeddings(client_id)
                    if embedding_file:
                        logger.info(f"客户端 {client_id} 的说话人embedding已保存: {embedding_file}")

                    # 记录说话人识别日志路径
                    log_file = self.get_speaker_recognition_log()
                    if log_file:
                        logger.info(f"说话人识别日志: {log_file}")
            except Exception as e:
                logger.error(f"保存客户端 {client_id} 说话人数据失败: {e}")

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
                #[{'key': 'rand_key_1t9EwL56nGisi', 'text': '喂喂一二'}]
                if result:
                    text = self._extract_text_from_result(result)
                    if text and text.strip():
                        timestamp = datetime.now().strftime('%H:%M:%S')
                        logger.info(f"客户端 {client_id} 最终识别: {text}")
                        self._save_transcript(client_id, timestamp, f"[最终] {text}")
                        client_data['stats']['recognition_count'] += 1
                        
        except Exception as e:
            logger.error(f"处理客户端 {client_id} 剩余音频时出错: {e}")

    def detect_voice_activity(self, audio: np.ndarray) -> bool:
        """
        使用VAD模型检测语音活动

        Args:
            audio: 音频数据

        Returns:
            是否检测到语音活动
        """
        if not self.vad_model:
            return True  # 如果没有VAD模型，默认认为有语音

        try:
            vad_result = self.vad_model.generate(input=audio)
            logger.debug(f"VAD结果: {vad_result}")

            # 解析VAD结果
            if vad_result and len(vad_result) > 0:
                for segment in vad_result:
                    if isinstance(segment, dict):
                        if 'text' in segment and segment['text']:
                            return True
                        if 'start' in segment and 'end' in segment:
                            if segment['end'] > segment['start']:
                                return True
                    elif isinstance(segment, list) and len(segment) > 0:
                        return True
                return len(vad_result) > 0
            return False

        except Exception as e:
            logger.error(f"VAD检测失败: {e}")
            return True  # 如果VAD失败，默认认为有语音

    def add_punctuation(self, text: str) -> str:
        """
        使用CT模型为文本添加标点

        Args:
            text: 原始文本

        Returns:
            添加标点后的文本
        """
        if not text or not text.strip() or not self.punc_model:
            return text

        try:
            punc_result = self.punc_model.generate(input=text)
            logger.debug(f"标点预测结果: {punc_result}")

            if punc_result and len(punc_result) > 0:
                if isinstance(punc_result[0], dict) and 'text' in punc_result[0]:
                    return punc_result[0]['text']
                elif isinstance(punc_result[0], str):
                    return punc_result[0]
                else:
                    return str(punc_result[0])
            return text

        except Exception as e:
            logger.error(f"标点预测失败: {e}")
            return text

    def identify_speaker(self, audio_buffer: List[np.ndarray], client_id: str = "") -> Optional[int]:
        """
        使用增强说话人识别模型识别当前说话人
        基于embedding提取和K-means聚类的实现

        Args:
            audio_buffer: 音频缓冲区
            client_id: 客户端ID，用于日志记录

        Returns:
            说话人ID，如果识别失败返回None
        """
        # 优先使用增强说话人识别器
        if self.enhanced_speaker_recognizer and audio_buffer:
            try:
                # 合并音频数据
                audio_data = np.concatenate(audio_buffer)

                # 检查音频长度，至少需要1秒用于说话人识别
                min_duration = 3.0  # 最小1秒
                if len(audio_data) < self.sample_rate * min_duration:
                    logger.debug(f"音频长度不足({len(audio_data)/self.sample_rate:.2f}秒)，跳过说话人识别")
                    return None

                # 限制音频长度，避免处理时间过长
                max_duration = 8.0  # 最大8秒
                if len(audio_data) > self.sample_rate * max_duration:
                    # 取最后8秒的音频
                    audio_data = audio_data[-int(self.sample_rate * max_duration):]

                # 生成时间戳和段落信息
                timestamp = datetime.now().strftime('%H:%M:%S')
                segment_info = f"客户端{client_id}_音频段_{len(audio_data)/self.sample_rate:.2f}秒"

                # 使用增强说话人识别器
                speaker_id = self.enhanced_speaker_recognizer.add_audio_segment(
                    audio_data=audio_data,
                    timestamp=timestamp,
                    segment_info=segment_info
                )

                if speaker_id is not None:
                    logger.debug(f"增强说话人识别成功: 说话人{speaker_id}")
                    return speaker_id
                else:
                    logger.debug("增强说话人识别失败，尝试使用原有方法")

            except Exception as e:
                logger.error(f"增强说话人识别失败: {e}")

        # 回退到原有的说话人识别方法
        #return self._fallback_speaker_identification(audio_buffer)
        return -1

    def _fallback_speaker_identification(self, audio_buffer: List[np.ndarray]) -> Optional[int]:
        """
        回退的说话人识别方法（原有实现）

        Args:
            audio_buffer: 音频缓冲区

        Returns:
            说话人ID，如果识别失败返回None
        """
        if not self.speaker_pipeline or not audio_buffer:
            logger.debug("说话人识别模型未加载或音频缓冲区为空")
            return None

        try:
            # 合并音频数据
            audio_data = np.concatenate(audio_buffer)

            # 检查音频长度，至少需要1秒用于说话人识别
            min_duration = 1.0  # 最小1秒
            if len(audio_data) < self.sample_rate * min_duration:
                logger.debug(f"音频长度不足({len(audio_data)/self.sample_rate:.2f}秒)，跳过说话人识别")
                return None

            # 限制音频长度，避免处理时间过长
            max_duration = 5.0  # 最大5秒
            if len(audio_data) > self.sample_rate * max_duration:
                # 取最后5秒的音频
                audio_data = audio_data[-int(self.sample_rate * max_duration):]

            logger.debug(f"说话人识别音频长度: {len(audio_data)/self.sample_rate:.2f}秒")

            # 保存临时音频文件用于说话人识别
            temp_audio_path = self.output_dir / f"temp_speaker_{int(time.time())}.wav"

            try:
                # 写入临时音频文件
                with wave.open(str(temp_audio_path), 'wb') as wav_file:
                    wav_file.setnchannels(self.channels)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(self.sample_rate)
                    audio_int16 = (audio_data * 32767).astype(np.int16)
                    wav_file.writeframes(audio_int16.tobytes())

                # 执行说话人识别
                result = self.speaker_pipeline(str(temp_audio_path))
                logger.debug(f"说话人识别原始结果: {result}")

                # 解析说话人识别结果
                speaker_id = self._parse_speaker_result(result)
                if speaker_id is not None:
                    logger.debug(f"识别到说话人: {speaker_id}")
                    return speaker_id
                else:
                    logger.debug("未能解析出说话人ID")
                    return None

            finally:
                # 清理临时文件
                if temp_audio_path.exists():
                    temp_audio_path.unlink()

        except Exception as e:
            logger.error(f"说话人识别失败: {e}")
            return None

    def _parse_speaker_result(self, result) -> Optional[int]:
        """
        解析说话人识别结果

        Args:
            result: 说话人识别模型的原始结果

        Returns:
            说话人ID，如果解析失败返回None
        """
        try:
            # 处理ModelScope pipeline的输出格式
            if isinstance(result, dict) and 'text' in result:
                segments = result['text']
                if segments and len(segments) > 0:
                    # 取最后一个时间段的说话人（最新的说话人）
                    last_segment = segments[-1]
                    if isinstance(last_segment, list) and len(last_segment) >= 3:
                        # 格式: [start_time, end_time, speaker_id]
                        speaker_id = int(last_segment[2])
                        return speaker_id
                    elif isinstance(last_segment, dict):
                        # 格式: {'start': ..., 'end': ..., 'speaker': ...}
                        if 'speaker' in last_segment:
                            return int(last_segment['speaker'])

            # 如果是列表格式
            elif isinstance(result, list) and len(result) > 0:
                last_item = result[-1]
                if isinstance(last_item, list) and len(last_item) >= 3:
                    return int(last_item[2])
                elif isinstance(last_item, dict) and 'speaker' in last_item:
                    return int(last_item['speaker'])

            return None

        except (ValueError, TypeError, IndexError) as e:
            logger.error(f"解析说话人结果失败: {e}")
            return None

    def _extract_text_from_result(self, result):
        """从模型结果中提取文本"""
        try:
            text = None
            logger.debug(f"ASR结果: {result}")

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

    def generate_summary(self, client_id: str) -> str:
        """
        生成会话摘要，对累积的ASR转录数据进行CT-PUNC标点预测处理

        Args:
            client_id: 客户端ID

        Returns:
            生成的摘要文本
        """
        if client_id not in self.clients:
            return "会话不存在"

        client_data = self.clients[client_id]
        accumulated_text = client_data.get('accumulated_text', [])
        parent_summary = client_data.get('parent_summary', [])
        if not accumulated_text:
            return "暂无转录内容可供摘要"

        try:
            # 合并所有原始ASR文本
            full_text = " ".join(accumulated_text)
            logger.info(f"客户端 {client_id} 原始文本: {full_text}")

            # 使用CT-PUNC模型进行标点预测处理
            processed_text = self.add_punctuation(full_text)
            logger.info(f"客户端 {client_id} CT处理后文本: {processed_text}")

            # 处理示例：
            # 输入：然后我再说一下我们这个议程哈就是我会
            # 输出：然后我再说一下我们这个议程哈，就是我。

            prompt_prefix = self.qwen25_prompt_prefix + processed_text
            logger.info(f"客户端 {client_id} Qwen25输入: {prompt_prefix}")
            result = self.qwen25_model.generate_blocking(prompt_prefix)
            logger.info(f"客户端 {client_id} Qwen25输出: {result}")

            if(result):
                parent_summary.append(result)
                accumulated_text.clear()
            else:
                return "暂无转录内容可供摘要"
            # 按句号分割处理后的文本
            # sentences = processed_text.split('。')
            # sentences = [s.strip() for s in sentences if s.strip()]

            # 统计信息
            # original_chars = len(full_text)
            # processed_chars = len(processed_text)
            # total_sentences = len(sentences)
            # speaker_changes = client_data['stats'].get('speaker_changes', 0)
            # session_duration = time.time() - client_data['stats']['start_time']

            # 生成摘要
            summary_parts = []
            # summary_parts.append("📊 会话统计:")
            # summary_parts.append(f"   • 原始字符数: {original_chars}")
            # summary_parts.append(f"   • 处理后字符数: {processed_chars}")
            # summary_parts.append(f"   • 总句子数: {total_sentences}")
            # summary_parts.append(f"   • 说话人切换次数: {speaker_changes}")
            # summary_parts.append(f"   • 会话时长: {session_duration:.1f}秒")
            # summary_parts.append("")

            # # CT-PUNC处理对比
            # summary_parts.append("🔧 CT-PUNC标点预测处理:")
            # summary_parts.append(f"   原始文本: {full_text}")
            summary_parts.append(f"CT-PUNC处理后文本: {processed_text}")
            summary_parts.append(f"qwen2.5处理后文本: {result}")

            #增加deepseek-ai/DeepSeek-R1-Distill-Qwen-7B模块，总结后的内容返回。


            # 关键内容提取（使用处理后的文本）
            # if total_sentences > 0:
            #     summary_parts.append("📝 主要内容（已添加标点）:")
            #     if total_sentences <= 6:
            #         for i, sentence in enumerate(sentences):
            #             summary_parts.append(f"   {i+1}. {sentence}。")
            #     else:
            #         # 取前3句
            #         for i in range(min(3, total_sentences)):
            #             summary_parts.append(f"   {i+1}. {sentences[i]}。")

            #         if total_sentences > 6:
            #             summary_parts.append("   ...")

            #         # 取后3句
            #         for i in range(max(3, total_sentences-3), total_sentences):
            #             summary_parts.append(f"   {i+1}. {sentences[i]}。")

            # 添加增强说话人识别统计信息
            # if self.enhanced_speaker_recognizer:
            #     try:
            #         speaker_stats = self.enhanced_speaker_recognizer.get_speaker_statistics()
            #         summary_parts.append("")
            #         summary_parts.append("🎯 增强说话人识别统计:")
            #         summary_parts.append(f"   • 音频段数量: {speaker_stats['total_segments']}")
            #         summary_parts.append(f"   • 识别的说话人数: {speaker_stats['total_speakers']}")
            #         summary_parts.append(f"   • Embedding数量: {speaker_stats['embeddings_count']}")
            #         summary_parts.append(f"   • 日志文件: {speaker_stats['log_file']}")
            #     except Exception as e:
            #         logger.warning(f"获取说话人统计信息失败: {e}")

            return "\n".join(summary_parts)

        except Exception as e:
            logger.error(f"摘要生成失败: {e}")
            return f"摘要生成失败: {str(e)}"

    def generate_meeting_summary(self, client_id: str) -> str:
        """
        生成会议总结，基于 parent_summary 中积累的所有摘要片段进行二次汇总

        Args:
            client_id: 客户端ID

        Returns:
            生成的会议总结报告
        """
        if client_id not in self.clients:
            return "会话不存在"

        client_data = self.clients[client_id]
        parent_summary = client_data.get('parent_summary', [])

        if not parent_summary:
            return "暂无摘要数据可供会议总结，请先进行一些对话并生成摘要"

        try:
            # 合并所有摘要片段
            all_summaries = "\n\n".join([f"摘要片段 {i+1}:\n{summary}" for i, summary in enumerate(parent_summary)])
            logger.info(f"客户端 {client_id} 会议总结输入摘要片段数量: {len(parent_summary)}")
            logger.debug(f"客户端 {client_id} 合并的摘要内容: {all_summaries}")

            # 构建会议总结提示词
            meeting_prompt = self.meeting_summary_prompt_prefix + all_summaries
            logger.info(f"客户端 {client_id} 会议总结Qwen25输入长度: {len(meeting_prompt)} 字符")

            # 使用 Qwen2.5 模型生成会议总结
            meeting_summary = self.qwen25_model.generate_blocking(meeting_prompt)
            logger.info(f"客户端 {client_id} 会议总结Qwen25输出: {meeting_summary}")

            if not meeting_summary or not meeting_summary.strip():
                return "会议总结生成失败，请稍后重试"

            # 添加统计信息
            summary_stats = []
            summary_stats.append("=" * 50)
            summary_stats.append("📊 会议总结统计信息")
            summary_stats.append("=" * 50)
            summary_stats.append(f"摘要片段数量: {len(parent_summary)}")
            summary_stats.append(f"总结生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            summary_stats.append(f"客户端ID: {client_id}")

            # 会话统计
            session_duration = time.time() - client_data['stats']['start_time']
            summary_stats.append(f"会话总时长: {session_duration:.1f}秒")
            summary_stats.append(f"识别次数: {client_data['stats'].get('recognition_count', 0)}")
            summary_stats.append(f"说话人切换次数: {client_data['stats'].get('speaker_changes', 0)}")

            # 增强说话人识别统计
            if self.enhanced_speaker_recognizer:
                try:
                    speaker_stats = self.enhanced_speaker_recognizer.get_speaker_statistics()
                    summary_stats.append(f"识别的说话人数: {speaker_stats['total_speakers']}")
                    summary_stats.append(f"音频段数量: {speaker_stats['total_segments']}")
                except Exception as e:
                    logger.warning(f"获取说话人统计信息失败: {e}")

            summary_stats.append("=" * 50)

            # 组合最终结果
            final_result = meeting_summary + "\n\n" + "\n".join(summary_stats)

            # 保存会议总结到文件
            self._save_meeting_summary(client_id, final_result)

            return final_result

        except Exception as e:
            logger.error(f"会议总结生成失败: {e}")
            return f"会议总结生成失败: {str(e)}"

    def _save_meeting_summary(self, client_id: str, meeting_summary: str):
        """
        保存会议总结到文件

        Args:
            client_id: 客户端ID
            meeting_summary: 会议总结内容
        """
        if client_id not in self.clients:
            return

        try:
            client_data = self.clients[client_id]

            # 生成会议总结文件路径
            session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            summary_file_path = self.output_dir / f"meeting_summary_{client_id}_{session_timestamp}.txt"

            # 保存会议总结
            with open(summary_file_path, 'w', encoding='utf-8') as f:
                f.write(f"# 会议总结报告\n")
                f.write(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 客户端ID: {client_id}\n")
                f.write(f"# 基于摘要片段数量: {len(client_data.get('parent_summary', []))}\n")
                f.write(f"# " + "="*50 + "\n\n")
                f.write(meeting_summary)
                f.flush()

            logger.info(f"客户端 {client_id} 会议总结已保存到: {summary_file_path}")

        except Exception as e:
            logger.error(f"保存会议总结失败: {e}")

    def _save_transcript(self, client_id: str, timestamp: str, asr_text: str, speaker_id: Optional[int] = None):
        """
        保存转录结果到文件

        Args:
            client_id: 客户端ID
            timestamp: 时间戳
            asr_text: 原始ASR转录文本（不含标点）
            speaker_id: 说话人ID
        """
        if client_id not in self.clients:
            return

        try:
            client_data = self.clients[client_id]

            # 格式化输出文本：说话人X: [ASR转录数据]
            if speaker_id is not None:
                formatted_text = f"说话人{speaker_id}: {asr_text}"
            else:
                formatted_text = f"说话人未知: {asr_text}"

            # 保存到文件
            with open(client_data['transcript_file_path'], 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {formatted_text}\n")
                f.flush()

            # 添加原始ASR文本到累积文本（用于后续CT处理）
            client_data['accumulated_text'].append(asr_text)

        except Exception as e:
            logger.error(f"转录保存错误: {e}")

    def save_speaker_embeddings(self, client_id: str = "all") -> str:
        """
        保存说话人embedding数据

        Args:
            client_id: 客户端ID，如果为"all"则保存所有数据

        Returns:
            保存的文件路径
        """
        if not self.enhanced_speaker_recognizer:
            logger.warning("增强说话人识别器未初始化")
            return ""

        try:
            filename = f"speaker_embeddings_{client_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
            filepath = self.enhanced_speaker_recognizer.save_embeddings(filename)
            logger.info(f"说话人embedding已保存到: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"保存说话人embedding失败: {e}")
            return ""

    def get_speaker_recognition_log(self) -> str:
        """
        获取说话人识别日志文件路径

        Returns:
            日志文件路径
        """
        if not self.enhanced_speaker_recognizer:
            return ""

        try:
            stats = self.enhanced_speaker_recognizer.get_speaker_statistics()
            return stats.get('log_file', '')
        except Exception as e:
            logger.error(f"获取说话人日志路径失败: {e}")
            return ""

    async def _process_audio_chunk(self, client_id: str, audio_data: np.ndarray):
        """处理音频块进行增强语音识别（集成VAD、ASR、说话人识别、CT）"""
        if client_id not in self.clients:
            return None

        client_data = self.clients[client_id]

        try:
            # 添加到音频缓冲区
            client_data['audio_buffer'].append(audio_data)

            # 添加到说话人识别缓冲区
            client_data['speaker_buffer'].append(audio_data)

            # 保持说话人缓冲区大小
            speaker_buffer_length = sum(len(chunk) for chunk in client_data['speaker_buffer'])
            if speaker_buffer_length > self.speaker_buffer_size:
                # 移除旧的音频数据
                while speaker_buffer_length > self.speaker_buffer_size and client_data['speaker_buffer']:
                    removed_chunk = client_data['speaker_buffer'].pop(0)
                    speaker_buffer_length -= len(removed_chunk)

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
        """
        按照优化的流程处理音频chunk：
        audio_buffer → FSMN-VAD → speaker-diarization → paraformer-zh-streaming
        输出格式：说话人X: [ASR转录数据]
        """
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

                # 步骤1: FSMN-VAD 语音活动检测
                has_speech = self.detect_voice_activity(speech_chunk)
                if not has_speech:
                    logger.debug(f"客户端 {client_id} VAD检测：无语音活动")
                    self._update_audio_buffer(client_id, audio_data)
                    return None

                # 检查音频数据质量
                max_amplitude = np.max(np.abs(speech_chunk))
                if max_amplitude < 0.001:  # 静音检测
                    logger.debug(f"客户端 {client_id} 音频信号很弱，跳过识别")
                    self._update_audio_buffer(client_id, audio_data)
                    return None

                logger.debug(f"客户端 {client_id} 处理音频chunk: 长度={len(speech_chunk)}, 最大振幅={max_amplitude:.4f}")

                # 步骤2: speaker-diarization 说话人识别
                speaker_id = self.identify_speaker(client_data['speaker_buffer'], client_id)

                # 检查说话人是否切换
                if speaker_id is not None and client_data['current_speaker'] != speaker_id:
                    client_data['current_speaker'] = speaker_id
                    client_data['stats']['speaker_changes'] += 1
                    logger.info(f"客户端 {client_id} 说话人切换到: 说话人{speaker_id}")

                # 步骤3: paraformer-zh-streaming ASR语音识别
                try:
                    result = self.asr_model.generate(
                        input=speech_chunk,
                        cache=client_data['recognition_cache'],
                        is_final=False,  # 非最终结果
                        chunk_size=self.chunk_size_config,
                        encoder_chunk_look_back=self.encoder_chunk_look_back,
                        decoder_chunk_look_back=self.decoder_chunk_look_back
                    )

                    # 处理识别结果
                    result_data = None
                    if result:
                        asr_text = self._extract_text_from_result(result)
                        if asr_text and asr_text.strip():
                            # 格式化输出：说话人X: [ASR转录数据]
                            if speaker_id is not None:
                                formatted_text = f"说话人{speaker_id}: {asr_text}"
                            else:
                                formatted_text = f"说话人未知: {asr_text}"

                            # 保存结果（保存原始ASR文本用于后续CT处理）
                            timestamp = datetime.now().strftime('%H:%M:%S')
                            logger.info(f"客户端 {client_id} 识别结果: {formatted_text}")
                            self._save_transcript(client_id, timestamp, asr_text, speaker_id)
                            client_data['stats']['recognition_count'] += 1

                            # 准备返回数据
                            result_data = {
                                'text': formatted_text,  # 格式化的显示文本
                                'speaker_id': speaker_id,
                                'asr_text': asr_text,  # 原始ASR文本
                                'has_punctuation': False  # 实时处理不添加标点
                            }

                except Exception as model_error:
                    logger.error(f"ASR模型调用失败: {model_error}")
                    result_data = None

                # 更新缓冲区
                self._update_audio_buffer(client_id, audio_data)
                return result_data

        except Exception as e:
            logger.error(f"流式识别错误: {e}")
            return None

    def _update_audio_buffer(self, client_id: str, audio_data: np.ndarray):
        """更新音频缓冲区"""
        if client_id not in self.clients:
            return

        client_data = self.clients[client_id]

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
                            result_data = await self._process_audio_chunk(client_id, audio_data)

                            # 如果有识别结果，发送给客户端
                            if result_data:
                                response = {
                                    "type": "recognition_result",
                                    "timestamp": datetime.now().isoformat(),
                                    "is_final": False
                                }

                                # 根据返回数据类型处理
                                if isinstance(result_data, dict):
                                    response.update({
                                        "text": result_data.get('text', ''),
                                        "speaker_id": result_data.get('speaker_id'),
                                        "original_text": result_data.get('original_text', ''),
                                        "has_punctuation": result_data.get('has_punctuation', False)
                                    })
                                else:
                                    # 兼容旧格式
                                    response["text"] = str(result_data)

                                await websocket.send(json.dumps(response))
                            else:
                                await websocket.send(json.dumps({
                                    "type": "unframe"
                                }))
                    elif data.get("type") == "request_summary":
                        # 生成摘要请求
                        logger.info(f"客户端 {client_id} 请求生成摘要")
                        summary = self.generate_summary(client_id)

                        await websocket.send(json.dumps({
                            "type": "summary_result",
                            "summary": summary,
                            "timestamp": datetime.now().isoformat()
                        }))

                    elif data.get("type") == "request_meeting_summary":
                        # 生成会议总结请求
                        logger.info(f"客户端 {client_id} 请求生成会议总结")
                        meeting_summary = self.generate_meeting_summary(client_id)

                        await websocket.send(json.dumps({
                            "type": "meeting_summary_result",
                            "meeting_summary": meeting_summary,
                            "timestamp": datetime.now().isoformat()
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
            if not await self.load_models():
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
        description="FunASR WebSocket 增强实时语音转录服务器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python websocket_server.py                                    # 使用默认配置
  python websocket_server.py -m /path/to/asr_model              # 指定ASR模型路径
  python websocket_server.py -o ./recordings                    # 指定输出目录
  python websocket_server.py --host 0.0.0.0 --port 8765        # 指定服务器地址
  python websocket_server.py --device cuda                      # 使用GPU加速

功能特性:
  - 实时语音识别 (ASR)
  - 语音活动检测 (VAD)
  - 说话人识别和分离
  - 连接时序分类标点预测 (CT)
  - 会话级文本累积和摘要生成

注意:
  - 确保所有模型路径正确
  - 前端需要连接到指定的WebSocket地址
  - 按 Ctrl+C 停止服务器
        """
    )

    parser.add_argument(
        '-m', '--asr-model',
        type=str,
        default='/home/jbj/openai/modle/funasr/paraformer-zh-streaming',
        help='FunASR流式模型路径 (默认: /home/jbj/openai/modle/funasr/paraformer-zh-streaming)'
    )

    parser.add_argument(
        '--vad-model',
        type=str,
        default='/home/jbj/openai/modle/funasr/fsmn-vad',
        help='VAD模型路径 (默认: /home/jbj/openai/modle/funasr/fsmn-vad)'
    )

    parser.add_argument(
        '--punc-model',
        type=str,
        default='/home/jbj/openai/modle/funasr/ct-punc',
        help='标点预测模型路径 (默认: /home/jbj/openai/modle/funasr/ct-punc)'
    )

    parser.add_argument(
        '--speaker-model',
        type=str,
        default='/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common',
        help='说话人识别模型路径 (默认: /home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common)'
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
        default='172.25.2.118',
        help='WebSocket服务器主机 (默认: localhost)'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=8765,
        help='WebSocket服务器端口 (默认: 8765)'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='计算设备 (默认: cpu)'
    )

    parser.add_argument(
        '--test-log',
        action='store_true',
        help='测试日志功能并退出'
    )

    args = parser.parse_args()

    # 创建增强的WebSocket ASR服务器
    server = EnhancedWebSocketASRServer(
        asr_model_path=args.asr_model,
        vad_model_path=args.vad_model,
        punc_model_path=args.punc_model,
        speaker_model_path=args.speaker_model,
        output_dir=args.output,
        host=args.host,
        port=args.port,
        device=args.device
    )

    # 如果是测试日志模式
    if args.test_log:
        print("🧪 测试日志功能模式")
        server.test_logging()

        # 检查日志文件
        log_file = server.output_dir / "websocket_server.log"
        error_log_file = server.output_dir / "websocket_server_error.log"

        print(f"\n📁 日志文件检查:")
        print(f"   主日志文件: {log_file}")
        print(f"   存在: {'✅' if log_file.exists() else '❌'}")
        if log_file.exists():
            print(f"   大小: {log_file.stat().st_size} 字节")

        print(f"   错误日志文件: {error_log_file}")
        print(f"   存在: {'✅' if error_log_file.exists() else '❌'}")
        if error_log_file.exists():
            print(f"   大小: {error_log_file.stat().st_size} 字节")

        print("\n📋 日志文件内容预览:")
        if log_file.exists():
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for i, line in enumerate(lines[-10:], 1):  # 显示最后10行
                        print(f"   {i:2d}: {line.strip()}")
            except Exception as e:
                print(f"   读取日志文件失败: {e}")

        return 0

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
