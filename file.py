#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR 增强语音识别系统
======================

集成了以下功能：
- 语音活动检测 (VAD) - FSMN-VAD 模型
- 自动语音识别 (ASR) - Paraformer-zh 模型
- 连接型时间分类标点预测 (CT) - CT-PUNC 模型

作者: AI Assistant
日期: 2025-09-08
"""

from funasr import AutoModel
import soundfile
import os
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import time

class EnhancedFunASR:
    """增强的 FunASR 语音识别系统，集成 VAD 和 CT 功能"""

    def __init__(self,
                 asr_model_path: str = "/home/jbj/openai/modle/funasr/paraformer-zh-streaming",
                 vad_model_path: str = "/home/jbj/openai/modle/funasr/fsmn-vad",
                 punc_model_path: str = "/home/jbj/openai/modle/funasr/ct-punc",
                 device: str = "cpu"):
        """
        初始化增强的 FunASR 系统

        Args:
            asr_model_path: ASR 模型路径
            vad_model_path: VAD 模型路径
            punc_model_path: 标点预测模型路径
            device: 设备类型 ("cpu" 或 "cuda")
        """
        self.asr_model_path = asr_model_path
        self.vad_model_path = vad_model_path
        self.punc_model_path = punc_model_path
        self.device = device

        # 模型实例
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None

        # 流式配置参数
        self.chunk_size = [0, 100, 50]  # [0, 10, 5] 600ms, [0, 8, 4] 480ms
        self.encoder_chunk_look_back = 40  # encoder自注意力回望的chunk数量
        self.decoder_chunk_look_back = 10  # decoder交叉注意力回望的encoder chunk数量

        # VAD 配置参数
        self.vad_chunk_size = [0, 10, 5]  # VAD chunk 配置

        # 初始化模型
        self._load_models()

    def _load_models(self):
        """加载所有模型"""
        print("🔄 正在加载模型...")

        # 加载 ASR 模型
        print(f"📥 加载 ASR 模型: {self.asr_model_path}")
        try:
            self.asr_model = AutoModel(
                model=self.asr_model_path,
                device=self.device,
                disable_update=True, model_revision="v2.0.4"
            )
            print("✅ ASR 模型加载成功")
        except Exception as e:
            print(f"❌ ASR 模型加载失败: {e}")
            raise

        # 加载 VAD 模型
        print(f"📥 加载 VAD 模型: {self.vad_model_path}")
        try:
            self.vad_model = AutoModel(
                model=self.vad_model_path,
                device=self.device,
                disable_update=True, model_revision="v2.0.4"
            )
            print("✅ VAD 模型加载成功")
        except Exception as e:
            print(f"❌ VAD 模型加载失败: {e}")
            raise

        # 加载标点预测模型
        print(f"📥 加载标点预测模型: {self.punc_model_path}")
        try:
            self.punc_model = AutoModel(
                model=self.punc_model_path,
                device=self.device,
                disable_update=True, model_revision="v2.0.4"
            )
            print("✅ 标点预测模型加载成功")
        except Exception as e:
            print(f"❌ 标点预测模型加载失败: {e}")
            raise

        print("🎉 所有模型加载完成！")


    def detect_voice_activity(self, audio: np.ndarray) -> bool:
        """
        使用 VAD 模型检测语音活动

        Args:
            audio: 音频数据

        Returns:
            是否检测到语音活动
        """
        try:
            # VAD 模型处理整个音频段
            vad_result = self.vad_model.generate(input=audio)
            print(f"VAD 结果: {vad_result}")
            # [{'key': 'rand_key_S71IRz1THrHZp', 'value': [[400, 960], [1240, 2510], [2910, 5980]]}]
            # 解析 VAD 结果
            if vad_result and len(vad_result) > 0:
                # VAD 结果通常包含时间段信息
                # 检查是否有语音段
                for segment in vad_result:
                    if isinstance(segment, dict):
                        # 检查是否有语音标记
                        if 'text' in segment and segment['text']:
                            return True
                        # 或者检查时间段信息
                        if 'start' in segment and 'end' in segment:
                            # 如果有有效的时间段，认为有语音
                            if segment['end'] > segment['start']:
                                return True
                    elif isinstance(segment, list) and len(segment) > 0:
                        # 如果是时间段列表
                        return True

                # 如果有任何结果，可能表示有语音
                return len(vad_result) > 0

            return False

        except Exception as e:
            print(f"❌ VAD 检测失败: {e}")
            # 如果 VAD 失败，默认认为有语音
            return True

    def recognize_speech(self, audio: np.ndarray, cache: Dict = None, is_final: bool = False) -> List[Dict]:
        """
        使用 ASR 模型进行语音识别

        Args:
            audio: 音频数据
            cache: ASR 缓存
            is_final: 是否为最终块

        Returns:
            ASR 识别结果
        """
        if cache is None:
            cache = {}

        try:
            asr_result = self.asr_model.generate(
                input=audio,
                cache=cache,
                is_final=is_final,
                chunk_size=self.chunk_size,
                encoder_chunk_look_back=self.encoder_chunk_look_back,
                decoder_chunk_look_back=self.decoder_chunk_look_back
            )
            return asr_result
        except Exception as e:
            print(f"❌ ASR 识别失败: {e}")
            return []

    def add_punctuation(self, text: str) -> str:
        """
        使用 CT 模型为文本添加标点

        Args:
            text: 原始文本

        Returns:
            添加标点后的文本
        """
        if not text or not text.strip():
            return text

        try:
            punc_result = self.punc_model.generate(input=text)
            print(f"标点预测结果: {punc_result}")
            #[{'key': 'rand_key_7zOfbr6CZYh3q', 
            # 'text': '少一点。但是大家只要去年做，在这儿的综合拿到的钱都会比去年多。但是我们。'
            # , 'punc_array': tensor([1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 2])}]
            if punc_result and len(punc_result) > 0:
                # 提取标点预测结果
                if isinstance(punc_result[0], dict) and 'text' in punc_result[0]:
                    return punc_result[0]['text']
                elif isinstance(punc_result[0], str):
                    return punc_result[0]
                else:
                    return str(punc_result[0])
            return text
        except Exception as e:
            print(f"❌ 标点预测失败: {e}")
            return text

    def process_audio_chunk(self, audio: np.ndarray,
                          asr_cache: Dict = None,
                          is_final: bool = False,
                          enable_vad: bool = True,
                          enable_punc: bool = True) -> Dict[str, Any]:
        """
        处理单个音频块，集成 VAD、ASR 和 CT 功能

        Args:
            audio: 音频数据
            asr_cache: ASR 缓存
            is_final: 是否为最终块
            enable_vad: 是否启用 VAD
            enable_punc: 是否启用标点预测

        Returns:
            处理结果字典
        """
        result = {
            'vad_result': None,
            'asr_result': None,
            'text': '',
            'text_with_punc': '',
            'has_speech': False,
            'processing_time': 0
        }

        start_time = time.time()

        # 1. VAD 检测（如果启用）
        if enable_vad:
            has_speech = self.detect_voice_activity(audio)
            result['has_speech'] = has_speech
            result['vad_result'] = has_speech  # 简化的 VAD 结果

            # 如果没有检测到语音，直接返回
            if not has_speech:
                result['processing_time'] = time.time() - start_time
                return result
        else:
            result['has_speech'] = True  # 如果不使用 VAD，假设都有语音

        # 2. ASR 识别（仅在检测到语音时进行）
        if result['has_speech']:
            asr_result = self.recognize_speech(audio, asr_cache, is_final)
            result['asr_result'] = asr_result
            print(f"ASR 结果: {asr_result}")
            #ASR 结果: [{'key': 'rand_key_1t9EwL56nGisi', 'text': '然后我再说一下我们这个议程哈就是我会呃说个几分钟就是我们这一年'}]
            # 提取文本
            if asr_result and len(asr_result) > 0:
                if isinstance(asr_result[0], dict) and 'text' in asr_result[0]:
                    text = asr_result[0]['text']
                elif isinstance(asr_result[0], str):
                    text = asr_result[0]
                else:
                    text = str(asr_result[0])

                result['text'] = text

                # 3. 标点预测（如果启用且有文本）
                if enable_punc and text.strip():
                    text_with_punc = self.add_punctuation(text)
                    result['text_with_punc'] = text_with_punc
                else:
                    result['text_with_punc'] = text

        result['processing_time'] = time.time() - start_time
        return result


def main():
    """主函数：演示增强的 FunASR 系统"""

    # 初始化增强的 FunASR 系统
    print("🚀 初始化增强的 FunASR 系统...")
    funasr = EnhancedFunASR()

    # 读取音频文件
    wav_file = "/home/jbj/openai/whisper/test/out6.wav"
    print(f"📁 读取音频文件: {wav_file}")

    try:
        speech, sample_rate = soundfile.read(wav_file)
        print(f"✅ 音频加载成功 - 采样率: {sample_rate}Hz, 长度: {len(speech)/sample_rate:.2f}秒")
    except Exception as e:
        print(f"❌ 音频文件读取失败: {e}")
        return

    # 确保音频是单声道且采样率为16kHz
    if len(speech.shape) > 1:
        speech = speech[:, 0]  # 取第一个声道 speech[i][0]
    if sample_rate != 16000:
        print(f"⚠️  音频采样率为 {sample_rate}Hz，建议使用 16kHz")

    # 计算chunk步长
    chunk_stride = funasr.chunk_size[1] * 960  # 600ms对应的采样点数
    total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)

    print(f"📊 音频总长度: {len(speech)/16000:.2f}秒")
    print(f"📊 分割为 {total_chunk_num} 个chunk进行处理")
    print(f"📊 每个chunk长度: {chunk_stride/16000:.2f}秒")

    # 初始化缓存
    asr_cache = {}

    # 存储所有结果
    all_results = []
    total_text = ""
    total_text_with_punc = ""

    print("\n🔄 开始逐chunk处理...")
    print("=" * 80)

    # 逐chunk处理
    for i in range(total_chunk_num):
        # 提取音频块
        start_idx = i * chunk_stride
        end_idx = min((i + 1) * chunk_stride, len(speech))
        speech_chunk = speech[start_idx:end_idx]

        # 确保音频块长度一致（填充零或截断）
        if len(speech_chunk) < chunk_stride:
            # 填充零到标准长度
            padded_chunk = np.zeros(chunk_stride, dtype=speech.dtype)
            padded_chunk[:len(speech_chunk)] = speech_chunk #将前 :len(speech_chunk) 个元素用原块数据覆盖。
            speech_chunk = padded_chunk

        is_final = i == total_chunk_num - 1

        print(f"\n📝 处理 Chunk {i+1}/{total_chunk_num} (长度: {len(speech_chunk)/16000:.2f}秒)")

        # 处理音频块 - 现在启用 VAD 功能
        result = funasr.process_audio_chunk(
            audio=speech_chunk,
            asr_cache=asr_cache,
            is_final=is_final,
            enable_vad=True,  # 启用 VAD
            enable_punc=True
        )

        all_results.append(result)

        # 显示结果
        print(f"⏱️  处理时间: {result['processing_time']:.3f}秒")
        print(f"🎤 检测到语音: {'是' if result['has_speech'] else '否'}")

        if result['text']:
            print(f"📄 原始文本: {result['text']}")
            total_text += result['text']

        if result['text_with_punc']:
            print(f"📝 标点文本: {result['text_with_punc']}")
            total_text_with_punc += result['text_with_punc']

        if not result['has_speech']:
            print("🔇 未检测到语音，跳过ASR处理")


    # 显示最终结果
    print("\n" + "=" * 80)
    print("🎉 处理完成！最终结果:")
    print("=" * 80)
    print(f"📄 完整原始文本:\n{total_text}")
    print(f"\n📝 完整标点文本:\n{total_text_with_punc}")

    # 统计信息
    speech_chunks = sum(1 for r in all_results if r['has_speech'])
    total_processing_time = sum(r['processing_time'] for r in all_results)

    print(f"\n📊 统计信息:")
    print(f"   总chunk数: {total_chunk_num}")
    print(f"   有语音chunk数: {speech_chunks}")
    print(f"   语音占比: {speech_chunks/total_chunk_num*100:.1f}%")
    print(f"   总处理时间: {total_processing_time:.3f}秒")
    print(f"   平均每chunk处理时间: {total_processing_time/total_chunk_num:.3f}秒")
    # 3. 标点预测（如果启用且有文本）
    if True and total_text.strip():
        total_text_punc = funasr.add_punctuation(total_text)
        print(f"\n📝 完整标点文本:\n{total_text_punc}")
       

if __name__ == "__main__":
    main()
