#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试增强说话人识别模块
"""

import sys
import numpy as np
import wave
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append('.')

try:
    from enhanced_speaker_recognition import EnhancedSpeakerRecognition
    print("✅ 增强说话人识别模块导入成功")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

def create_test_audio(duration=2.0, frequency=440, sample_rate=16000):
    """
    创建测试音频数据
    
    Args:
        duration: 音频时长(秒)
        frequency: 频率(Hz)
        sample_rate: 采样率
        
    Returns:
        音频数据(numpy数组)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # 生成正弦波
    audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)
    # 添加一些噪声使其更真实
    noise = np.random.normal(0, 0.1, audio.shape).astype(np.float32)
    return audio + noise

def test_enhanced_speaker_recognition():
    """测试增强说话人识别功能"""
    print("🚀 开始测试增强说话人识别模块")
    print("=" * 60)
    
    try:
        # 初始化增强说话人识别器
        print("📥 初始化增强说话人识别器...")
        recognizer = EnhancedSpeakerRecognition(
            model_path="/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common",
            device="cpu",
            output_dir="./test_output",
            max_speakers=5,
            min_speakers=1
        )
        print("✅ 初始化成功")
        
        # 创建测试音频段
        print("\n🎵 创建测试音频段...")
        
        # 模拟不同说话人的音频（不同频率）
        audio1 = create_test_audio(duration=3.0, frequency=440)  # 说话人1
        audio2 = create_test_audio(duration=2.5, frequency=880)  # 说话人2  
        audio3 = create_test_audio(duration=2.0, frequency=440)  # 说话人1 (相同频率)
        audio4 = create_test_audio(duration=3.5, frequency=660)  # 说话人3
        
        print(f"   音频段1: {len(audio1)/16000:.2f}秒 (440Hz)")
        print(f"   音频段2: {len(audio2)/16000:.2f}秒 (880Hz)")
        print(f"   音频段3: {len(audio3)/16000:.2f}秒 (440Hz)")
        print(f"   音频段4: {len(audio4)/16000:.2f}秒 (660Hz)")
        
        # 添加音频段并进行说话人识别
        print("\n🎯 进行说话人识别...")
        
        results = []
        
        # 测试音频段1
        speaker_id1 = recognizer.add_audio_segment(
            audio_data=audio1,
            timestamp="10:00:01",
            segment_info="测试音频段1 (440Hz)"
        )
        results.append(("音频段1", speaker_id1))
        print(f"   音频段1 -> 说话人{speaker_id1}")
        
        # 测试音频段2
        speaker_id2 = recognizer.add_audio_segment(
            audio_data=audio2,
            timestamp="10:00:05",
            segment_info="测试音频段2 (880Hz)"
        )
        results.append(("音频段2", speaker_id2))
        print(f"   音频段2 -> 说话人{speaker_id2}")
        
        # 测试音频段3 (应该和音频段1是同一个说话人)
        speaker_id3 = recognizer.add_audio_segment(
            audio_data=audio3,
            timestamp="10:00:08",
            segment_info="测试音频段3 (440Hz)"
        )
        results.append(("音频段3", speaker_id3))
        print(f"   音频段3 -> 说话人{speaker_id3}")
        
        # 测试音频段4
        speaker_id4 = recognizer.add_audio_segment(
            audio_data=audio4,
            timestamp="10:00:12",
            segment_info="测试音频段4 (660Hz)"
        )
        results.append(("音频段4", speaker_id4))
        print(f"   音频段4 -> 说话人{speaker_id4}")
        
        # 获取统计信息
        print("\n📊 获取统计信息...")
        stats = recognizer.get_speaker_statistics()
        print(f"   总音频段数: {stats['total_segments']}")
        print(f"   识别的说话人数: {stats['total_speakers']}")
        print(f"   Embedding数量: {stats['embeddings_count']}")
        print(f"   日志文件: {stats['log_file']}")
        
        # 保存embedding数据
        print("\n💾 保存embedding数据...")
        saved_file = recognizer.save_embeddings("test_embeddings.npz")
        if saved_file:
            print(f"   已保存到: {saved_file}")
        
        # 分析结果
        print("\n🔍 结果分析:")
        print("   预期: 音频段1和3应该是同一个说话人(相同频率)")
        print("   预期: 音频段2和4应该是不同的说话人")
        
        if speaker_id1 == speaker_id3:
            print("   ✅ 音频段1和3被正确识别为同一说话人")
        else:
            print("   ⚠️ 音频段1和3被识别为不同说话人")
        
        unique_speakers = set([speaker_id1, speaker_id2, speaker_id3, speaker_id4])
        print(f"   识别出的唯一说话人数: {len(unique_speakers)}")
        print(f"   说话人ID列表: {sorted(unique_speakers)}")
        
        # 检查日志文件
        log_file = Path(stats['log_file'])
        if log_file.exists():
            print(f"\n📋 日志文件内容预览:")
            with open(log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for line in lines[-10:]:  # 显示最后10行
                    print(f"   {line.strip()}")
        
        print("\n🎉 测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_real_audio():
    """使用真实音频文件测试"""
    print("\n🎵 测试真实音频文件...")
    
    # 测试音频文件路径
    test_audio_path = "/home/jbj/openai/whisper/test/out6.wav"
    
    if not Path(test_audio_path).exists():
        print(f"⚠️ 测试音频文件不存在: {test_audio_path}")
        return False
    
    try:
        # 读取音频文件
        with wave.open(test_audio_path, 'rb') as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            frames = wav_file.readframes(wav_file.getnframes())
        
        # 转换为numpy数组
        audio_data = np.frombuffer(frames, dtype=np.int16)
        if channels == 2:
            audio_data = audio_data[::2]  # 取单声道
        audio_data = audio_data.astype(np.float32) / 32768.0
        
        duration = len(audio_data) / sample_rate
        print(f"   音频文件: {test_audio_path}")
        print(f"   时长: {duration:.2f}秒, 采样率: {sample_rate}Hz")
        
        # 初始化识别器
        recognizer = EnhancedSpeakerRecognition(
            model_path="/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common",
            device="cpu",
            output_dir="./test_output"
        )
        
        # 分段处理音频
        segment_duration = 3.0  # 每段3秒
        segment_samples = int(segment_duration * sample_rate)
        
        for i in range(0, len(audio_data), segment_samples):
            segment = audio_data[i:i+segment_samples]
            if len(segment) < sample_rate:  # 跳过太短的段落
                continue
                
            timestamp = f"10:00:{i//sample_rate:02d}"
            segment_info = f"真实音频段{i//segment_samples + 1}"
            
            speaker_id = recognizer.add_audio_segment(
                audio_data=segment,
                timestamp=timestamp,
                segment_info=segment_info
            )
            
            print(f"   {segment_info} -> 说话人{speaker_id}")
        
        # 获取最终统计
        stats = recognizer.get_speaker_statistics()
        print(f"\n📊 真实音频测试结果:")
        print(f"   总段数: {stats['total_segments']}")
        print(f"   识别的说话人数: {stats['total_speakers']}")
        
        return True
        
    except Exception as e:
        print(f"❌ 真实音频测试失败: {e}")
        return False

if __name__ == "__main__":
    print("🧪 增强说话人识别模块测试")
    print("=" * 60)
    
    # 测试1: 合成音频测试
    success1 = test_enhanced_speaker_recognition()
    
    # 测试2: 真实音频测试
    success2 = test_with_real_audio()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("🎉 所有测试通过")
    else:
        print("⚠️ 部分测试失败")
        if not success1:
            print("   - 合成音频测试失败")
        if not success2:
            print("   - 真实音频测试失败")
