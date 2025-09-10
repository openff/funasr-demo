#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CAM++ 说话人分离系统
==================

基于FunASR的CAM++模型实现音频说话人识别和分离功能。
该程序能够：
1. 加载并处理音频文件
2. 使用CAM++模型提取说话人特征
3. 通过聚类算法分离不同说话人
4. 输出分离后的音频片段

作者: AI Assistant
日期: 2025-09-09
"""

import os
import sys
import numpy as np
import soundfile as sf
from typing import List, Dict, Tuple, Optional
import time
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

try:
    from funasr import AutoModel
    print("✅ FunASR 导入成功")
except ImportError as e:
    print(f"❌ FunASR 导入失败: {e}")
    print("请确保已安装 FunASR: pip install funasr")
    sys.exit(1)


class SpeakerSeparator:
    """说话人分离器类"""

    def __init__(self, model_path: str, device: str = "cpu", sample_rate: int = 16000):
        """
        初始化说话人分离器

        Args:
            model_path: CAM++模型路径
            device: 设备类型 ("cpu" 或 "cuda")
            sample_rate: 音频采样率
        """
        self.model_path = model_path
        self.device = device
        self.sample_rate = sample_rate
        self.model = None

        # 分离参数
        self.window_size = 3.0  # 窗口大小（秒）
        self.hop_size = 1.5     # 跳跃大小（秒）
        self.min_segment_length = 1.0  # 最小段长度（秒）

        # 聚类参数
        self.clustering_method = "kmeans"  # "kmeans" 或 "dbscan"
        self.similarity_threshold = 0.7
        self.max_speakers = 10

        print(f"🎯 初始化说话人分离器")
        print(f"   模型路径: {model_path}")
        print(f"   设备: {device}")
        print(f"   采样率: {sample_rate}Hz")

    def load_model(self) -> bool:
        """加载CAM++模型"""
        try:
            print("📥 正在加载CAM++模型...")
            self.model = AutoModel(
                model=self.model_path,
                device=self.device
            )
            print("✅ CAM++模型加载成功")
            return True
        except Exception as e:
            print(f"❌ CAM++模型加载失败: {e}")
            return False

    def load_audio(self, audio_path: str) -> Tuple[Optional[np.ndarray], bool]:
        """
        加载音频文件

        Args:
            audio_path: 音频文件路径

        Returns:
            (audio_data, success): 音频数据和成功标志
        """
        try:
            print(f"📁 正在加载音频文件: {audio_path}")

            # 检查文件是否存在
            if not os.path.exists(audio_path):
                print(f"❌ 音频文件不存在: {audio_path}")
                return None, False

            # 读取音频文件
            audio_data, sr = sf.read(audio_path)

            # 转换为单声道
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)

            # 重采样到目标采样率
            if sr != self.sample_rate:
                print(f"🔄 重采样: {sr}Hz -> {self.sample_rate}Hz")
                # 简单的重采样（实际应用中建议使用librosa.resample）
                ratio = self.sample_rate / sr
                new_length = int(len(audio_data) * ratio)
                audio_data = np.interp(
                    np.linspace(0, len(audio_data), new_length),
                    np.arange(len(audio_data)),
                    audio_data
                )

            duration = len(audio_data) / self.sample_rate
            print(f"✅ 音频加载成功")
            print(f"   时长: {duration:.2f}秒")
            print(f"   采样点数: {len(audio_data)}")
            print(f"   采样率: {self.sample_rate}Hz")

            return audio_data, True

        except Exception as e:
            print(f"❌ 音频文件读取失败: {e}")
            return None, False

    def segment_audio(self, audio: np.ndarray) -> List[Dict]:
        """
        将音频分割为重叠的窗口

        Args:
            audio: 音频数据

        Returns:
            音频段列表，每个段包含 {'audio': data, 'start_time': float, 'end_time': float}
        """
        print("✂️ 正在分割音频...")

        window_samples = int(self.window_size * self.sample_rate)
        hop_samples = int(self.hop_size * self.sample_rate)

        segments = []
        start_sample = 0

        while start_sample < len(audio):
            end_sample = min(start_sample + window_samples, len(audio))

            # 提取音频段
            segment_audio = audio[start_sample:end_sample]

            # 如果段太短，跳过
            if len(segment_audio) < int(self.min_segment_length * self.sample_rate):
                break

            # 填充到标准长度（如果需要）
            if len(segment_audio) < window_samples:
                padded_audio = np.zeros(window_samples)
                padded_audio[:len(segment_audio)] = segment_audio
                segment_audio = padded_audio

            start_time = start_sample / self.sample_rate
            end_time = end_sample / self.sample_rate

            segments.append({
                'audio': segment_audio,
                'start_time': start_time,
                'end_time': end_time,
                'start_sample': start_sample,
                'end_sample': end_sample
            })

            start_sample += hop_samples

        print(f"✅ 音频分割完成，共 {len(segments)} 个片段")
        return segments

    def extract_speaker_embeddings(self, segments: List[Dict]) -> List[np.ndarray]:
        """
        提取说话人特征向量

        Args:
            segments: 音频段列表

        Returns:
            特征向量列表
        """
        print("🧠 正在提取说话人特征...")

        embeddings = []

        for i, segment in enumerate(segments):
            try:
                print(f"   处理片段 {i+1}/{len(segments)} ({segment['start_time']:.1f}s-{segment['end_time']:.1f}s)")

                # 保存临时音频文件
                temp_audio_path = f"/tmp/temp_segment_{i}.wav"
                sf.write(temp_audio_path, segment['audio'], self.sample_rate)

                # 使用CAM++模型提取特征
                result = self.model.generate(
                    input=temp_audio_path,
                    #output_emb=True  # 输出embedding
                )
                print(result.keys())  
                # feats = result.get("hidden_states") or result.get("feats") or result.get("embs")
                # print(feats)
                # 清理临时文件
                if os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)

                if result and isinstance(result, list) and len(result) > 0:
                    # 获取第一个结果
                    first_result = result[0]

                    if 'embs' in first_result and first_result['embs'] is not None:
                        # 获取embedding
                        emb = first_result['embs']

                        # 确保是numpy数组
                        if not isinstance(emb, np.ndarray):
                            emb = np.array(emb)

                        # 归一化
                        if np.linalg.norm(emb) > 0:
                            emb = emb / np.linalg.norm(emb)

                        embeddings.append(emb)
                        print(f"   ✅ 片段 {i+1} 特征提取成功，维度: {emb.shape}")
                    else:
                        print(f"   ⚠️ 片段 {i+1} 无embedding信息，使用音频特征")
                        # 使用简单的音频特征作为备用
                        audio_features = self._extract_audio_features(segment['audio'])
                        embeddings.append(audio_features)
                else:
                    print(f"   ⚠️ 片段 {i+1} 特征提取失败，使用音频特征")
                    # 使用简单的音频特征作为备用
                    audio_features = self._extract_audio_features(segment['audio'])
                    embeddings.append(audio_features)

            except Exception as e:
                print(f"   ❌ 片段 {i+1} 处理失败: {e}")
                # 使用简单的音频特征作为备用
                audio_features = self._extract_audio_features(segment['audio'])
                embeddings.append(audio_features)

        print(f"✅ 特征提取完成，共 {len(embeddings)} 个特征向量")
        return embeddings

    def _extract_audio_features(self, audio: np.ndarray) -> np.ndarray:
        """
        提取简单的音频特征作为备用

        Args:
            audio: 音频数据

        Returns:
            特征向量
        """
        try:
            # 计算基本的音频特征
            features = []

            # 1. 能量特征
            energy = np.mean(audio ** 2)
            features.append(energy)

            # 2. 过零率
            zero_crossings = np.sum(np.diff(np.sign(audio)) != 0) / len(audio)
            features.append(zero_crossings)

            # 3. 频谱质心
            fft = np.fft.fft(audio)
            magnitude = np.abs(fft[:len(fft)//2])
            freqs = np.fft.fftfreq(len(audio), 1/self.sample_rate)[:len(fft)//2]
            spectral_centroid = np.sum(freqs * magnitude) / np.sum(magnitude) if np.sum(magnitude) > 0 else 0
            features.append(spectral_centroid)

            # 4. 频谱带宽
            spectral_bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * magnitude) / np.sum(magnitude)) if np.sum(magnitude) > 0 else 0
            features.append(spectral_bandwidth)

            # 5. MFCC系数 (简化版)
            # 将频谱分成若干个频带
            n_bands = 12
            band_size = len(magnitude) // n_bands
            for i in range(n_bands):
                start_idx = i * band_size
                end_idx = min((i + 1) * band_size, len(magnitude))
                band_energy = np.mean(magnitude[start_idx:end_idx])
                features.append(band_energy)

            # 转换为numpy数组并归一化
            features = np.array(features)
            if np.linalg.norm(features) > 0:
                features = features / np.linalg.norm(features)

            return features

        except Exception as e:
            print(f"   ⚠️ 音频特征提取失败: {e}")
            # 返回随机特征向量
            return np.random.randn(16) * 0.1

    def cluster_speakers(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """
        对说话人特征进行聚类

        Args:
            embeddings: 特征向量列表

        Returns:
            聚类标签数组
        """
        print("🎯 正在进行说话人聚类...")

        if len(embeddings) == 0:
            return np.array([])

        # 转换为numpy数组
        X = np.array(embeddings)

        if self.clustering_method == "kmeans":
            return self._kmeans_clustering(X)
        elif self.clustering_method == "dbscan":
            return self._dbscan_clustering(X)
        else:
            print(f"❌ 不支持的聚类方法: {self.clustering_method}")
            return np.zeros(len(embeddings))

    def _kmeans_clustering(self, X: np.ndarray) -> np.ndarray:
        """K-means聚类"""
        # 自动估计说话人数量
        n_speakers = self._estimate_num_speakers(X)

        print(f"   使用K-means聚类，估计说话人数: {n_speakers}")

        if n_speakers <= 1:
            return np.zeros(len(X))

        try:
            kmeans = KMeans(
                n_clusters=n_speakers,
                random_state=42,
                n_init=10,
                max_iter=300
            )
            labels = kmeans.fit_predict(X)

            print(f"   聚类完成，发现 {len(np.unique(labels))} 个说话人")
            return labels

        except Exception as e:
            print(f"   ❌ K-means聚类失败: {e}")
            return np.zeros(len(X))

    def _dbscan_clustering(self, X: np.ndarray) -> np.ndarray:
        """DBSCAN聚类"""
        print(f"   使用DBSCAN聚类，相似度阈值: {self.similarity_threshold}")

        try:
            # 计算eps参数（基于相似度阈值）
            eps = 1.0 - self.similarity_threshold

            dbscan = DBSCAN(
                eps=eps,
                min_samples=2,
                metric='cosine'
            )
            labels = dbscan.fit_predict(X)

            # 处理噪声点（标签为-1）
            unique_labels = np.unique(labels)
            n_speakers = len(unique_labels) - (1 if -1 in unique_labels else 0)

            print(f"   聚类完成，发现 {n_speakers} 个说话人")
            if -1 in unique_labels:
                print(f"   噪声点数量: {np.sum(labels == -1)}")

            return labels

        except Exception as e:
            print(f"   ❌ DBSCAN聚类失败: {e}")
            return np.zeros(len(X))

    def _estimate_num_speakers(self, X: np.ndarray) -> int:
        """估计说话人数量"""
        if len(X) <= 1:
            return 1

        # 计算相似度矩阵
        similarity_matrix = cosine_similarity(X)

        # 使用肘部法则估计聚类数
        max_k = min(self.max_speakers, len(X))
        inertias = []

        for k in range(1, max_k + 1):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
                kmeans.fit(X)
                inertias.append(kmeans.inertia_)
            except:
                break

        if len(inertias) <= 1:
            return 1

        # 寻找肘部点
        optimal_k = 1
        max_diff = 0

        for i in range(1, len(inertias) - 1):
            diff = inertias[i-1] - 2*inertias[i] + inertias[i+1]
            if diff > max_diff:
                max_diff = diff
                optimal_k = i + 1

        # 限制在合理范围内
        optimal_k = max(1, min(optimal_k, max_k))

        print(f"   估计说话人数量: {optimal_k}")
        return optimal_k

    def separate_speakers(self, audio: np.ndarray, segments: List[Dict], labels: np.ndarray) -> Dict[int, np.ndarray]:
        """
        根据聚类结果分离说话人音频

        Args:
            audio: 原始音频数据
            segments: 音频段列表
            labels: 聚类标签

        Returns:
            说话人音频字典 {speaker_id: audio_data}
        """
        print("🎵 正在分离说话人音频...")

        # 获取唯一的说话人标签
        unique_labels = np.unique(labels)
        if -1 in unique_labels:
            unique_labels = unique_labels[unique_labels != -1]  # 移除噪声标签

        speaker_audios = {}

        for speaker_id in unique_labels:
            print(f"   处理说话人 {speaker_id}...")

            # 找到属于该说话人的所有片段
            speaker_segments = [segments[i] for i in range(len(segments)) if labels[i] == speaker_id]

            if not speaker_segments:
                continue

            # 合并音频片段
            speaker_audio = self._merge_segments(audio, speaker_segments)
            speaker_audios[int(speaker_id)] = speaker_audio

            duration = len(speaker_audio) / self.sample_rate
            print(f"     说话人 {speaker_id}: {len(speaker_segments)} 个片段, 总时长 {duration:.2f}秒")

        print(f"✅ 说话人分离完成，共分离出 {len(speaker_audios)} 个说话人")
        return speaker_audios

    def _merge_segments(self, original_audio: np.ndarray, segments: List[Dict]) -> np.ndarray:
        """
        合并音频片段，处理重叠部分

        Args:
            original_audio: 原始音频
            segments: 要合并的片段列表

        Returns:
            合并后的音频
        """
        if not segments:
            return np.array([])

        # 按时间排序
        segments = sorted(segments, key=lambda x: x['start_time'])

        # 创建音频掩码
        audio_mask = np.zeros(len(original_audio), dtype=bool)

        for segment in segments:
            start_sample = segment['start_sample']
            end_sample = segment['end_sample']
            audio_mask[start_sample:end_sample] = True

        # 提取被标记的音频
        speaker_audio = original_audio[audio_mask]

        return speaker_audio

    def save_separated_audio(self, speaker_audios: Dict[int, np.ndarray], output_dir: str = "separated_speakers"):
        """
        保存分离后的音频文件

        Args:
            speaker_audios: 说话人音频字典
            output_dir: 输出目录
        """
        print(f"💾 正在保存分离后的音频到: {output_dir}")

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        for speaker_id, audio_data in speaker_audios.items():
            if len(audio_data) == 0:
                continue

            output_path = os.path.join(output_dir, f"speaker_{speaker_id}.wav")

            try:
                sf.write(output_path, audio_data, self.sample_rate)
                duration = len(audio_data) / self.sample_rate
                print(f"   ✅ 说话人 {speaker_id}: {output_path} ({duration:.2f}秒)")
            except Exception as e:
                print(f"   ❌ 保存说话人 {speaker_id} 失败: {e}")

        print("✅ 音频保存完成")

    def analyze_separation_quality(self, segments: List[Dict], labels: np.ndarray, speaker_audios: Dict[int, np.ndarray]):
        """
        分析分离质量

        Args:
            segments: 音频段列表
            labels: 聚类标签
            speaker_audios: 说话人音频字典
        """
        print("\n📊 分离质量分析")
        print("=" * 50)

        # 统计说话人信息
        unique_labels = np.unique(labels)
        if -1 in unique_labels:
            unique_labels = unique_labels[unique_labels != -1]

        total_duration = sum(len(audio) for audio in speaker_audios.values()) / self.sample_rate

        print(f"检测到的说话人数量: {len(unique_labels)}")
        print(f"总音频时长: {total_duration:.2f}秒")
        print(f"处理的音频片段数: {len(segments)}")

        # 各说话人统计
        for speaker_id in sorted(unique_labels):
            speaker_segments = np.sum(labels == speaker_id)
            if speaker_id in speaker_audios:
                speaker_duration = len(speaker_audios[speaker_id]) / self.sample_rate
                percentage = (speaker_duration / total_duration) * 100 if total_duration > 0 else 0
                print(f"说话人 {speaker_id}: {speaker_segments} 片段, {speaker_duration:.2f}秒 ({percentage:.1f}%)")

        # 噪声片段统计
        noise_segments = np.sum(labels == -1)
        if noise_segments > 0:
            print(f"噪声片段: {noise_segments} 个")

        print("=" * 50)

    def process_audio_file(self, audio_path: str, output_dir: str = "separated_speakers") -> bool:
        """
        处理音频文件的完整流程

        Args:
            audio_path: 输入音频文件路径
            output_dir: 输出目录

        Returns:
            处理是否成功
        """
        print(f"\n🎬 开始处理音频文件: {audio_path}")
        print("=" * 60)

        start_time = time.time()

        # 1. 加载模型
        if not self.load_model():
            return False

        # 2. 加载音频
        audio, success = self.load_audio(audio_path)
        if not success:
            return False

        # 3. 分割音频
        segments = self.segment_audio(audio)
        if not segments:
            print("❌ 音频分割失败")
            return False

        # 4. 提取特征
        embeddings = self.extract_speaker_embeddings(segments)
        if not embeddings:
            print("❌ 特征提取失败")
            return False

        # 5. 聚类分析
        labels = self.cluster_speakers(embeddings)
        if len(labels) == 0:
            print("❌ 聚类分析失败")
            return False

        # 6. 分离音频
        speaker_audios = self.separate_speakers(audio, segments, labels)
        if not speaker_audios:
            print("❌ 音频分离失败")
            return False

        # 7. 保存结果
        self.save_separated_audio(speaker_audios, output_dir)

        # 8. 分析质量
        self.analyze_separation_quality(segments, labels, speaker_audios)

        # 处理时间统计
        end_time = time.time()
        processing_time = end_time - start_time
        audio_duration = len(audio) / self.sample_rate
        real_time_factor = audio_duration / processing_time if processing_time > 0 else 0

        print(f"\n⏱️ 处理完成")
        print(f"   音频时长: {audio_duration:.2f}秒")
        print(f"   处理时间: {processing_time:.2f}秒")
        print(f"   实时倍数: {real_time_factor:.2f}x")

        return True


def main():
    """主函数"""
    print("🎙️ CAM++ 说话人分离系统")
    print("=" * 60)

    # 配置参数
    model_path = "/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common"
    audio_file = "/home/jbj/openai/whisper/test/out7hcf.wav"
    output_dir = "/home/jbj/openai/python/FunASR/separated_speakers"

    print(f"📋 配置信息:")
    print(f"   模型路径: {model_path}")
    print(f"   音频文件: {audio_file}")
    print(f"   输出目录: {output_dir}")

    # 检查文件和路径
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return

    if not os.path.exists(audio_file):
        print(f"❌ 音频文件不存在: {audio_file}")
        return

    # 创建分离器
    separator = SpeakerSeparator(
        model_path=model_path,
        device="cpu",  # 使用CPU，如果有GPU可以改为"cuda"
        sample_rate=16000
    )

    # 可选：调整分离参数
    separator.window_size = 3.0  # 窗口大小（秒）
    separator.hop_size = 3.0     # 跳跃大小（秒）
    separator.min_segment_length = 1.0  # 最小段长度（秒）
    separator.clustering_method = "kmeans"  # 聚类方法
    separator.similarity_threshold = 0.9    # 相似度阈值

    print(f"\n⚙️ 分离参数:")
    print(f"   窗口大小: {separator.window_size}秒")
    print(f"   跳跃大小: {separator.hop_size}秒")
    print(f"   最小段长度: {separator.min_segment_length}秒")
    print(f"   聚类方法: {separator.clustering_method}")
    print(f"   相似度阈值: {separator.similarity_threshold}")

    # 处理音频文件
    success = separator.process_audio_file(audio_file, output_dir)

    if success:
        print(f"\n🎉 说话人分离完成！")
        print(f"   分离后的音频文件保存在: {output_dir}")
        print(f"   您可以播放这些文件来验证分离效果")
    else:
        print(f"\n❌ 说话人分离失败")
        print(f"   请检查模型路径、音频文件和依赖项")


def test_model_loading():
    """测试模型加载功能"""
    print("🧪 测试模型加载...")

    model_path = "/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common"

    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return False

    try:
        separator = SpeakerSeparator(model_path, device="cpu")
        success = separator.load_model()

        if success:
            print("✅ 模型加载测试成功")
            return True
        else:
            print("❌ 模型加载测试失败")
            return False

    except Exception as e:
        print(f"❌ 模型加载测试异常: {e}")
        return False


def test_audio_loading():
    """测试音频加载功能"""
    print("🧪 测试音频加载...")

    audio_file = "/home/jbj/openai/whisper/test/out8.wav"

    if not os.path.exists(audio_file):
        print(f"❌ 音频文件不存在: {audio_file}")
        return False

    try:
        separator = SpeakerSeparator("dummy_path", device="cpu")
        audio, success = separator.load_audio(audio_file)

        if success and audio is not None:
            print("✅ 音频加载测试成功")
            print(f"   音频长度: {len(audio)} 采样点")
            print(f"   音频时长: {len(audio)/16000:.2f} 秒")
            return True
        else:
            print("❌ 音频加载测试失败")
            return False

    except Exception as e:
        print(f"❌ 音频加载测试异常: {e}")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CAM++ 说话人分离系统")
    parser.add_argument("--test", action="store_true", help="运行测试模式")
    parser.add_argument("--test-model", action="store_true", help="测试模型加载")
    parser.add_argument("--test-audio", action="store_true", help="测试音频加载")

    args = parser.parse_args()

    if args.test_model:
        test_model_loading()
    elif args.test_audio:
        test_audio_loading()
    elif args.test:
        print("🧪 运行所有测试...")
        model_ok = test_model_loading()
        audio_ok = test_audio_loading()

        if model_ok and audio_ok:
            print("✅ 所有测试通过，可以运行完整程序")
        else:
            print("❌ 测试失败，请检查配置")
    else:
        # 运行主程序
        main()