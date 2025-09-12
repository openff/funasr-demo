#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强说话人识别模块
基于cam.py的实现，使用embedding提取和K-means聚类进行说话人识别
"""

import os
import time
import wave
import logging
import numpy as np
from typing import List, Optional, Dict, Tuple
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from funasr import AutoModel

logger = logging.getLogger(__name__)

class EnhancedSpeakerRecognition:
    """
    增强说话人识别类
    使用embedding提取和K-means聚类进行说话人识别
    """
    
    def __init__(self, 
                 model_path: str = "/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common",
                 device: str = "cpu",
                 output_dir: str = "./output",
                 max_speakers: int = 10,
                 min_speakers: int = 1):
        """
        初始化增强说话人识别器
        
        Args:
            model_path: 说话人验证模型路径
            device: 计算设备
            output_dir: 输出目录
            max_speakers: 最大说话人数量
            min_speakers: 最小说话人数量
        """
        self.model_path = model_path
        self.device = device
        self.output_dir = Path(output_dir)
        self.max_speakers = max_speakers
        self.min_speakers = min_speakers
        
        # 确保输出目录存在
        self.output_dir.mkdir(exist_ok=True)
        
        # 模型和聚类相关
        self.speaker_model = None
        self.embeddings_cache = []  # 存储所有embedding
        self.audio_segments = []    # 存储对应的音频段信息
        self.kmeans_model = None
        self.speaker_labels = {}    # 映射聚类标签到说话人ID
        self.current_speaker_count = 0
        
        # 音频参数
        self.sample_rate = 16000
        self.channels = 1
        
        # 日志文件
        self.speaker_log_file = self.output_dir / "speaker_recognition.log"
        
        # 初始化模型
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化说话人验证模型"""
        try:
            logger.info(f"加载说话人验证模型: {self.model_path}")
            self.speaker_model = AutoModel(
                model=self.model_path,
                device=self.device
            )
            logger.info("说话人验证模型加载成功")
            
            # 初始化日志文件
            with open(self.speaker_log_file, 'w', encoding='utf-8') as f:
                f.write(f"# 说话人识别日志\n")
                f.write(f"# 启动时间: {datetime.now().isoformat()}\n")
                f.write(f"# 模型路径: {self.model_path}\n")
                f.write(f"# ==========================================\n\n")
                
        except Exception as e:
            logger.error(f"说话人验证模型加载失败: {e}")
            self.speaker_model = None
    
    def extract_speaker_embedding(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """
        提取说话人embedding向量
        
        Args:
            audio_data: 音频数据 (numpy数组)
            
        Returns:
            说话人embedding向量，如果提取失败返回None
        """
        if self.speaker_model is None:
            logger.warning("说话人验证模型未加载")
            return None
            
        try:
            # 保存临时音频文件
            temp_audio_path = self.output_dir / f"temp_embedding_{int(time.time())}.wav"
            
            try:
                # 写入临时音频文件
                with wave.open(str(temp_audio_path), 'wb') as wav_file:
                    wav_file.setnchannels(self.channels)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(self.sample_rate)
                    audio_int16 = (audio_data * 32767).astype(np.int16)
                    wav_file.writeframes(audio_int16.tobytes())
                
                # 提取embedding
                result = self.speaker_model.generate(str(temp_audio_path), output_emb=True)
                
                if result and len(result) > 0 and 'spk_embedding' in result[0]:
                    embedding = result[0]['spk_embedding']
                    
                    # 转换为numpy数组
                    if torch.is_tensor(embedding):
                        embedding = embedding.cpu().numpy()
                    
                    # 确保是2D数组
                    if embedding.ndim == 1:
                        embedding = embedding.reshape(1, -1)
                    elif embedding.ndim > 2:
                        embedding = embedding.reshape(embedding.shape[0], -1)
                    
                    logger.debug(f"成功提取embedding，形状: {embedding.shape}")
                    return embedding
                else:
                    logger.warning("embedding提取结果为空")
                    return None
                    
            finally:
                # 清理临时文件
                if temp_audio_path.exists():
                    temp_audio_path.unlink()
                    
        except Exception as e:
            logger.error(f"embedding提取失败: {e}")
            return None
    
    def add_audio_segment(self, audio_data: np.ndarray, timestamp: str, segment_info: str = "") -> Optional[int]:
        """
        添加音频段并进行说话人识别
        
        Args:
            audio_data: 音频数据
            timestamp: 时间戳
            segment_info: 音频段描述信息
            
        Returns:
            说话人ID，如果识别失败返回None
        """
        # 提取embedding
        embedding = self.extract_speaker_embedding(audio_data)
        if embedding is None:
            return None
        
        # 存储embedding和对应信息
        self.embeddings_cache.append(embedding.flatten())
        self.audio_segments.append({
            'timestamp': timestamp,
            'info': segment_info,
            'duration': len(audio_data) / self.sample_rate
        })
        
        # 进行聚类识别
        speaker_id = self._perform_clustering()
        
        # 记录日志
        self._log_speaker_recognition(timestamp, speaker_id, segment_info)
        
        return speaker_id
    
    def _perform_clustering(self) -> Optional[int]:
        """
        执行K-means聚类进行说话人识别
        
        Returns:
            当前音频段的说话人ID
        """
        if len(self.embeddings_cache) < 1:
            return None
        
        try:
            embeddings_array = np.array(self.embeddings_cache)
            
            # 如果只有一个embedding，直接返回说话人0
            if len(embeddings_array) == 1:
                self.current_speaker_count = 1
                return 0
            
            # 确定聚类数量
            optimal_k = self._determine_optimal_clusters(embeddings_array)
            
            # 执行K-means聚类
            kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings_array)
            
            # 更新模型和标签映射
            self.kmeans_model = kmeans
            self.current_speaker_count = optimal_k
            
            # 获取当前音频段的说话人ID
            current_label = cluster_labels[-1]  # 最后一个是当前音频段
            
            logger.debug(f"聚类完成，共{optimal_k}个说话人，当前段标签: {current_label}")
            
            return int(current_label)
            
        except Exception as e:
            logger.error(f"聚类识别失败: {e}")
            return None
    
    def _determine_optimal_clusters(self, embeddings: np.ndarray) -> int:
        """
        确定最优聚类数量
        
        Args:
            embeddings: embedding数组
            
        Returns:
            最优聚类数量
        """
        n_samples = len(embeddings)
        
        # 如果样本数量太少，直接返回样本数量
        if n_samples <= self.min_speakers:
            return max(1, n_samples)
        
        # 限制最大聚类数量
        max_k = min(self.max_speakers, n_samples)
        
        # 如果样本数量较少，使用简单策略
        if n_samples <= 5:
            return min(2, max_k)
        
        # 使用轮廓系数确定最优聚类数量
        best_k = self.min_speakers
        best_score = -1
        
        for k in range(self.min_speakers, max_k + 1):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                
                # 计算轮廓系数
                if len(set(labels)) > 1:  # 确保有多个聚类
                    score = silhouette_score(embeddings, labels)
                    if score > best_score:
                        best_score = score
                        best_k = k
                        
            except Exception as e:
                logger.debug(f"聚类数量{k}测试失败: {e}")
                continue
        
        logger.debug(f"最优聚类数量: {best_k}, 轮廓系数: {best_score:.4f}")
        return best_k
    
    def _log_speaker_recognition(self, timestamp: str, speaker_id: Optional[int], segment_info: str):
        """
        记录说话人识别日志
        
        Args:
            timestamp: 时间戳
            speaker_id: 说话人ID
            segment_info: 音频段信息
        """
        try:
            log_entry = f"[{timestamp}] 说话人{speaker_id if speaker_id is not None else '未知'}: {segment_info}\n"
            
            with open(self.speaker_log_file, 'a', encoding='utf-8') as f:
                f.write(log_entry)
                
            logger.info(f"说话人识别: {log_entry.strip()}")
            
        except Exception as e:
            logger.error(f"日志记录失败: {e}")
    
    def get_speaker_statistics(self) -> Dict:
        """
        获取说话人识别统计信息
        
        Returns:
            统计信息字典
        """
        return {
            'total_segments': len(self.audio_segments),
            'total_speakers': self.current_speaker_count,
            'embeddings_count': len(self.embeddings_cache),
            'log_file': str(self.speaker_log_file)
        }
    
    def save_embeddings(self, filename: str = None) -> str:
        """
        保存所有embedding到文件
        
        Args:
            filename: 文件名，如果为None则自动生成
            
        Returns:
            保存的文件路径
        """
        if filename is None:
            filename = f"speaker_embeddings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        
        filepath = self.output_dir / filename
        
        try:
            np.savez(
                filepath,
                embeddings=np.array(self.embeddings_cache),
                segments=self.audio_segments,
                speaker_count=self.current_speaker_count
            )
            logger.info(f"Embeddings已保存到: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"保存embeddings失败: {e}")
            return ""
    
    def load_embeddings(self, filepath: str) -> bool:
        """
        从文件加载embedding
        
        Args:
            filepath: 文件路径
            
        Returns:
            是否加载成功
        """
        try:
            data = np.load(filepath, allow_pickle=True)
            
            self.embeddings_cache = data['embeddings'].tolist()
            self.audio_segments = data['segments'].tolist()
            self.current_speaker_count = int(data['speaker_count'])
            
            logger.info(f"Embeddings已从{filepath}加载，共{len(self.embeddings_cache)}个段落")
            return True
            
        except Exception as e:
            logger.error(f"加载embeddings失败: {e}")
            return False
    
    def reset(self):
        """重置所有缓存数据"""
        self.embeddings_cache.clear()
        self.audio_segments.clear()
        self.kmeans_model = None
        self.speaker_labels.clear()
        self.current_speaker_count = 0
        logger.info("说话人识别缓存已重置")
