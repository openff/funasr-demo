#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
from funasr import AutoModel
import torch.nn.functional as F

def speaker_verification_funasr():
    """
    使用FunASR AutoModel进行说话人验证
    """
    try:
        # 初始化模型
        model = AutoModel(
            model="/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common",
            # 如果是本地模型路径，使用下面这行
            # model="/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common",
            device="cpu"
        )
        
        # 音频文件路径
        speaker1_a_wav = '/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common/examples/speaker1_a_cn_16k.wav'
        speaker1_b_wav = '/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common/examples/speaker1_b_cn_16k.wav'
        speaker2_a_wav = '/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common/examples/speaker2_a_cn_16k.wav'        
        # 检查文件是否存在
        for wav_file in [speaker1_a_wav, speaker1_b_wav, speaker2_a_wav]:
            if not os.path.exists(wav_file):
                print(f"音频文件不存在: {wav_file}")
                return
        
        print("开始提取说话人特征...")
        
        # 提取说话人embedding
        emb1_a = model.generate(speaker1_a_wav, output_emb=True)
        emb1_b = model.generate(speaker1_b_wav, output_emb=True)
        emb2_a = model.generate(speaker2_a_wav, output_emb=True)
        print(emb1_a," ",emb1_b," ",emb2_a)
        #[
        #     {
        # 	'spk_embedding': tensor(
        #                     [
        #                             [1.2609, 0.2966, -0.0075, 0.3229, -2.1612, 0.4667, 0.6182, -0.1054,
        #                             1.4413, -0.1587, 0.1144, -0.1531, 0.9558, -0.1878, 0.1039, -0.2075, -0.3115, -0.1256, -1.7760, -0.1739, -0.3299, 0.7095, -1.1254, -0.1882,
        #                             0.4988, 0.8263, 0.3074, 0.2607, -1.5070, -0.3724, 0.0287, 1.1562, -1.4598, -0.8595, -0.0324, 0.6216, 0.8542, 1.7131, -0.0124, -1.6767, -2.1246, 0.4432, -0.8780, 0.6818, -0.5882, 0.9773, 1.0050, -1.0150,
        #                             2.3357, 0.7015, 0.0946, -0.3523, 1.8847, 0.3442, -0.4388, -0.4532,
        #                             2.6209, 0.7665, -2.3613, 0.8682, -1.5278, 1.2570, 0.0854, -0.2636, -0.4143, -0.4522, 1.6633, 0.3674, -0.3505, -1.6740, -1.1375, -0.1487, -0.7510, 2.6619, -0.4114, 0.7784, -0.3491, 1.0822, 1.7080, 1.3385, -0.2738, -0.8018, 1.2962, 0.4921, -1.9814, -0.7997, -0.2183, -0.9164, -1.2255, 1.6637, 0.6463, 0.1951, 1.1002, -0.3534, 0.0407, -1.5398, -0.2384, -0.2971, -0.1323, -1.0839, 0.5855, -1.2147, 0.5585, -0.3648,
        #                             0.0360, -0.2944, -0.5071, 1.5530, 1.1495, 1.1887, 1.1259, 0.5629,
        #                             0.3084, -0.6752, 0.5382, 0.7431, 1.0557, -0.3536, -0.5278, -0.7712,
        #                             0.9867, 1.7662, -2.0350, -0.8855, 0.2082, -0.7570, -2.2824, 1.7209,
        #                             0.8168, 0.9805, 1.0756, -1.8521, 0.1650, 0.3985, -0.4792, 0.9132,
        #                             0.9189, 0.3330, 0.8031, 0.5278, 0.2387, -0.1359, -0.2314, 0.6408, -0.0849, 0.8664, -0.7930, 2.1568, 1.5836, -0.6603, 2.1014, 0.8179,
        #                             1.9746, 1.5565, 0.0381, -0.2094, -0.4969, 0.9491, -0.1693, 0.1634, -0.0959, 1.2748, -2.4359, -0.3098, -0.0169, 0.6441, 0.7196, -1.2460, -1.8239, -1.2570, 1.1700, 1.3746, 0.3469, -1.3688, 1.2387, -0.4724, -0.5002, 0.1063, 0.8755, 0.3026, -1.2400, -0.3975, -0.6667, 2.8210, -1.6003, -0.5925, 1.8768, 0.0456, 0.5997, -1.1225, 1.8728, -0.5995
        #                             ]
        #                     ]
        #     		)
        #    	 }
        # ]
        
        # 转换为tensor
        emb1_a_tensor = emb1_a[0]['spk_embedding'] 
        emb1_b_tensor = emb1_b[0]['spk_embedding']
        emb2_a_tensor = emb2_a[0]['spk_embedding']
        print(emb1_a_tensor," ",emb1_b_tensor," ",emb2_a_tensor)
        # 计算相似度
        sim_same = F.cosine_similarity(emb1_a_tensor, emb1_b_tensor).item()
        sim_diff = F.cosine_similarity(emb1_a_tensor, emb2_a_tensor).item()
        
        print(f"相同说话人相似度: {sim_same:.4f}")
        print(f"不同说话人相似度: {sim_diff:.4f}")
        
        # 设定阈值判断
        threshold = 0.1
        print(f"\n使用阈值 {threshold} 判断:")
        print(f"speaker1_a vs speaker1_b: {'同一人' if sim_same > threshold else '不同人'}")
        print(f"speaker1_a vs speaker2_a: {'同一人' if sim_diff > threshold else '不同人'}")
        
    except Exception as e:
        print(f"运行出错: {e}")

if __name__ == "__main__":
    speaker_verification_funasr()
