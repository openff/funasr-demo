#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR Speaker Diarization Script
使用 speech_campplus_speaker-diarization_common 模型实现说话人识别功能

功能：
- 在音频文件中标识不同的说话人
- 检测说话人切换点
- 输出每个说话人的时间间隔，带有开始和结束时间戳
- 标记每个说话人片段

作者: AI Assistant
日期: 2025-09-10
"""

import os
import sys
import argparse
import logging
import time
from typing import List, Tuple, Dict, Any

# 处理Python 3.8的zoneinfo兼容性问题
try:
    import zoneinfo
except ImportError:
    try:
        from backports import zoneinfo
        sys.modules['zoneinfo'] = zoneinfo
    except ImportError:
        print("⚠️ 警告: 无法导入zoneinfo，某些功能可能受限")

try:
    from modelscope.pipelines import pipeline
except ImportError as e:
    print(f"❌ 导入ModelScope失败: {e}")
    print("请确保已安装ModelScope: pip install modelscope")
    print("如果是Python 3.8，请安装: pip install backports.zoneinfo")
    sys.exit(1)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('speaker_diarization.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


class SpeakerDiarization:
    """说话人识别类"""

    def __init__(self, model_path: str = None, device: str = "cpu"):
        """
        初始化说话人识别器

        Args:
            model_path (str): 本地模型路径，如果为None则使用在线模型
            device (str): 设备类型，'cpu' 或 'cuda'
        """
        self.model_path = model_path
        self.device = device
        self.pipeline = None
        self._initialize_pipeline()

    def _initialize_pipeline(self):
        """初始化说话人识别pipeline"""
        try:
            logger.info("🔄 正在初始化说话人识别模型...")

            if self.model_path and os.path.exists(self.model_path):
                # 使用本地模型
                logger.info(f"📁 使用本地模型: {self.model_path}")
                self.pipeline = pipeline(
                    task='speaker-diarization',
                    model=self.model_path,
                    device=self.device
                )
            else:
                # 使用在线模型
                logger.error("🌐 使用在线模型: damo/speech_campplus_speaker-diarization_common")
                # self.pipeline = pipeline(
                #     task='speaker-diarization',
                #     model='damo/speech_campplus_speaker-diarization_common',
                #     model_revision='v1.0.0',
                #     device=self.device
                # )

            logger.info("✅ 模型初始化成功")

        except Exception as e:
            logger.error(f"❌ 模型初始化失败: {e}")
            raise

    def process_audio(self, audio_path: str, oracle_num: int = None) -> Dict[str, Any]:
        """
        处理音频文件进行说话人识别

        Args:
            audio_path (str): 音频文件路径
            oracle_num (int): 先验说话人数量，如果提供会得到更准确的结果

        Returns:
            Dict: 说话人识别结果
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        logger.info(f"🎵 开始处理音频文件: {audio_path}")

        try:
            start_time = time.time()

            # 执行说话人识别
            if oracle_num:
                logger.info(f"👥 使用先验说话人数量: {oracle_num}")
                result = self.pipeline(audio_path, oracle_num=oracle_num)
            else:
                result = self.pipeline(audio_path)

            processing_time = time.time() - start_time
            logger.info(f"⏱️ 处理完成，耗时: {processing_time:.2f}秒")

            return result

        except Exception as e:
            logger.error(f"❌ 音频处理失败: {e}")
            raise

    def format_results(self, results: Dict[str, Any]) -> List[Tuple[float, float, int]]:
        """
        格式化识别结果

        Args:
            results: 原始识别结果

        Returns:
            List[Tuple]: [(开始时间, 结束时间, 说话人ID), ...]
        """
        formatted_results = []

        # 处理ModelScope pipeline的输出格式
        if isinstance(results, dict):
            # 检查是否有'text'字段（包含分段信息）
            if 'text' in results:
                segments = results['text']
                for segment in segments:
                    if isinstance(segment, dict):
                        start = segment.get('start', 0)
                        end = segment.get('end', 0)
                        speaker = segment.get('speaker', 0)
                        formatted_results.append((start, end, speaker))
                    elif isinstance(segment, (list, tuple)) and len(segment) >= 3:
                        start, end, speaker = segment[0], segment[1], segment[2]
                        formatted_results.append((start, end, speaker))

            # 检查是否直接包含分段信息
            elif 'segments' in results:
                segments = results['segments']
                for segment in segments:
                    start = segment.get('start', 0)
                    end = segment.get('end', 0)
                    speaker = segment.get('speaker', 0)
                    formatted_results.append((start, end, speaker))

        elif isinstance(results, list):
            # 直接处理列表格式
            for segment in results:
                if isinstance(segment, dict):
                    start = segment.get('start', 0)
                    end = segment.get('end', 0)
                    speaker = segment.get('speaker', 0)
                    formatted_results.append((start, end, speaker))
                elif isinstance(segment, (list, tuple)) and len(segment) >= 3:
                    start, end, speaker = segment[0], segment[1], segment[2]
                    formatted_results.append((start, end, speaker))

        # 按开始时间排序
        formatted_results.sort(key=lambda x: x[0])

        return formatted_results

    def print_results(self, results: List[Tuple[float, float, int]]):
        """
        打印格式化的识别结果

        Args:
            results: 格式化后的识别结果
        """
        print("\n" + "="*60)
        print("🎙️ 说话人识别结果")
        print("="*60)

        if not results:
            print("❌ 未检测到说话人片段")
            return

        # 统计说话人数量
        speakers = set(speaker_id for _, _, speaker_id in results)
        print(f"👥 检测到 {len(speakers)} 个说话人")
        print()

        # 打印每个片段（按要求的格式）
        for start, end, speaker_id in results:
            print(f"说话人{speaker_id}: {start:.1f}秒 - {end:.1f}秒")

        print("\n" + "="*60)

        # 按说话人汇总统计
        print("📊 按说话人汇总:")
        speaker_stats = {}
        for start, end, speaker_id in results:
            if speaker_id not in speaker_stats:
                speaker_stats[speaker_id] = []
            speaker_stats[speaker_id].append((start, end))

        for speaker_id in sorted(speaker_stats.keys()):
            segments = speaker_stats[speaker_id]
            total_time = sum(end - start for start, end in segments)
            print(f"说话人{speaker_id}: {len(segments)}个片段, 总时长: {total_time:.1f}秒")

        print("="*60)

    def save_results(self, results: List[Tuple[float, float, int]], output_path: str):
        """
        保存识别结果到文件

        Args:
            results: 格式化后的识别结果
            output_path: 输出文件路径
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("说话人识别结果\n")
                f.write("="*60 + "\n\n")

                if not results:
                    f.write("未检测到说话人片段\n")
                    return

                # 统计说话人数量
                speakers = set(speaker_id for _, _, speaker_id in results)
                f.write(f"检测到 {len(speakers)} 个说话人\n\n")

                # 写入每个片段
                for start, end, speaker_id in results:
                    f.write(f"说话人{speaker_id}: {start:.1f}秒 - {end:.1f}秒\n")

                f.write("\n" + "="*60 + "\n")

                # 按说话人汇总
                f.write("按说话人汇总:\n")
                speaker_stats = {}
                for start, end, speaker_id in results:
                    if speaker_id not in speaker_stats:
                        speaker_stats[speaker_id] = []
                    speaker_stats[speaker_id].append((start, end))

                for speaker_id in sorted(speaker_stats.keys()):
                    segments = speaker_stats[speaker_id]
                    total_time = sum(end - start for start, end in segments)
                    f.write(f"说话人{speaker_id}: {len(segments)}个片段, 总时长: {total_time:.1f}秒\n")

            logger.info(f"✅ 结果已保存到: {output_path}")

        except Exception as e:
            logger.error(f"❌ 保存结果失败: {e}")
            raise


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="FunASR 说话人识别工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python speaker-audio.py input.wav
  python speaker-audio.py input.wav --speakers 2
  python speaker-audio.py input.wav --model-path /path/to/model --output result.txt
  python speaker-audio.py input.wav --device cuda --speakers 3
        """
    )

    parser.add_argument(
        'audio_file',
        help='输入音频文件路径'
    )

    parser.add_argument(
        '--model-path',
        type=str,
        default='/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common',
        help='本地模型路径 (默认: /home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common)'
    )

    parser.add_argument(
        '--speakers',
        type=int,
        help='先验说话人数量，提供此参数可获得更准确的结果'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='计算设备 (默认: cpu)'
    )

    parser.add_argument(
        '--output',
        type=str,
        help='输出文件路径，如果不指定则只在控制台显示结果'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='显示详细日志信息'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()

    # 设置日志级别
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("🎙️ FunASR 说话人识别系统")
    print("="*60)

    # 验证输入文件
    if not os.path.exists(args.audio_file):
        logger.error(f"❌ 音频文件不存在: {args.audio_file}")
        sys.exit(1)

    # 验证模型路径
    if args.model_path and not os.path.exists(args.model_path):
        logger.warning(f"⚠️ 本地模型路径不存在: {args.model_path}")
        args.model_path = None

    try:
        # 创建说话人识别器
        logger.info("🔧 初始化说话人识别器...")
        diarizer = SpeakerDiarization(
            model_path=args.model_path,
            device=args.device
        )

        # 处理音频
        logger.info(f"🎵 处理音频文件: {args.audio_file}")
        raw_results = diarizer.process_audio(
            args.audio_file,
            oracle_num=args.speakers
        )

        # 打印原始结果用于调试
        if args.verbose:
            logger.debug(f"原始结果: {raw_results}")
        #原始结果:  说话人0: 0.1秒 - 23.8秒  24.1秒 - 32.2秒
        # {'text': [[0.08, 23.84, 0], [24.12, 32.19, 1], [32.47, 34.7, 1], [34.7, 41.02, 0], [41.02, 48.64, 1], [48.64, 51.64, 0]]}
        # 格式化结果
        formatted_results = diarizer.format_results(raw_results)

        # 显示结果
        diarizer.print_results(formatted_results)

        # 保存结果到文件
        if args.output:
            diarizer.save_results(formatted_results, args.output)

        logger.info("🎉 处理完成!")

    except KeyboardInterrupt:
        logger.info("⏹️ 用户中断操作")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ 处理失败: {e}")
        if args.verbose:
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":
    main()