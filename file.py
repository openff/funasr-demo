from funasr import AutoModel
import soundfile
import os

# 流式配置参数
chunk_size = [0, 10, 5]  # [0, 10, 5] 600ms, [0, 8, 4] 480ms
encoder_chunk_look_back = 4  # encoder自注意力回望的chunk数量
decoder_chunk_look_back = 1  # decoder交叉注意力回望的encoder chunk数量

# 加载流式模型
model = AutoModel(model="/home/jbj/openai/modle/funasr/paraformer-zh-streaming"
                  , model_revision="v2.0.4"
                  ,device="cpu"
                  , disable_update=True,  # 禁用更新检查
                )

# 读取音频文件
wav_file = "/home/jbj/openai/whisper/test/out6.wav"  # 使用你的音频文件
speech, sample_rate = soundfile.read(wav_file)

# 计算chunk步长
chunk_stride = chunk_size[1] * 960  # 600ms对应的采样点数

# 初始化缓存
cache = {}
total_chunk_num = int(len(speech-1)/chunk_stride+1)

print(f"音频总长度: {len(speech)/16000:.2f}秒")
print(f"分割为{total_chunk_num}个chunk进行流式处理")

# 逐chunk处理
for i in range(total_chunk_num):
    speech_chunk = speech[i*chunk_stride:(i+1)*chunk_stride]
    is_final = i == total_chunk_num - 1
    
    res = model.generate(
        input=speech_chunk, 
        cache=cache, 
        is_final=is_final, 
        chunk_size=chunk_size, 
        encoder_chunk_look_back=encoder_chunk_look_back, 
        decoder_chunk_look_back=decoder_chunk_look_back
    )
    
    if res:
        print(f"Chunk {i+1}/{total_chunk_num}: {res[0]['text']}")
