'''
Using the finetuned emotion recognization model

rec_result contains {'feats', 'labels', 'scores'}
	extract_embedding=False: 9-class emotions with scores
	extract_embedding=True: 9-class emotions with scores, along with features

9-class emotions: 
iic/emotion2vec_plus_seed, iic/emotion2vec_plus_base, iic/emotion2vec_plus_large (May. 2024 release)
iic/emotion2vec_base_finetuned (Jan. 2024 release)
    0: angry
    1: disgusted
    2: fearful
    3: happy
    4: neutral
    5: other
    6: sad
    7: surprised
    8: unknown
'''

from funasr import AutoModel

# model="iic/emotion2vec_base"
# model="iic/emotion2vec_base_finetuned"
# model="iic/emotion2vec_plus_seed"
# model="iic/emotion2vec_plus_base"

model = AutoModel(
    model="/home/jbj/openai/modle/funasr/emotion2vec_plus_large"
)

wav_file = "/home/jbj/openai/modle/funasr/speech_campplus_sv_zh-cn_16k-common/examples/speaker1_a_cn_16k.wav"

#   [{'key': 'speaker1_a_cn_16k', 'labels': 
#     ['生气/angry'           , '厌恶/disgusted', '恐惧/fearful'          , '开心/happy'          , '中立/neutral'
#      , '其他/other', '难过/sad', '吃惊/surprised', '<unk>']
#     , 'scores':
#     [0.00012558592425193638, 8.69145369506441e-05, 1.556859933771193e-05, 0.02744324691593647, 0.9715141654014587
#      , 5.840808626089711e-06, 0.0007780652376823127, 3.061742609133944e-05, 2.569492618675895e-09]}]

rec_result = model.generate(wav_file, output_dir="./outputs", granularity="utterance", extract_embedding=False)
print(rec_result)