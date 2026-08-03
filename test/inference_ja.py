from hotts.infer import HOTTS
import os


tts = HOTTS(
    cfg_path="checkpoints/config_ja.yaml", 
    model_dir="checkpoints", 
    # gpt_ckpt="outputs/checkpoints_ja_UNALdataset_nopretrain_1121/gpt_freeze_yue_epoch_46.pth",
    gpt_ckpt="outputs/checkpoints_ja_UNALdataset_nopretrain_1203/gpt_freeze_yue_epoch_40.pth",
    # gpt_ckpt="checkpoints/gpt.pth",
    is_fp16=False, 
    use_cuda_kernel=True
)

if not os.path.exists("ja_output"):
    os.makedirs("ja_output")
    
# audio_prompt = "test/test_data/jay_zh.wav"
# audio_prompt = "test/test_data/Donald_Trump_cut6.wav"
audio_prompt = "test/test_data/Andy_Lau_cut6.wav"

audio_prompt_list = [
    "test/test_data/jay_zh.wav",
    "test/test_data/Donald_Trump_cut6.wav",
    "test/test_data/Andy_Lau_cut6.wav",
    
    "test/test_data/jay_zh.wav",
    "test/test_data/Donald_Trump_cut6.wav",
    "test/test_data/Andy_Lau_cut6.wav",
]

text_list = [
    "のぞみは満席だったけど、ひかりならギリギリ座れたよ！",
    "ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…",
    "大丈夫、ファスナー付きのシークレットポケットに入れてたからセーフ！",
    
    "遊びはここまでだ",
    "ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…",
    "幻術の世界の何が問題なんだ？",
]

lang_list = [
    "ja",
    "ja",
    "ja",
    "ja",
    "ja",
    "ja",
]

# tts.infer_stream_batch(audio_prompt_list=audio_prompt_list, text_list=text_list, lang_list=lang_list)

text = "こんにちは、良い一日を"
output_path = "ja_output/ja_sound_1.wav"
tts.infer_ja(audio_prompt=audio_prompt, text=text, output_path=output_path)

text = "のぞみは満席だったけど、ひかりならギリギリ座れたよ！"
output_path = "ja_output/ja_sound_2.wav"
tts.infer_ja(audio_prompt=audio_prompt, text=text, output_path=output_path)

text = "ちょっと待って！ヴェトナムのホーチミンでリュック盗まれちゃってさ…"
output_path = "ja_output/ja_sound_3.wav"
tts.infer_ja(audio_prompt=audio_prompt, text=text, output_path=output_path)

text = "大丈夫、ファスナー付きのシークレットポケットに入れてたからセーフ！"
output_path = "ja_output/ja_sound_4.wav"
tts.infer_ja(audio_prompt=audio_prompt, text=text, output_path=output_path)
