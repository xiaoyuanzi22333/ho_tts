from indextts.infer import IndexTTS

tts = IndexTTS(
    cfg_path="checkpoints/config.yaml", 
    model_dir="checkpoints", 
    gpt_ckpt="outputs/checkpoints_special_1106/gpt_freeze_yue_epoch_4.pth",
    # gpt_ckpt="checkpoints/gpt.pth",
    is_fp16=False, 
    use_cuda_kernel=True
)
 

for i in range(100000):
    text = "啊啊，啊啊啊啊，啊啊"
    # audio_prompt = "special/special_case.wav"
    # audio_prompt = "special/mix_short_case.wav"
    # audio_prompt = "special/normal_case.wav"
    # audio_prompt = "special/mix_long_case.wav"

    audio_prompt_list = [
        "special/special_case.wav",
        "special/mix_short_case.wav",
        "special/normal_case.wav",
        "special/mix_long_case.wav",
    ]

    for audio_prompt in audio_prompt_list:
        for i in range(5):
            output_path = f"special_data_test/special_sound_{audio_prompt.split('/')[-1].split('.')[0]}_{i}.wav"
            tts.infer(audio_prompt, text, output_path)