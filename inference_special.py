from indextts.infer import IndexTTS
from vae_verify import visualize_mel_comparison_simple
import torch
import torchaudio
from vae_verify import MelSpectrogramFeatures

tts = IndexTTS(
    cfg_path="checkpoints/config_hoho.yaml", 
    model_dir="checkpoints", 
    # gpt_ckpt="outputs/checkpoints_hohov2_0115/gpt_freeze_yue_epoch_200.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0120/gpt_freeze_yue_epoch_200.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0123/gpt_freeze_yue_epoch_150.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0128/gpt_freeze_yue_epoch_500.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0203/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0206/gpt_freeze_yue_epoch_100.pth",
    # gpt_ckpt="outputs/checkpoints_hohov2_0209/gpt_freeze_yue_epoch_100.pth",
    
    # gpt_ckpt="outputs/checkpoints_hohov2_0210/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0211/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0226/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0227/gpt_freeze_yue_epoch_600.pth",
    
    # gpt_ckpt = "outputs/checkpoints_hohov2_0302/gpt_freeze_yue_epoch_600.pth",
    
    # gpt_ckpt = "outputs/checkpoints_hohov2_0305/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0306/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0307/gpt_freeze_yue_epoch_600.pth",
    # gpt_ckpt = "outputs/checkpoints_hohov2_0308/gpt_freeze_yue_epoch_600.pth",
    
    gpt_ckpt = "outputs/checkpoints_hohov2_0319/gpt_freeze_yue_epoch_600.pth",

    is_fp16=False, 
    use_cuda_kernel=True
)



audio_prompt = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0099_2.wav"
# audio_prompt = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0099_1.wav"

# audio_prompt = "0099_1_verbal.wav"
audio_prompt = "0099_2_verbal.wav"



# text = "老公别弄了，我受不了了<moan>"
# text = "<moan>受不了了爸爸我受不了了<moan>"
# text = "老公别弄了，我受不了了"
# text="受不了了爸爸我受不了了"

target_wav = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0099_1.wav"
text="速度快一点<moan><moan><moan>"

target_wav="/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0099_2.wav"
text="不准射哦我让你射你才能射<moan><moan><moan>"

# text="速度快一点啊，啊，啊，啊，啊"
# text="速度快一点"
# text="不准射哦我让你射你才能射"

# text="<moan><moan><moan>"

# audio_prompt = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0015_0.wav"
# text="<moan><moan><moan><moan><moan>"; target_wav="/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_v1_0120_audio_segmented_normalized/0015_0.wav"
# text = "速度快一点啊"
# text = "快点干我爸爸<moan><moan><moan>"

device = torch.device("cuda")
vae = tts.dvae


target_data, target_sr = torchaudio.load(target_wav)
if target_sr != 24000:
    target_data = torchaudio.transforms.Resample(target_sr, 24000)(target_data)
target_wav = target_data.mean(dim=0, keepdim=True)
target_mel = MelSpectrogramFeatures()(target_wav)
target_mel = target_mel.to(device)
reconstructed_mels = vae.infer(target_mel)[0]

# verbal_text = "不准射哦我让你射你才能射<moan><moan><moan><moan><moan><moan>"
# verbal_text = "速度快一点<moan><moan><moan><moan><moan><moan><moan>"
verbal_text = "快点干我爸爸。<moan><moan><moan><moan><moan><moan>"
# verbal_text = "<moan><moan><moan><moan><moan><moan>" # 凑合
# verbal_text = "<scream><scream><scream><scream><scream><scream>" # 烂
# verbal_text = "<hum><hum><hum><hum><hum><hum>" # 凑合
# nonverbal_text = "<moan><moan><moan>"

for i in range(10):
    print("-"*100)
    print(f"Inference {i} times")
    # output_path = f"special_output/special_sound_hoho_{i}.wav"
    verbal_output_path = f"special_output/special_sound_hoho_{i}_verbal.wav"
    verbal_codes, verbal_wav = tts.infer_hoho(audio_prompt, verbal_text, verbal_output_path)
    # nonverbal_output_path = f"special_output/special_sound_hoho_{i}_nonverbal.wav"
    # nonverbal_codes, nonverbal_wav = tts.infer_hoho(audio_prompt, nonverbal_text, nonverbal_output_path)
    
    # complete_wav = torch.cat([verbal_wav, nonverbal_wav], dim=1)
    # torchaudio.save(f"special_output/special_sound_hoho_{i}.wav", complete_wav.to(torch.int16), 24000)