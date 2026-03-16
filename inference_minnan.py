
from indextts.infer import IndexTTS
from vae_verify import visualize_mel_comparison_simple
import torch
import torchaudio
from vae_verify import MelSpectrogramFeatures

tts = IndexTTS(
    cfg_path="checkpoints/config.yaml", 
    model_dir="checkpoints", 
    gpt_ckpt="outputs/checkpoints_MinNan_0204/gpt_freeze_yue_epoch_50.pth",
    is_fp16=False, 
    use_cuda_kernel=True
)


audio_prompt = "/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/MinSpeech/minspeech_full_adjust_audios/S14/S14001/segments/train/S140010069.wav"
text = "以前她儿子也是很会读书 考试都考一百分 不过可惜为了帮家里 他只好休学去工作"

for i in range(10):
    print(f"Inference {i} times")
    output_path = f"minnan_output/minnan_sound_{i}.wav"
    output = tts.infer(audio_prompt, text, output_path)
    