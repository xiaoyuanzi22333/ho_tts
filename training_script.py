from omegaconf import OmegaConf
import torch
from indextts.infer import IndexTTS
from indextts.vqvae.xtts_dvae import DiscreteVAE
from trainer.dataset import get_mel_codes

cfg_path = "checkpoints/config.yaml"
dvae_path = "checkpoints/dvae.pth"

















if __name__ == "__main__":
    cfg = OmegaConf.load(cfg_path)
    dvae = DiscreteVAE(**cfg.vqvae)
    
    dvae_param = torch.load(dvae_path)
    dvae.load_state_dict(dvae_param['model'])
    
    codes = get_mel_codes(dvae, 'test_data/Donald_Trump_cut6.wav')
    
    print(codes)
    
    torch.save(codes, "audio_codes.pt")
    