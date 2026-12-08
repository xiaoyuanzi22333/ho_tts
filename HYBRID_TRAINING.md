# Hybrid TTS

`src/hybrid_model.py` reuses the TTS embedding, speaker condition, losses and full-prefix generation. `sparse: 2` selects alternating GDN and full attention: 6 + 6 blocks with the default 12-layer configuration.

On ren7, run `bash run_hybrid.sh` from `/mnt/data2_hdd/ho/tts`. It uses CUDA 1,2, the `hotts` environment, and project-local dependencies in `.deps`. Cached WenetSpeech4TTS features are read from `/mnt/nas/servers2/ho/TTS/WenetSpeech4TTS/features_sentence_batch_v1`. Training settings are in `config/train_hybrid.yaml`; outputs go to `logs/tts_hybrid_6gdn_6fa`.

Install the cached-training dependencies with `python -m pip install --target .deps 'accelerate>=1.10,<2' 'omegaconf==2.3.0' tensorboard 'numpy<2' einops`. Use the sibling Qwen repository's `hybrid-gdn` branch for the GDN layers; `src_qt` links to `../qt/src`.

Inference detects hybrid checkpoints from their saved `sparse` setting. Generation currently recomputes the complete prefix without KV/state reuse.
