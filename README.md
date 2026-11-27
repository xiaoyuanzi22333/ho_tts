# AGTTS

Autoregressive codec TTS with frozen WavTokenizer and CAMPPlus, shared text/audio embedding and dual heads.

See [README_TTS.md](README_TTS.md) for training and inference. The four controlled legacy-model experiments are in `experiments/ag_ablation_20261124/`.

Clone `ae` and `Qwen` alongside this repository (name the latter directory `qt`); pinned revisions are in `dependencies.json`. Use the `ho` conda environment. Checkpoints, datasets, logs, generated audio, and credentials are intentionally excluded.

This `agtts` branch contains the current experimental project. The repository main branch retains the earlier HOTTS project.
