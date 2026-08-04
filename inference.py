"""Simple local HOTTS inference (no server / API). Defaults to Cantonese."""

import argparse

from hotts.infer import HOTTS


def main():
    parser = argparse.ArgumentParser(description="HOTTS local inference")
    parser.add_argument(
        "--text",
        type=str,
        default="喺呢個陽光明媚嘅周末，我哋一家人去咗維多利亞公園散步，仲試咗啲新鮮嘅街頭小食，感覺真係好開心！",
        help="Text to synthesize",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default="wavs/Andy_Lau.wav",
        help="Reference prompt wav",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.wav",
        help="Output wav path",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="checkpoints/config_yue.yaml",
        help="Model config path",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--gpt_ckpt",
        type=str,
        default="checkpoints/gpt_tuned_yue.pth",
        help="GPT checkpoint path",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="yue",
        choices=["yue", "zh", "en"],
        help="Language: yue uses infer_yue, others use infer",
    )
    args = parser.parse_args()

    tts = HOTTS(
        cfg_path=args.config,
        model_dir=args.model_dir,
        gpt_ckpt=args.gpt_ckpt,
    )

    if args.lang == "yue":
        tts.infer_yue(audio_prompt=args.voice, text=args.text, output_path=args.output)
    else:
        tts.infer(audio_prompt=args.voice, text=args.text, output_path=args.output)

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
