"""
replay_generator_UNet.py
=======================
Generates synthetic "replay" audio with the multi-speaker U-Net model.
Designed for massive DATA AUGMENTATION: processes an entire folder of
clean audio and saves replay versions for the selected speaker.

USAGE (command line):
---------------------
  # Single speaker on a folder:
  python replay_generator_UNet.py --input ./clean --output ./replay_iPhone \\
         --speaker iPhone --weights UNet_multi-speaker_best.pth

  # All 4 speakers at once (creates a subfolder per speaker):
  python replay_generator_UNet.py --input ./clean --output ./replay \\
         --speaker all --weights UNet_multi-speaker_best.pth

REQUIREMENTS: torch, librosa, soundfile, numpy   (see requirements.txt)
Place this script next to UNet model.py.
"""

import os
import argparse
import numpy as np
import torch
import librosa
import soundfile as sf

from UNet_model import ConditionalUNet, SPEAKER_TO_ID

FS = 16000  # sampling frequency of the model (fixed)


@torch.no_grad()
def generate_replay(model, audio, loudspeaker_id, device):
    x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    idt = torch.tensor([loudspeaker_id], dtype=torch.long).to(device)
    y = model(x, idt).squeeze().cpu().numpy()
    # Peak normalization at output (prevents saturation and leverages dynamic range when saving)
    pico = np.max(np.abs(y))
    if pico > 0:
        y = y / pico
    return y


def process_folder(model, folder_in, folder_out, loudspeaker, device):
    os.makedirs(folder_out, exist_ok=True)
    loudspeaker_id = SPEAKER_TO_ID[loudspeaker]
    wavs = [f for f in os.listdir(folder_in) if f.lower().endswith('.wav')]
    print(f"[{loudspeaker}] {len(wavs)} audio files -> {folder_out}")
    for i, name in enumerate(wavs, 1):
        audio, _ = librosa.load(os.path.join(folder_in, name), sr=FS, mono=True)
        replay = generate_replay(model, audio, loudspeaker_id, device)
        sf.write(os.path.join(folder_out, name), replay, FS)
        if i % 50 == 0:
            print(f"    {i}/{len(wavs)}")
    print(f"[{loudspeaker}] done.")


def main():
    ap = argparse.ArgumentParser(description="Synthetic replay generator (U-Net multi-speaker)")
    ap.add_argument('--input', required=True, help='folder with clean .wav files')
    ap.add_argument('--output',  required=True, help='output folder')
    ap.add_argument('--loudspeaker', required=True,
                    help="BOOM 3 | VM-BS35 | iPhone | iPad | all")
    ap.add_argument('--weights',   required=True, help='path to trained .pth')
    ap.add_argument('--base_channels', type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = ConditionalUNet(base_channels=args.base_channels).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    print("Weights loaded:", args.weights)

    if args.loudspeaker.lower() == "all":
        for spk in SPEAKER_TO_ID:
            sub = os.path.join(args.output, spk.replace(" ", "_"))
            process_folder(model, args.input, sub, spk, device)
    else:
        if args.loudspeaker not in SPEAKER_TO_ID:
            raise ValueError(f"Invalid loudspeaker. Options: {list(SPEAKER_TO_ID)} or 'all'")
        process_folder(model, args.input, args.output, args.loudspeaker, device)

    print("\nCompleted.")


if __name__ == "__main__":
    main()