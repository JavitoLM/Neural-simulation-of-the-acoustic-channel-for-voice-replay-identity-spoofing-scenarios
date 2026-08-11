# Acoustic channel simulator for replay attacks

Final project deliverable (UGR) for the anti-spoofing data augmentation project
(Veridas). Contains **two replay simulators**, both start from a clean voice audio
and generate its "replay" version for a specific loudspeaker:

1. **Neural U-Net** (a single network for 4 speakers) — Python folder.
2. **Hammerstein model** (one per loudspeaker) — MATLAB scripts.

Available speakers: **BOOM 3, VM-BS35, iPhone, iPad**.
Everything works at **16 kHz, mono**.

---

## 1. Neural U-Net (Python)

### Files
- `UNet_model.py` — network definition (does not run standalone).
- `replay_generator_UNet.py` — generates replay in batch.
- `UNet_multi_loudspeakers_best.pth` — trained weights (final model).
- `requirements.txt` — dependencies.

### Installation
```bash
pip install -r requirements.txt
```

### Usage — batch data augmentation
```bash
# One loudspeaker on a folder of clean audio:
python replay_generator_UNet.py --input ./clean --output ./replay_iPhone --loudspeaker iPhone --weights UNet_multi_loudspeakers_best.pth

# All 4 loudspeakers at once (creates replay/BOOM_3, replay/VM-BS35, ...):
python replay_generator_UNet.py --input ./clean --output ./replay --loudspeaker all --weights UNet_multi_loudspeakers_best.pth
```

### Configuration parameters
| Parameter | Value | Description |
|---|---|---|
| `--input` | path | folder with clean `.wav` files |
| `--output` | path | output folder |
| `--loudspeaker` | `BOOM 3`,`VM-BS35`,`iPhone`,`iPad`,`all` | loudspeaker to simulate |
| `--weights` | path | weights `.pth` file |
| `--base_channels` | 32 | (fixed; only change if retraining) |

**Pipeline details (fixed, already implemented):**
- Input: mono 16 kHz, **RMS** normalization (as in training).
- Output: **peak** normalization.
- Architecture: 1D U-Net, 4 levels, `base_channels=32`, `embed_dim=16`,
  kernel 15, loudspeaker conditioning via *embedding* in the bottleneck.

---

## 2. Hammerstein Model (MATLAB)

Based on the Synchronized Swept-Sine (Novak et al., 2015). A "model" =
the `Gm` filters of a loudspeaker, estimated from its swept-sine recording.

### Files
- `estimate_Hammerstein.m` — estimates and **saves** the filters of a loudspeaker (`.mat`).
- `replay_generator_Hammerstein.m` — **applies** a `.mat` to a folder of audio files.
- `Hammerstein BOOM 3.mat`, `Hammerstein VM-BS35.mat`,
  `Hammerstein iPhone.mat`, `Hammerstein iPad.mat` — the 4 already estimated models.

### Usage — models already come estimated; just apply
In `replay_generator_Hammerstein.m`, edit the header:
```matlab
modelo_mat  = 'Hammerstein iPhone.mat';
carpeta_in  = './clean';
carpeta_out = './Replay Hammerstein iPhone';
```
and run. Generates replay at 16 kHz in `folder_out`.

---

## Notes
- The two simulators are **interchangeable**: same type of input/output,
  to be able to compare data augmentation with one or the other.
- U-Net captures non-linearities better but introduces slight background noise;
  Hammerstein is cleaner but is a parametric model.
- U-Net performance per loudspeaker (PESQ, validation): BOOM 3 ≈ 2.94,
  VM-BS35 ≈ 2.90, iPhone ≈ 2.70, iPad ≈ 2.24.