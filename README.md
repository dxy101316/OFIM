<h3 align="center">OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion</h3>

<p align="center"> Xinyang Deng · Zeyu Wang<sup>*</sup> · Kedi Lyu </p>

<p align="center"><sup>1</sup>College of Computer Science and Engineering, Dalian Minzu University, Dalian 116600, China</p>

<p align="center"><sup>2</sup>College of Computer Science and Technology, Jilin University, Changchun 130012, China</p>

## Overview

<p align="justify">
OFIM is a an optical flow-driven frame interpolation model for Infrared-visible video fusion. OFIM consists of bidirectional flow candidate construction (BFCC), infrared feature extraction (IFE), and optical flow correction and fused-frame reconstruction (OFF). BFCC derives target-position flows from the bidirectional motion between two known fused frames and propagates their content to construct two candidates, helping preserve the observed fusion appearance. IFE extracts features from the corresponding known infrared frames, providing thermal guidance for flow correction. OFF employs Spatial Mamba to predict corrected sampling flows to the initial flows and blending weights, and uses the corrected flows to reconstruct the missing fused frames. During training, we introduce a self-supervised strategy that regularizes candidate weights with a temporal prior and reconstructs each known frame from the opposite-side candidate, without using fused-frame targets at the missing positions.
</p>

<p align="center">
  <img src="assets/framework.png" alt="MTG-Fusion teaser" width="100%">
</p>

## Media

 ![Fusion Comparison 1](assets/Fusion_Comparison1.gif)  ![Fusion Comparison 2](assets/Fusion_Comparison2.gif) 


## Installation

<p align="justify">
Run the commands from the repository root. The tested environment uses Linux, Python 3.10, PyTorch 2.1.0 with CUDA 11.8, and one NVIDIA GPU. Building the Mamba extensions from source requires a compatible CUDA toolkit and C++ compiler.
</p>

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "pip<26" "setuptools<81" wheel
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.3 packaging==26.0 ninja==1.13.0
python -m pip install --no-build-isolation -r requirements.txt
```

## Prepare the videos

<div align="justify">

1. Download [M3SVD](https://github.com/Linfeng-Tang/M3SVD) or [HDO](https://github.com/xiehousheng/HDO) from the dataset authors. Use temporally synchronized, spatially aligned visible and infrared frames. For HDO, use the aligned pairs.
2. Choose your training and test sequences. Keep the splits disjoint. If you need a validation set, set it aside yourself. OFIM does not reserve any sequences automatically.
3. **Run a video fusion method such as [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion) on the visible and infrared streams of both splits.** Save the resulting fused frames under `fused/`. OFIM interpolates an existing fused video; it does not generate the initial fusion from raw RGB and IR.
4. Place the frames in the existing [datasets/](datasets/README.md) folders as shown below. Create one subfolder per sequence under each modality. Preserve the same sequence names and zero-padded filenames across modalities. Each sequence must be in chronological order with no gaps for simulated interpolation. The example names are placeholders.

</div>

```text
datasets/
├── M3SVD/
│   ├── train/
│   │   ├── fused/
│   │   │   └── seq01/0001.png, 0002.png, ...
│   │   └── infrared/
│   │       └── seq01/0001.png, 0002.png, ...
│   └── test/
│       ├── fused/seq02/
│       ├── infrared/seq02/
│       └── visible/seq02/
└── HDO/
    ├── train/
    │   ├── fused/seq03/
    │   └── infrared/seq03/
    └── test/
        ├── fused/seq04/
        ├── infrared/seq04/
        └── visible/seq04/
```

<div align="justify">

Only prepare the splits you use. The example trains on M3SVD and evaluates on HDO; it does not require an HDO training split. Training reads fused and infrared endpoints only. The visible frames are required for fusion metrics, not for OFIM inference. When evaluating complete videos, gaps are simulated **after** fusion.

</div>

## Configure OFIM

<div align="justify">

Edit [config.yaml](config.yaml). Relative paths are resolved from the project root. To change datasets, edit `train.root` and/or `inference.input`. Each path points to a split, not to an individual modality.

</div>

| Key | Default | Purpose |
| --- | --- | --- |
| `train.root` | `datasets/M3SVD/train` | Training split with `fused/` and `infrared/` |
| `train.output` | `outputs/train` | Checkpoints and final model |
| `train.steps`, `train.batch_size`, `train.crop` | `40000`, `10`, `256` | Updates, batch size, square center crop |
| `train.gap_weights` | `{1: 0.55, 3: 0.30, 5: 0.10, 10: 0.05}` | Probabilities of the four training gap lengths |
| `inference.input` | `datasets/HDO/test` | Test split or directory with four endpoint images |
| `inference.sequence` | `null` | Sequence folder name. Set it when the split contains multiple sequences. Quote numeric names. |
| `inference.left` | `null` | Left boundary filename, e.g. `"0001.png"`. Defaults to the first frame. |
| `inference.gap` | `5` | Number of frames to interpolate |
| `inference.checkpoint` | `weights/ofim.pt` | Use `outputs/train/ofim.pt` for your trained model |
| `inference.output` | `outputs/predictions` | New or empty directory for one interval |
| `inference.crop` | `null` | Full resolution by default. Set to `256` for a 256 x 256 center crop. |
| `metrics.reference` | `null` | Use the test split for reference frames; override only if stored separately |

## Train

```bash
python train.py
```

<div align="justify">

Every paired sequence in `train.root` is eligible for sampling. For gap K, a sequence needs at least `3 * (K + 1) + 1` frames. The defaults require at least one sequence of 34 frames and images at least 256 x 256. Training uses AdamW and the two self-supervised losses in `loss`. No intermediate fused image is used as a training target.

The final model is saved to `outputs/train/ofim.pt`. To resume from `outputs/train/last.pt`, use `python train.py --resume` with the same configuration and data. The optional `python split.py` exports the sampled intervals as a TSV file; training generates them automatically.

</div>

## Interpolate one interval

<div align="justify">

**Complete test sequence.** For the example HDO sequence above, run:

</div>

```bash
python test.py --sequence seq04 --left 0001.png --gap 5
```

<div align="justify">

With consecutively numbered frames, the endpoints are `0001.png` and `0007.png`. OFIM reads only their fused and infrared images and predicts frames `0002.png` through `0006.png`. Output names are relative to the gap: `0001.png` corresponds to the first prediction. The output directory holds luminance predictions; `color/` holds RGB previews with interpolated endpoint chroma.

**Your trained weights.** Use a different output directory to avoid overwriting existing predictions:

</div>

```bash
python test.py --sequence seq04 --left 0001.png --gap 5 --checkpoint outputs/train/ofim.pt --output outputs/trained
```

<div align="justify">

**Real missing frames.** If intermediate files do not exist, put `fused_left.png`, `fused_right.png`, `infrared_left.png`, and `infrared_right.png` in [datasets/input/](datasets/input/). Leave `inference.sequence` and `inference.left` as `null`, then run:

</div>

```bash
python test.py --input datasets/input --gap 5 --output outputs/gap
```

## Evaluate

<p align="justify">
For a simulated gap, use the same input, sequence, left frame, gap, crop and output directory as inference. The script compares each prediction to its corresponding target, not to the endpoint with the same filename.
</p>

```bash
python metrics.py --sequence seq04 --left 0001.png --gap 5
```

<div align="justify">

The script writes per-frame scores and their mean to `metrics.csv` inside the prediction directory. Reconstruction metrics are PSNR, SSIM, D-PSNR and D-MAE. Fusion metrics are VIF, $Q^{AB/F}$, $Q_Y$ and $Q_{CB}$. D-MAE is lower-is-better; the other seven metrics are higher-is-better. Evaluation requires reference frames for all three modalities.

All scripts accept `--config path/to/config.yaml`. Command-line options override the corresponding YAML values for that run.

</div>
