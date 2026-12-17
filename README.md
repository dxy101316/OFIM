<h3 align="center">OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion</h3>

<p align="center"> Xinyang Deng · Zeyu Wang<sup>*</sup> · Kedi Lyu </p>

<p align="center"><sup>1</sup>College of Computer Science and Engineering, Dalian Minzu University, Dalian 116600, China</p>

<p align="center"><sup>2</sup>College of Computer Science and Technology, Jilin University, Changchun 130012, China</p>

<p align="center">
  <a href="manuscript/Main%20Paper.pdf">Paper</a> ·
  <a href="manuscript/Supplementary%20Material.pdf">Supplementary Material</a> ·
  <a href="weights/ofim.pt">40K weights</a>
</p>

## Overview

<p align="justify">
OFIM interpolates missing frames in an infrared-visible video that has already been fused by a third-party method. Bidirectional flow candidate construction (BFCC) warps the two known fused frames toward each missing position. Infrared feature extraction (IFE) provides thermal guidance from the matching infrared frames. Optical flow correction and fused-frame reconstruction (OFF) uses Spatial Mamba to predict residual flow corrections and blending weights. Training is self-supervised: a temporal prior regularizes the blending weights, and each known frame is reconstructed from the opposite candidate. Missing fused frames are not training targets.
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/dxy101316/OFIM/main/assets/framework.png" alt="OFIM framework" width="100%">
</p>

## Media

 ![Fusion Comparison 1](https://raw.githubusercontent.com/dxy101316/OFIM/main/assets/Fusion_Comparison1.gif)  ![Fusion Comparison 2](https://raw.githubusercontent.com/dxy101316/OFIM/main/assets/Fusion_Comparison2.gif)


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

## Prepare your dataset

You can use [M3SVD](https://github.com/Linfeng-Tang/M3SVD), [aligned HDO pairs](https://github.com/xiehousheng/HDO), or your own synchronized, spatially aligned visible and infrared videos. The example below uses a custom dataset named `MyData`. Run all commands from the OFIM repository root.

**Fused frames alone are not enough.** Keep the original infrared (IR) and visible frames. OFIM needs IR at both endpoints, and the eight metrics need all three streams at each target time.

Choose where to keep the source frames. The default layout below stores them outside the repository. If you already have `infrared/` and `visible/` next to `fused/`, use the [split-local layout](datasets/README.md#split-local-layout). Both layouts use the same model and commands.

1. Export the visible and IR videos as matching 8-bit image sequences. Split by sequence before training. Use different sequences for training and testing; OFIM does not create a validation split. Skip `train/` if you only use the bundled weights.
2. Run a third-party fusion method, e.g. [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion), following its own installation and inference instructions. Fuse each sequence separately. Export one fused image per input pair, at the same resolution, with the same filename. Do not pass video files to OFIM.
3. Put the resulting sequence folders in `datasets/MyData/<split>/fused/`. If the fusion tool adds a method folder, copy the **sequence folders inside it**, not the method folder itself.
4. For evaluation, keep the test sequence complete. OFIM simulates a gap **after fusion** by reading only the two endpoints for prediction. Do not delete the intermediate reference files. For real gaps, see [Missing frames without references](#missing-frames-without-references).

External-source layout: keep only fused frames in the project. In this example, `OFIM/` and `sources/` are next to each other:

```text
OFIM/
  config.yaml
  weights/ofim.pt
  datasets/MyData/
    train/fused/scene01/                    0001.png ... 0035.png
    test/fused/scene02/                     0001.png ... 0007.png
sources/MyData/
  train/infrared_Enhance/scene01/            0001.png ... 0035.png
  train/visible_Enhance/scene01/             0001.png ... 0035.png
  test/infrared_Enhance/scene02/             0001.png ... 0007.png
  test/visible_Enhance/scene02/              0001.png ... 0007.png
```

Use the exact folder names above, including capitalization. Match sequence names, frame names **and extensions** across streams. Files are sorted lexicographically, so use zero-padded names. PNG is recommended; BMP, JPG/JPEG and TIF/TIFF are also supported. See [datasets/README.md](datasets/README.md) for the input requirements of each step.

## Configure OFIM

Edit the following fields **in the existing [config.yaml](config.yaml)**. Merge them into their sections; keep all other settings. Do not replace the entire file with this excerpt. The key under `sources` must match the dataset directory name exactly (`MyData` here). It points to the external folder **above** `train/` and `test/`, not to a modality. Paths can be absolute or relative to the repository root.

```yaml
sources:
  MyData: ../sources/MyData

train:
  root: datasets/MyData/train
  output: outputs/train

inference:
  input: datasets/MyData/test
  sequence: "scene02"
  left: "0001.png"
  gap: 5
  checkpoint: weights/ofim.pt
  output: null
  crop: null

metrics:
  reference: null
```

For another dataset, replace `MyData` in the source key and paths and set the sequence and left filename to your own. Quote numeric sequence names. For the split-local layout, set `sources: {}` or remove just that dataset's entry. For example, set `M3SVD: null` under `sources` to use local M3SVD frames while keeping HDO external.

All scripts accept `--config path/to/config.yaml`. Command-line options override the YAML for that invocation only.

## Interpolate and evaluate

**No training is needed** to use the bundled 40K checkpoint. With the configuration above, run:

```bash
python test.py
python metrics.py
```

Each call processes **one interval**, not the entire test set. For `gap: 5`, OFIM uses the fused and IR frames at `0001.png` and `0007.png` to predict `0002.png` through `0006.png`. The right endpoint is the file `gap + 1` positions after the left one. Repeat for each interval you want to evaluate.

With automatic output (`inference.output: null`), the predictions are `results/MyData/scene02_K5_0001_0002.png` through `scene02_K5_0001_0006.png`. Scores go to `results/MyData/scene02_K5_0001_0002_metrics.csv`. With an explicit output folder such as `results/MyData/K5`, the files are `0001.png` through `0005.png` and `metrics.csv` in that folder.

The CSV has one row per prediction and a final `mean` row for this interval. The script also prints the means. Metrics use the luminance predictions, not the optional previews in `color/` with interpolated endpoint chroma.

| Group | CSV columns | References at each missing position |
| --- | --- | --- |
| Reconstruction | PSNR ↑, SSIM ↑, D-PSNR ↑, D-MAE ↓ | Original fused frame. The dynamic mask is derived from the two fused endpoints. |
| Fusion quality | VIF ↑, Qabf ↑, QY ↑, QCB ↑ | Aligned infrared and visible frames |

`Qabf`, `QY` and `QCB` denote $Q^{AB/F}$, $Q_Y$ and $Q_{CB}$. Lower D-MAE is better; higher is better for the other seven metrics. All eight scores require matching image dimensions of at least 41 × 41 pixels after cropping.

To change the interval or crop, pass **the same** `--input`, `--sequence`, `--left`, `--gap`, `--crop` and `--output` settings to both commands. For example, to test K=3 with a 256 × 256 center crop:

```bash
python test.py --gap 3 --crop 256 --output results/MyData/K3
python metrics.py --gap 3 --crop 256 --output results/MyData/K3
```

Choose a new or empty output folder for each run: inference refuses to overwrite predictions. Without `--crop`, the default `crop: null` uses full resolution.

## Train on your own data

With the default 40K configuration, use images of at least 256 × 256 pixels and at least one training sequence of 34 or more frames. Each configured gap K requires a sequence of at least `3 * (K + 1) + 1` frames. For shorter sequences, remove unsupported gaps from `train.gap_weights` and make the remaining positive weights sum to 1. For smaller images, reduce `train.crop`.

```bash
python train.py
```

Training samples all eligible paired sequences under `train.root`. The defaults are 40,000 updates, batch size 10, and K=1/3/5/10 sampled at 55/30/10/5%. The optional `python split.py` exports the sampled intervals to `<train.output>/intervals.tsv`; training generates them automatically.

- `outputs/train/last.pt` stores the training state. Resume with `python train.py --resume` using the same configuration and data. For a new run, change `train.output`.
- `outputs/train/ofim.pt` is the final model. Training does not replace `weights/ofim.pt`. To evaluate your model on the same test interval, run:

```bash
python test.py --checkpoint outputs/train/ofim.pt --output results/MyData/trained
python metrics.py --output results/MyData/trained
```

For a quick pipeline check, temporarily set `train.steps: 3` and `train.output: outputs/smoke` in the existing `train` section. Run `python train.py` and use `outputs/smoke/ofim.pt` instead of `outputs/train/ofim.pt`. Restore the original settings before full training.

## Missing frames without references

If the intermediate frames are genuinely missing, place four endpoint files in an `input/` folder: `fused_left.png`, `fused_right.png`, `infrared_left.png` and `infrared_right.png`. Set `inference.sequence` and `inference.left` to `null`, then run:

```bash
python test.py --input input --gap 5 --output results/gap
```

Inference does not need intermediate frames. **You cannot compute all eight metrics without the corresponding references.** If you have them separately, put the five target frames in each of `reference/fused/`, `reference/infrared/` and `reference/visible/`, numbered `0001.png` through `0005.png` in temporal order, without a sequence subfolder. Then run:

```bash
python metrics.py --input input --gap 5 --output results/gap --reference reference
```
