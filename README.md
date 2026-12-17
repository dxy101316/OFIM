<h3 align="center">OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion</h3>

<p align="center"> Xinyang Deng · Zeyu Wang<sup>*</sup> · Kedi Lyu </p>

<p align="center"><sup>1</sup>College of Computer Science and Engineering, Dalian Minzu University, Dalian 116600, China</p>

<p align="center"><sup>2</sup>College of Computer Science and Technology, Jilin University, Changchun 130012, China</p>

<p align="center">
  <a href="manuscript/Main%20Paper.pdf">Paper</a> ·
  <a href="manuscript/Supplementary%20Material.pdf">Supplementary Material</a>
</p>

## Overview

<p align="justify">
OFIM interpolates missing frames in an infrared-visible video that has already been fused by a third-party method. Bidirectional flow candidate construction (BFCC) warps the two known fused frames toward each missing position. Infrared feature extraction (IFE) provides thermal guidance from the matching infrared frames. Optical flow correction and fused-frame reconstruction (OFF) uses Spatial Mamba to predict residual flow corrections and blending weights. Training is self-supervised: a temporal prior regularizes the blending weights, and each known frame is reconstructed from the opposite candidate. Missing fused frames are not training targets.
</p>

<p align="right">
  <img src="assets/framework.png" alt="OFIM framework" width="95.17%">
</p>

## Media

<p align="center">
  <a href="assets/Fusion_Comparison1.gif"><img src="assets/Fusion_Comparison1.gif" alt="Fusion Comparison 1" width="48%"></a>
  <a href="assets/Fusion_Comparison2.gif"><img src="assets/Fusion_Comparison2.gif" alt="Fusion Comparison 2" width="48%"></a>
</p>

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

## Prepare M3SVD and HDO

<div align="justify">

1. Download [M3SVD](https://github.com/Linfeng-Tang/M3SVD) or [HDO](https://github.com/xiehousheng/HDO). Use synchronized, spatially aligned visible and infrared (IR) frames. For HDO, use the aligned pairs. Keep training and test sequences separate.
2. Run a third-party video fusion method such as [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion) on the visible and IR frames of each sequence. Export one fused image per pair, preserving the original resolution, sequence name and filename. OFIM interpolates fused frames; it does not perform the initial fusion.
3. Place the fused and matching IR sequence folders **side by side under the same split**. Include visible frames in the test split to compute all eight metrics. You can skip the training split when using the bundled weights.

```text
datasets/
├── M3SVD/
│   ├── train/
│   │   ├── fused/0105_1613/0000.png
│   │   └── infrared/0105_1613/0000.png
│   └── test/
│       ├── fused/0111_1716/0000.png
│       ├── infrared/0111_1716/0000.png
│       └── visible/0111_1716/0000.png
└── HDO/
    └── test/
        ├── fused/a/000001.jpg
        ├── infrared/a/000001.jpg
        └── visible/a/000001.jpg
```

The tree shows the first file of each example sequence. Include the remaining frames with matching names and extensions. Keep complete sequences for evaluation: gaps are simulated **after fusion**. See [datasets/README.md](datasets/README.md) for naming and input requirements.

## Configure OFIM

The defaults in [config.yaml](config.yaml) train on M3SVD and run inference on HDO. Point each path at the **split directory**, not at `fused/` or `infrared/`. The scripts resolve relative paths from the repository root.

| Setting | Default | What to change |
| --- | --- | --- |
| `train.root` | `datasets/M3SVD/train` | Training split containing `fused/` and `infrared/` |
| `train.output` | `outputs/train` | Directory for training checkpoints |
| `inference.input` | `datasets/HDO/test` | Use `datasets/M3SVD/test` for M3SVD |
| `inference.sequence`, `inference.left` | `null`, `null` | Sequence and left endpoint, e.g. `"a"` and `"000001.jpg"`. Defaults to the first of each in sorted order. |
| `inference.gap` | `5` | Number of consecutive missing frames, K |
| `inference.checkpoint` | `weights/ofim.pt` | Use `outputs/train/ofim.pt` after training |
| `inference.output` | `null` | Automatic output under `results/HDO/` or `results/M3SVD/` |
| `inference.crop` | `null` | Full resolution. Set to `256` for a 256 × 256 center crop. |
| `metrics.reference` | `null` | Use the same test split for references |

All scripts accept `--config path/to/config.yaml`. Command-line options override the YAML for that invocation only.

## Interpolate and evaluate

Use the bundled 40K weights without training. Run the pair of commands for the dataset you prepared. Replace the example sequence and filename if necessary.

**HDO, K=5**

```bash
python test.py --input datasets/HDO/test --sequence a --left 000001.jpg --gap 5
python metrics.py --input datasets/HDO/test --sequence a --left 000001.jpg --gap 5
```

**M3SVD, K=3**

```bash
python test.py --input datasets/M3SVD/test --sequence 0111_1716 --left 0000.png --gap 3
python metrics.py --input datasets/M3SVD/test --sequence 0111_1716 --left 0000.png --gap 3
```

Each pair of commands processes **one interval**, not the entire test set. In the HDO example, OFIM uses fused and IR frames 1 and 7 to reconstruct frames 2–6. The five PNGs and the metrics CSV are saved in `results/HDO/`. Output filenames preserve the original frame numbering, e.g., `a_K5_001_002.png` for three-digit inputs.

Use the same interval, crop and output settings for both commands. With an explicit `--output`, use a new or empty directory. Predictions are numbered from `0001.png` and scores are written to `metrics.csv` in that directory.

The CSV includes one row per frame and a final `mean` row for the interval. Metrics use the luminance predictions, not the optional previews in `color/`.

<table>
  <thead>
    <tr>
      <th width="17%" align="left">Group</th>
      <th width="34%" align="left">CSV columns</th>
      <th width="49%" align="left">References at each target time</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Recon&shy;struction</td>
      <td>PSNR, SSIM, D-PSNR, D-MAE</td>
      <td>Original fused frame. The dynamic mask comes from the two fused endpoints.</td>
    </tr>
    <tr>
      <td>Fusion quality</td>
      <td>VIF, Qabf, QY, QCB</td>
      <td>Aligned IR and visible frames</td>
    </tr>
  </tbody>
</table>

Lower D-MAE is better; higher is better for the other seven metrics. All three streams must have matching dimensions of at least 41 × 41 pixels after cropping.

## Train on M3SVD

The default configuration requires images of at least 256 × 256 pixels and at least one training sequence of 34 or more frames. Each gap K needs at least `3 * (K + 1) + 1` frames in a sequence. OFIM uses all eligible training sequences and does not reserve a validation split.

```bash
python train.py
```

The defaults are 40,000 updates, batch size 10, and K=1/3/5/10 sampled at 55/30/10/5%. The optional `python split.py` exports sampled intervals to `outputs/train/intervals.tsv`. Training samples them automatically.

Resume an interrupted run with `python train.py --resume` using the same configuration and data. For a new run, change `train.output`. The training state is saved as `last.pt`, and the final weights as `ofim.pt`. The bundled weights are not overwritten.

To evaluate the trained model on M3SVD:

```bash
python test.py --input datasets/M3SVD/test --sequence 0111_1716 --left 0000.png --gap 3 --checkpoint outputs/train/ofim.pt --output results/M3SVD/trained
python metrics.py --input datasets/M3SVD/test --sequence 0111_1716 --left 0000.png --gap 3 --output results/M3SVD/trained
```

## Missing frames without references

If the intermediate frames are genuinely missing, place four endpoint files in an `input/` folder: `fused_left.png`, `fused_right.png`, `infrared_left.png` and `infrared_right.png`. Set `inference.sequence` and `inference.left` to `null`, then run:

```bash
python test.py --input input --gap 5 --output results/gap
```

Inference does not need intermediate frames. **You cannot compute all eight metrics without the corresponding references.** If you have them separately, put the five target frames in each of `reference/fused/`, `reference/infrared/` and `reference/visible/`, numbered `0001.png` through `0005.png` in temporal order, without a sequence subfolder. Then run:

```bash
python metrics.py --input input --gap 5 --output results/gap --reference reference
```

</div>

## Citation

We would greatly appreciate it if you could consider citing our paper:

```bibtex
@misc{ofim,
  title  = {OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion},
  author = {Xinyang Deng and Zeyu Wang and Kedi Lyu},
  year   = {2026},
  url    = {https://arxiv.org/abs/2612.24024}
}
```

For questions, please contact [xinyang@dlnu.edu.cn](mailto:xinyang@dlnu.edu.cn).
