# Where to put your frames

This directory contains the folder structure only. Download [M3SVD](https://github.com/Linfeng-Tang/M3SVD) or the [aligned HDO pairs](https://github.com/xiehousheng/HDO). Before training or simulating missing frames, run a video fusion method such as [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion) on the aligned visible and infrared videos in each split. Put its output in `fused/`, not the original RGB frames.

| Task | Folder | What to add |
| --- | --- | --- |
| Train | [M3SVD/train/](M3SVD/train/) or [HDO/train/](HDO/train/) | Matching sequences under `fused/` and `infrared/` |
| Simulate a gap | [HDO/test/](HDO/test/) or [M3SVD/test/](M3SVD/test/) | Complete sequences under `fused/` and `infrared/`; add `visible/` for evaluation |
| Fill a real gap | [input/](input/) | Four files: `fused_left.png`, `fused_right.png`, `infrared_left.png`, `infrared_right.png` |

For example, create the same sequence folder under each modality and use matching, zero-padded frame names:

```text
datasets/M3SVD/train/fused/seq01/0001.png
datasets/M3SVD/train/infrared/seq01/0001.png

datasets/HDO/test/fused/seq04/0001.png
datasets/HDO/test/infrared/seq04/0001.png
datasets/HDO/test/visible/seq04/0001.png
```

Use only the splits you need. Keep training and test sequences separate. The `.gitkeep` files preserve the directories and are ignored by the data loader.

In [config.yaml](../config.yaml), set `train.root` and `inference.input` to the split directories, for example `datasets/M3SVD/train` and `datasets/HDO/test`. Set `inference.sequence` to your sequence name, `inference.left` to the left filename, and `inference.gap` to the number of missing frames. See the [project README](../README.md#configure-ofim) for commands.
