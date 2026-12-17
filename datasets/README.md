# M3SVD and HDO frame layout

Run a third-party fusion method on synchronized visible and infrared frames before using OFIM. Put each sequence directly under its modality folder. Do not add an extra method folder between `fused/` and the sequence.

| Split | Required folders under the split |
| --- | --- |
| `M3SVD/train/` | `fused/`, `infrared/` |
| `M3SVD/test/` | `fused/`, `infrared/`, `visible/` for all eight metrics |
| `HDO/test/` | `fused/`, `infrared/`, `visible/` for all eight metrics |

If you prepare a separate HDO training split, use `HDO/train/fused/` and `HDO/train/infrared/` and set `train.root` to `datasets/HDO/train`. Keep training and test sequences disjoint.

## Match the frames

Use one 8-bit image per time step, with the same sequence name, filename, extension and resolution in every stream. Files are sorted lexicographically, so use zero-padded names. PNG, JPG/JPEG, BMP and TIF/TIFF are supported.

```text
M3SVD/train/fused/0105_1613/0000.png
M3SVD/train/infrared/0105_1613/0000.png

M3SVD/test/fused/0111_1716/0000.png
M3SVD/test/infrared/0111_1716/0000.png
M3SVD/test/visible/0111_1716/0000.png

HDO/test/fused/a/000001.jpg
HDO/test/infrared/a/000001.jpg
HDO/test/visible/a/000001.jpg
```

- **Training:** the fused and infrared file lists must match. The default configuration needs at least one sequence of 34 frames. Visible frames are needed by the upstream fusion method, not by OFIM training.
- **Inference:** keep the complete fused sequence when simulating a gap. You need at least K + 2 consecutive frames starting at the left endpoint. OFIM reads only the two fused and infrared endpoints. For a real gap, use [four endpoint files](../README.md#missing-frames-without-references).
- **Evaluation:** retain the original fused, infrared and visible frames for every missing position. Do not replace reference frames with predictions.

Set `train.root` and `inference.input` to the corresponding split directories in [config.yaml](../config.yaml). See the [training, inference and evaluation commands](../README.md#configure-ofim).
