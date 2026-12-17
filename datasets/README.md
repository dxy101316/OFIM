# Using your own dataset

Run a third-party fusion method such as [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion) on aligned visible and infrared videos first. OFIM does not run the fusion method. Choose one of the two layouts below for each dataset.

## External-source layout

When `sources` specifies an external path for your dataset, keep **only the fused frames** in this directory. This is the default for M3SVD and HDO.

Create one folder per sequence. Replace `MyData` with any dataset name:

```text
datasets/
  MyData/
    train/fused/scene01/0001.png
    test/fused/scene02/0001.png
```

In [config.yaml](../config.yaml), add `MyData: ../sources/MyData` under `sources`. The key must match the folder name. Set `train.root` to `datasets/MyData/train` and `inference.input` to `datasets/MyData/test`. Do not append `fused/` to either path.

Keep the corresponding source frames outside the repository. With the example configuration, the source root is `../sources/MyData` relative to the repository root:

```text
../sources/MyData/
  train/infrared_Enhance/scene01/0001.png
  train/visible_Enhance/scene01/0001.png
  test/infrared_Enhance/scene02/0001.png
  test/visible_Enhance/scene02/0001.png
```

## Split-local layout

To read `infrared/` and `visible/` alongside `fused/`, set `sources: {}` in [config.yaml](../config.yaml). To use this layout for just one dataset, remove its entry under `sources` or set its value to `null`. An explicit external path takes precedence.

```text
datasets/MyData/
  train/fused/scene01/0001.png
  train/infrared/scene01/0001.png
  test/fused/scene02/0001.png
  test/infrared/scene02/0001.png
  test/visible/scene02/0001.png
```

Set `train.root` to `datasets/MyData/train` and `inference.input` to `datasets/MyData/test`. Use the same sequence, left frame and gap as in the [main example](../README.md#configure-ofim). Training does not read the original visible frames.

## Frame requirements

For either layout, repeat the example for every frame. All streams must have matching sequence names, zero-padded filenames, extensions and dimensions. Do not put an extra fusion-method folder between `fused/` and the sequence.

| Task | What the scripts need |
| --- | --- |
| Train | Matching fused and infrared file lists. The default K values require at least one sequence with 34 frames. |
| Interpolate a simulated gap | Keep the full fused file list. For K missing frames, supply at least K + 2 consecutive files starting with the left endpoint. Only the two fused and infrared endpoints are read for prediction. |
| Compute all eight metrics | Keep the fused, infrared and visible reference frames for every target time. Do not replace the references with predictions. |
| Interpolate a real gap | Use the [four endpoint files](../README.md#missing-frames-without-references) instead of a complete sequence. |

Use disjoint training and test sequences. You can skip the training split when using the bundled checkpoint. See the [configuration and commands](../README.md#configure-ofim) for a complete example.
