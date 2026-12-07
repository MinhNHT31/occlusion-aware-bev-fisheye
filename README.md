# Occlusion-Aware Bird's-Eye-View Semantic Segmentation for Surround-View Fisheye Cameras

**Ngo Van Tuan Anh, Nguyen Huu Thai Minh, Nguyen Tuan Hao, Vo Nguyen Hung Anh, Phan Duy Hung**
FPT University, Hanoi, Vietnam

Published at **HAIS 2026** (21st International Conference on Hybrid Artificial Intelligent Systems, Marbella, Spain).

[Paper (PDF)](https://drive.google.com/file/d/1oFRJ3A-4IVuma4l9BS2mOSdE_3JYBh-E/view?usp=drivesdk) · [Demo video](https://youtu.be/mtobtOk-yd0)

![Occlusion-aware labels on FB-SSEM: four fisheye cameras (top) and the original label, our label and the removed ghost objects in red (bottom)](assets/showcase.gif)

*Top: the four fisheye cameras; objects a camera sees are filled, objects hidden from it are outlined in red.
Bottom: the original FB-SSEM label, our occlusion-aware label, and the ghost objects it removes (red).
FB-SSEM `images12/train`, frames 12235–12353.*

This repository contains the **occlusion-aware label generation pipeline** from the paper. It regenerates the
bird's-eye-view (BEV) ground truth of the [FB-SSEM](https://github.com/volvo-cars/FB-SSEM-dataset) dataset so that
objects no surround-view fisheye camera can actually see are removed from the labels.

## Abstract

BEV semantic segmentation gives autonomous vehicles a unified top-down map for planning, and modern vehicles
increasingly rely on surround-view fisheye cameras for 360° coverage. Standard pipelines, however, ignore
line-of-sight occlusion: obstructed entities are still projected onto the BEV plane, producing geometrically
inconsistent "ghost objects" that destabilize training and conflate real observations with hallucinations.
We introduce a deterministic, occlusion-reasoning label generation pipeline. It handles fisheye distortion with
dense geometric sub-sampling of 3D bounding boxes, and filters obstructed structures with depth-ordered Boolean
occlusion accumulation and multi-camera visibility consensus. On FB-SSEM, training F2BEV on our visibility-aware
labels outperforms the baseline trained on the original labels.

## Method

Each BEV frame is lifted into 3D cuboids (BEV segmentation + depth → height map → oriented 2D boxes → cuboids).
Visibility is then decided per camera and merged across the four cameras:

| Step | What it does | Default |
|---|---|---|
| **1. Camera FOV filtering** | Project each cuboid's bottom face to the BEV grid; keep the object for a camera if enough footprint corners fall inside that camera's precomputed BEV FOV mask. The ego vehicle is always kept. | ≥ 2 of 4 corners, ego ID = 100 |
| **2. Dense edge sub-sampling** | Sample points along all 12 cuboid edges, project them with the MEI fisheye model, rasterize the convex hull of in-image points, and remove pixels covered by the ego car's body. | 200 points per edge |
| **3. Depth-ordered Boolean occlusion** | Sort objects near → far (norm of the cuboid centroid in camera coordinates). Visible pixels = object mask ∧ ¬(union of all nearer masks). The object is visible in that camera if visible / total area ≥ τ. | τ = 0.33 |
| **4. Multi-camera aggregation** | An object is kept if **any** camera sees it (logical OR over front / left / right / rear). Pixels of objects seen by no camera are set to 0 in the BEV label. | – |

All of this lives in [`src/utils/visibility.py`](src/utils/visibility.py) (`compute_visible_bev_and_flags`), which
is the single source of truth for visibility. `src/main.py` only prepares inputs and writes the result.

## Repository layout

```
src/
  main.py                 # batch label generation over the whole dataset
  utils/
    constants.py          # every default (BEV grid, tau, segments, ego id, camera names, mask paths)
    annotation.py         # BEV seg + depth -> instances -> 2D boxes -> 3D cuboids
    visibility.py         # FOV gate, fisheye masks, occlusion accumulation, aggregation
    projects.py           # MEI fisheye projection (cam2image)
    camera.py             # intrinsics / extrinsics loaders
    bbox2d.py, bbox3d.py  # oriented 2D boxes, cuboid corners, curved cuboid drawing
    viz3d.py              # optional Open3D viewer for the lifted cuboids
  validation/
    common.py             # shared frame loading and drawing for the tools below
    visibility_debug.py   # per-camera visibility for one frame (visible filled, occluded in red)
    visibility_video.py   # the same over a whole split, as mp4
    project_mei.py        # all cuboids projected into the four cameras, one frame
    make_video.py         # the same over a whole split, as mp4
    showcase.py           # cameras + original / ours / removed BEV, as mp4 and GIF
assets/showcase.gif       # the animation at the top of this README
tests/test_core.py        # unit + end-to-end tests (no dataset needed)
masks/
  forward_looking_camera_model/masks/{front,left,right,rear}.npy   # image-space camera / ego-car masks
  unity_data/bev_mask.npy                                          # BEV FOV masks (from F2BEV)
  computeNormalizedReferencePoints.py                              # regenerates unity_data/bev_mask.npy
data/                     # FB-SSEM calibration files, dataset licence, download script
```

## Installation

Tested with Python 3.8 on Linux.

```bash
git clone https://github.com/MinhNHT31/occlusion-aware-bev-fisheye.git
cd occlusion-aware-bev-fisheye
python -m venv .venv && source .venv/bin/activate   # or a conda env
pip install -r requirements.txt
pip install -r requirements-optional.txt   # optional: 3D viewer
```

`requirements.txt` is enough for label generation and for the visualization tools in `src/validation/`.
`requirements-optional.txt` adds Open3D for the optional 3D viewer (`python src/utils/viz3d.py --dataset-root FB-SSEM/images0/train --id 164 --vis`); label generation does not need it or a display. On headless machines the viewer needs `PYOPENGL_PLATFORM=osmesa` or Xvfb.
Regenerating the masks with `masks/computeNormalizedReferencePoints.py` needs `requirements-masks.txt` in a separate environment, because `opencv-contrib-python` conflicts with `opencv-python`.

## Dataset

Download FB-SSEM (requires `aria2c` and `unzip`):

```bash
bash data/fb-ssem.sh        # downloads into ./FB-SSEM
```

The FB-SSEM dataset is released under its own licence; see [`data/LICENSE.txt`](data/LICENSE.txt).
The pipeline expects this layout (calibration files at the dataset root):

```
FB-SSEM/
  camera_intrinsics.yml
  camera_positions_for_extrinsics.txt
  images0/ ... images19/
    train/ | val/ | test/
      rgb/{front,left,right,rear}/<id>.png
      seg/bev/<id>.png
      depth/<id>.png
      cameraconfig/<id>.txt          # optional, per-frame BEV camera height
```

## Generating occlusion-aware labels

```bash
python src/main.py \
  --dataset-root /path/to/FB-SSEM \
  --visible-ratio-thresh 0.33 \
  --num-workers 8
```

This processes every `seg/bev/<id>.png` in every `imagesX/{train,val,test}` folder and writes the filtered label to
`seg/bev_visible/<id>.png` next to it (same colour encoding as the original BEV label). Use `--skip-existing` to
resume an interrupted run.

At the end the script prints how many frames ended in each status. Frames whose depth map is missing, whose
visibility step failed, or that lack a camera image are listed by name and make the script exit with code 1. The
first two keep the original label unchanged so the output folder is always complete.

> **Note:** the default `--visible-ratio-thresh 0.33` matches the paper's τ.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset-root` | required | FB-SSEM root (holds the calibration files and `images*/`) |
| `--num-workers` | 10 | parallel worker processes |
| `--skip-existing` | off | skip frames that already have `seg/bev_visible/<id>.png` |
| `--visible-ratio-thresh` | 0.33 | τ, minimum visible-area ratio (paper value) |
| `--resolution` | 100/2400 | BEV metres per pixel |
| `--min-area` | 50 | minimum BEV instance area, in pixels |
| `--offset` | 33.0 | BEV grid offset used when lifting to 3D |
| `--yshift` | -0.377 | vertical shift applied to cuboids |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests need no dataset. They cover the geometry helpers, the occlusion decision on synthetic pinhole scenes
(an object hidden behind a larger one is removed, one beside it is kept, the ego vehicle is always kept), the
segmentation-to-cuboid chain, the shipped calibration files, and a full `src/main.py` run on a generated two-frame
dataset, including `--skip-existing` and the missing-depth fallback.

## Visualization

The tools in `src/validation/` take a **split folder** as `--dataset-root` (for example `FB-SSEM/images0/train`)
and read the calibration files from the FB-SSEM root two levels up. Their pipeline flags (`--min-area`,
`--offset`, `--yshift`, `--resolution`, `--segments`, `--visible-ratio-thresh`) have the same defaults as
`src/main.py`, so they show exactly what the label generator does. Single-frame tools open a window unless
you pass `--save`; video tools write an mp4 (`--max-frames N` renders only the first N frames).

```bash
# Per-camera visibility for one frame, written to a PNG (works without a display)
python src/validation/visibility_debug.py --dataset-root FB-SSEM/images0/train --id 164 --save renders/164_vis.png

# The same grid for every frame of a split
python src/validation/visibility_video.py --dataset-root FB-SSEM/images0/train --output videos/visibility.mp4

# All lifted cuboids projected into the four cameras, without visibility reasoning
python src/validation/project_mei.py --dataset-root FB-SSEM/images0/train --id 164 --save renders/164_proj.png
python src/validation/make_video.py --dataset-root FB-SSEM/images0/train --output videos/projection.mp4

# Showcase: four cameras + original / occlusion-aware / removed BEV (needs ffmpeg); this made assets/showcase.gif
python src/validation/showcase.py --dataset-root FB-SSEM/images12/train --start 12235 --num-frames 60 --step 2 \
  --output-mp4 videos/showcase.mp4 --output-gif assets/showcase.gif --gif-width 800 --gif-fps 5
```

In the visibility grid, each camera panel fills and labels the objects **that camera** sees (visible ratio at
least τ) in their class colour, and outlines objects that are inside its field of view but occluded in red.
The masks drawn are the exact image-space masks `utils/visibility.py` used for its decision. The ego car
(id 100) is not drawn. The bottom row shows the original BEV, the rear camera and the occlusion-aware BEV.

### Regenerating the BEV field-of-view masks

`masks/unity_data/bev_mask.npy` is committed. To regenerate it, first install the dependencies with
`pip install -r requirements-masks.txt`:

```bash
python masks/computeNormalizedReferencePoints.py                          # writes masks/unity_data/bev_mask.npy
python masks/computeNormalizedReferencePoints.py --with-reference-points  # also the 66 MB F2BEV reference points
```

The output is byte-identical to the committed file.

## Results

The labels were used to train [F2BEV](https://arxiv.org/abs/2303.03651) with identical hyper-parameters on the
standard FB-SSEM splits. "w Occ" = our occlusion-aware labels, "w/o Occ" = original FB-SSEM labels.

**Overall metrics**

| Model | Test labels | Train labels | mIoU | FwIoU | FwIoU (no ground) |
|---|---|---|---|---|---|
| F2BEV_Conv_ST (400×400) | w Occ | **w Occ** | **0.8559** | **0.9723** | **0.9077** |
| | w Occ | w/o Occ | 0.8335 | 0.9679 | 0.8961 |
| | w/o Occ | **w Occ** | **0.8215** | **0.9681** | **0.8968** |
| | w/o Occ | w/o Occ | 0.8201 | 0.9664 | 0.8913 |
| F2BEV_Attn_ST (50×50) | w Occ | **w Occ** | **0.7319** | **0.9439** | **0.7932** |
| | w Occ | w/o Occ | 0.7262 | 0.9415 | 0.7888 |
| | w/o Occ | **w Occ** | **0.7260** | **0.9393** | **0.7855** |
| | w/o Occ | w/o Occ | 0.7244 | 0.9388 | 0.7845 |

**Per-class mIoU, F2BEV_Conv_ST**

| Test labels | Train labels | Ground | EV charger | Non-drivable | Bus | Car |
|---|---|---|---|---|---|---|
| w Occ | **w Occ** | **0.9831** | **0.7198** | **0.7789** | **0.8864** | **0.9114** |
| w Occ | w/o Occ | 0.9805 | 0.6305 | 0.7653 | 0.8862 | 0.9050 |
| w/o Occ | **w Occ** | **0.9801** | **0.6410** | **0.7193** | **0.8636** | **0.9037** |
| w/o Occ | w/o Occ | 0.9794 | 0.6435 | 0.7140 | 0.8634 | 0.9003 |

Training on occlusion-aware labels helps even when evaluating on the original labels. The largest gains are on
classes that are often hidden: occlusion removes 27.95% of the EV charger label area and 8.76% of the
non-drivable area.

Demo video: <https://youtu.be/mtobtOk-yd0>

## Limitations

- The pipeline is evaluated on synthetic data (FB-SSEM) only.
- The precomputed BEV FOV masks show boundary artifacts behind the cameras, a limitation of the MEI model.

## Citation

If you use this code or the generated labels, please cite:

```bibtex
@inproceedings{anh2026occlusionaware,
  title     = {Occlusion-Aware Bird's-Eye-View Semantic Segmentation for Surround-View Fisheye Cameras},
  author    = {Ngo Van Tuan Anh and Nguyen Huu Thai Minh and Nguyen Tuan Hao and Vo Nguyen Hung Anh and Phan Duy Hung},
  booktitle = {Hybrid Artificial Intelligent Systems: 21st International Conference, HAIS 2026, Marbella, Spain, June 18--19, 2026, Proceedings},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026}
}
```

## Acknowledgements

- [FB-SSEM](https://github.com/volvo-cars/FB-SSEM-dataset) for the dataset, and [F2BEV](https://arxiv.org/abs/2303.03651)
  (Samani et al., IROS 2023) for the baseline model, the BEV FOV masks and the ego-car masks.
- C. Mei and P. Rives (ICRA 2007) for the unified omnidirectional camera model.

## License

The code in this repository is released under the [MIT License](LICENSE). The FB-SSEM dataset and its calibration
files in `data/` are subject to the dataset's own licence ([`data/LICENSE.txt`](data/LICENSE.txt)).
