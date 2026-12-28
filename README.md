<div align="center">

# GARD-GS

**Geometry-Guided Anchor-Regularized Distillation from Point Clouds to Gaussian Splatting**

Puyuan Zhang, Jianming Huang, Wenkai Ye, Wei Dong

[![Paper](https://img.shields.io/badge/arXiv-2608.05704-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.05704)
[![Project page](https://img.shields.io/badge/Project-page-2f6fc6)](https://patrick1159.github.io/gardGS-page/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-models-ffcc4d)](https://huggingface.co/advancer0159/GARD-GS)
[![Code license](https://img.shields.io/badge/code-Apache_2.0-4c9a6a)](LICENSE)

<img src="assets/readme/hero.webp" width="100%" alt="Flight over MatrixCity Aerial. A dividing line sweeps between the rendering of a GARD-GS model and the mesh extracted from it.">

</div>

GARD-GS converts a dense point cloud into a 3D Gaussian Splatting model without
training, simplifies it to 1% of its Gaussians, and recovers the appearance with
a single distillation, with or without captured images. The city above is one
37 MB model; the [project page](https://patrick1159.github.io/gardGS-page/) has an
interactive viewer for it.

[Installation](#installation) | [Quick start](#quick-start) | [Results](#results) | [Models](#models) | [Rendering](#rendering) | [Evaluation](#evaluation) | [Citation](#citation)

## What is available

- [x] Models of the main table: four scenes, each with and without captured images
- [x] Rendering: images, depth maps, videos
- [x] Evaluation: depth error, image quality, mesh F1
- [x] Evaluation of the official CityGaussianV2 checkpoints under the same protocol
- [ ] Conversion, simplification and distillation code
- [ ] View generation without camera poses
- [ ] Scripts for the other baselines

The full code will be released upon publication.

## Installation

Python 3.10 or later and an NVIDIA GPU with CUDA. Install
[PyTorch](https://pytorch.org/get-started/locally/) for your CUDA version first
(the paper uses 2.4.1 with CUDA 12.1), then:

```bash
git clone https://github.com/Patrick1159/GARD-GS-official.git
cd GARD-GS-official
pip install -e .
```

gsplat compiles its CUDA code on first use unless a
[prebuilt wheel](https://docs.gsplat.studio/main/) matches your PyTorch version.

## Quick start

Download the models and render an orbit video of the city above:

```bash
pip install -U huggingface_hub
hf download advancer0159/GARD-GS --include "*.ply" --local-dir models
python scripts/render.py --model models/matrixcity_aerial_w_images.ply --out renders/orbit --video
```

## Results

![Depth error of CityGaussianV2 and GARD-GS on MatrixCity Aerial](assets/readme/teaser.webp)

MatrixCity Aerial, 163 test views:

| Method | F1 ↑ | AbsRel ↓ | δ<sub>1.05</sub> ↑ | PSNR ↑ | Gaussians | Size |
|-|-|-|-|-|-|-|
| 3DGS | 0.291 | 0.4168 | 0.281 | 20.75 | 5.44M | 1.28 GB |
| CityGaussianV2 | 0.527 | 0.0438 | 0.706 | **27.43** | 3.83M | 567 MB |
| NanoGS | 0.617 | 0.0208 | 0.897 | 17.34 | 0.66M | 37 MB |
| LightGaussian† | 0.029 | 0.2265 | 0.173 | 18.45 | 0.66M | 45 MB |
| PUP 3D-GS† | 0.466 | 0.0539 | 0.646 | 25.02 | 0.66M | 45 MB |
| **GARD-GS**, without captured images | **0.777** | 0.0198 | 0.944 | 21.36 | 0.66M | 37 MB |
| **GARD-GS**, with captured images | 0.757 | **0.0098** | **0.968** | 25.28 | 0.66M | 37 MB |

† Scores the Gaussians in spatial tiles, since the released code cannot hold the
converted model in memory. The [paper](https://arxiv.org/abs/2608.05704) has the
results on GauU-Scene.

## Models

All eight models are on [Hugging Face](https://huggingface.co/advancer0159/GARD-GS).

| Scene | Gaussians | Size | Without captured images | With captured images |
|-|-|-|-|-|
| MatrixCity Aerial, Block_A | 661,757 | 37.1 MB | `matrixcity_aerial_wo_images.ply` | `matrixcity_aerial_w_images.ply` |
| GauU-Scene, Russian Building (SMBU) | 283,314 | 15.9 MB | `gauu_smbu_wo_images.ply` | `gauu_smbu_w_images.ply` |
| GauU-Scene, Residence (LFLS) | 985,477 | 55.2 MB | `gauu_lfls_wo_images.ply` | `gauu_lfls_w_images.ply` |
| GauU-Scene, Modern Building (CUHK_UPPER) | 942,189 | 52.8 MB | `gauu_cuhk_upper_wo_images.ply` | `gauu_cuhk_upper_w_images.ply` |

The files are standard 3DGS `.ply` files with spherical harmonics of degree 0,
in metres, and open in common 3DGS viewers.

## Rendering

The orbit video of the [quick start](#quick-start) needs only a model. Images and
depth maps at the cameras of a COLMAP text scene:

```bash
python scripts/render.py --model models/matrixcity_aerial_w_images.ply --scene data/matrixcity_aerial/test --out renders/test --depth
```

From Python:

```python
from gard.core.gaussian import Gaussian
from gard.datasets.scene import read_views

render = Gaussian.load("models/matrixcity_aerial_w_images.ply").render_fn()
out = render(read_views("data/matrixcity_aerial/test")[0].camera)
out["rgb"], out["depth"], out["alpha"]   # [H, W, 3], [H, W], [H, W]
```

## Evaluation

[docs/evaluation.md](docs/evaluation.md) covers data preparation, the commands
behind each number and the expected values.

## Citation

```bibtex
@article{gardgs2026,
  title   = {{GARD-GS}: Geometry-Guided Anchor-Regularized Distillation
             from Point Clouds to Gaussian Splatting},
  author  = {Zhang, Puyuan and Huang, Jianming and Ye, Wenkai and Dong, Wei},
  journal = {arXiv preprint arXiv:2608.05704},
  year    = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the work it builds on.

The model files are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): they may be
used, evaluated and redistributed for non-commercial purposes with attribution.
They are derived from MatrixCity and GauU-Scene, whose own terms also apply.

The datasets and the CityGaussianV2 checkpoints keep their own licenses.
