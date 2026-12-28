# Evaluation

Run every command from the repository root. The examples use the model with
captured images on MatrixCity Aerial and Russian Building (SMBU); the other
models work the same way.

## 1. Data

### MatrixCity Aerial, Block_A

Download from [MatrixCity](https://city-super.github.io/matrixcity/):

- `small_city/aerial`: images of the train and test splits, and `pose/block_A`
- `small_city_depth/aerial/test`: depth maps of the test split
- `small_city_pointcloud/point_cloud_ds20/aerial/Block_A.ply`: point cloud, used
  as ground truth for the mesh

```bash
python scripts/data/prepare_matrixcity_aerial.py \
    --poses small_city/aerial/pose/block_A \
    --images small_city/aerial \
    --depth small_city_depth/aerial/test \
    --out data/matrixcity_aerial
```

This writes 1,063 training views and 163 test views.

### GauU-Scene

Download SMBU, LFLS and CUHK_UPPER from
[GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/). Each scene needs
`colmap_metrics/` (images and COLMAP model) and `LiDAR.ply`.

```bash
python scripts/data/prepare_gauu_scene.py \
    --colmap GauU_Scene/SMBU/colmap_metrics \
    --lidar GauU_Scene/SMBU/LiDAR.ply \
    --out data/gauu_smbu
```

The script holds out a random 10% of the images with a fixed seed and projects
the LiDAR point cloud into them as ground-truth depth. This runs on the CPU and
takes from a quarter of an hour to over an hour per scene.

## 2. Depth error and image quality

```bash
python scripts/eval_depth.py \
    --model models/matrixcity_aerial_w_images.ply \
    --scene data/matrixcity_aerial/test \
    --out results/matrixcity_aerial_w_images.json
```

- *Expected depth* is the opacity-weighted mean depth along a ray, *median
  depth* the depth where the accumulated opacity reaches half of its final value.
- Every pixel with ground truth counts. A hole in the rendering counts as an
  error. Prediction and ground truth are clipped to 500 m.
- Scene means weight every view equally.
- On GauU-Scene the paper reports PSNR without the sky (`psnr_no_sky`), that is,
  over the pixels with LiDAR depth. SSIM and LPIPS include the sky.

## 3. Mesh F1

```bash
python scripts/extract_mesh.py \
    --model models/matrixcity_aerial_w_images.ply \
    --scene data/matrixcity_aerial/train \
    --out results/matrixcity_aerial_mesh.ply

python scripts/eval_mesh.py \
    --mesh results/matrixcity_aerial_mesh.ply \
    --gt small_city_pointcloud/point_cloud_ds20/aerial/Block_A.ply --gt-scale 100 \
    --crop assets/crop_volumes/matrixcity_aerial.json \
    --out results/matrixcity_aerial_f1.json
```

GauU-Scene is fused at half resolution and its point cloud is in metres:

```bash
python scripts/extract_mesh.py \
    --model models/gauu_smbu_w_images.ply \
    --scene data/gauu_smbu/train --scale 0.5 \
    --out results/gauu_smbu_mesh.ply

python scripts/eval_mesh.py \
    --mesh results/gauu_smbu_mesh.ply \
    --gt GauU_Scene/SMBU/LiDAR.ply \
    --crop assets/crop_volumes/gauu_smbu.json \
    --out results/gauu_smbu_f1.json
```

The median depth of all training views is fused in a TSDF volume (voxel 1 m,
truncation 4 m, depth up to 500 m, opacity of at least 0.5), and the 50 largest
components are kept. The mesh is aligned to the ground truth with ICP and scored
inside a fixed crop volume, with a threshold of 1.5 times the point spacing of
the ground truth.

Use Open3D 0.18. Version 0.20 cannot fuse surfaces far from the camera; the
script checks this at the start.

For another scene, `scripts/data/make_crop_volume.py` builds a crop volume.

## 4. CityGaussianV2

The official [checkpoints](https://huggingface.co/TeslaYang123/CityGaussianV2)
run through the same scripts. Add `--model-type citygaussianv2` and the
transform from the checkpoint frame into the metric frame of the data:

```bash
python scripts/eval_depth.py \
    --model "CityGaussianV2/MatrixCity_Aerial/checkpoints/epoch=6-step=30000.ckpt" \
    --model-type citygaussianv2 \
    --transform assets/citygaussianv2/matrixcity_aerial.json \
    --scene data/matrixcity_aerial/test \
    --out results/citygaussianv2_aerial.json
```

`extract_mesh.py` takes the same two options. The transform of MatrixCity is the
unit change from 100 m to metres. Those of GauU-Scene come from registering the
checkpoints to the LiDAR point clouds.

## 5. Expected values

The `.json` files of `eval_depth.py` and `eval_mesh.py` should match these
numbers up to the last digit shown. AbsRel and d<1.05 are given for the expected
depth, with the AbsRel of the median depth beside them. PSNR on GauU-Scene is
`psnr_no_sky`.

| Model | AbsRel | d<1.05 | AbsRel (median) | PSNR | SSIM | LPIPS | F1 |
|-|-|-|-|-|-|-|-|
| `matrixcity_aerial_wo_images` | 0.0198 | 0.944 | 0.0147 | 21.36 | 0.566 | 0.578 | 0.777 |
| `matrixcity_aerial_w_images` | 0.0098 | 0.968 | 0.0060 | 25.28 | 0.724 | 0.470 | 0.757 |
| `gauu_smbu_wo_images` | 0.0193 | 0.903 | 0.0191 | 15.75 | 0.343 | 0.862 | 0.480 |
| `gauu_smbu_w_images` | 0.0266 | 0.866 | 0.0247 | 20.53 | 0.506 | 0.739 | 0.353 |
| `gauu_lfls_wo_images` | 0.0331 | 0.814 | 0.0334 | 15.30 | 0.322 | 0.906 | 0.430 |
| `gauu_lfls_w_images` | 0.0420 | 0.767 | 0.0413 | 18.65 | 0.413 | 0.828 | 0.384 |
| `gauu_cuhk_upper_wo_images` | 0.0271 | 0.868 | 0.0272 | 16.67 | 0.407 | 0.872 | 0.476 |
| `gauu_cuhk_upper_w_images` | 0.0354 | 0.825 | 0.0345 | 20.65 | 0.503 | 0.763 | 0.413 |
