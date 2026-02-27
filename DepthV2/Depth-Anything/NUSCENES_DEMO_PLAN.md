# Monocular Depth vs LiDAR Ground Truth Demo (nuScenes mini)

## Scope and Intent

This is an engineering demonstration, not thesis-level or regulatory validation.

- Dataset: `nuScenes v1.0-mini`
- Camera: `CAM_BACK`
- LiDAR: `LIDAR_TOP`
- Monocular model: `Depth Anything V2` (no fine-tuning)
- Ground truth: sparse LiDAR depth projected into image plane

This demo explicitly requires scale alignment because Depth Anything V2 outputs relative depth by default.

---

## Required Libraries

- `torch`, `torchvision`
- `opencv-python`
- `numpy`, `scipy`, `pandas`
- `matplotlib`
- `nuscenes-devkit`, `pyquaternion`
- `tabulate`, `tqdm`
- Optional obstacle evaluation: `ultralytics`

---

## 1) Data Extraction and Geometry

For each selected sample token containing both `CAM_BACK` and `LIDAR_TOP`:

1. Load camera image `I(u,v)`.
2. Load LiDAR point cloud `P_L`.
3. Read calibrations and ego poses from nuScenes metadata.
4. Apply transform chain:

\[
P_C = T_{C \leftarrow E_c} \; T_{E_c \leftarrow G} \; T_{G \leftarrow E_l} \; T_{E_l \leftarrow L} \; P_L
\]

Where:
- \(L\): LiDAR sensor frame
- \(E_l\): ego frame at LiDAR timestamp
- \(G\): global frame
- \(E_c\): ego frame at camera timestamp
- \(C\): camera frame

Projection to image plane with camera intrinsic matrix \(K\):

\[
\tilde{p} = K \,[X_C, Y_C, Z_C]^T, \quad
u = \tilde{p}_x / \tilde{p}_z, \quad
v = \tilde{p}_y / \tilde{p}_z
\]

Depth ground truth at valid projected pixels is:

\[
D_{gt}(u,v) = Z_C \; (>0)
\]

Sparse depth map is built by assigning projected LiDAR depth to integer pixel coordinates; if multiple points map to one pixel, keep the minimum depth.

---

## 2) Depth Estimation (Depth Anything V2)

For each RGB frame:

- Run `DepthAnythingV2.infer_image(image_bgr, input_size)`.
- Resize to original camera resolution if needed.
- Treat output as **relative depth** unless a metric model/head is explicitly used.

Result: dense relative depth map \(D_{rel}(u,v)\).

---

## 3) Scale Alignment (Median Scaling)

Because predictions are relative, align scale using valid LiDAR-overlap pixels \(\Omega\):

\[
\Omega = \{(u,v) \mid D_{gt}(u,v) > 0 \;\land\; D_{rel}(u,v) > 0\}
\]

\[
s = \frac{\operatorname{median}_{(u,v)\in\Omega} D_{gt}(u,v)}{\operatorname{median}_{(u,v)\in\Omega} D_{rel}(u,v)}
\]

\[
D_{pred}(u,v) = s \cdot D_{rel}(u,v)
\]

Assumption: a single global scale factor per frame is adequate for converting relative depth to metric scale at evaluated pixels.

---

## 4) Evaluation Metrics (Only at Valid LiDAR Pixels)

Compute over \(\Omega\) only:

\[
\text{MAE} = \frac{1}{|\Omega|}\sum_{(u,v)\in\Omega} |D_{pred}(u,v)-D_{gt}(u,v)|
\]

\[
\text{RMSE} = \sqrt{\frac{1}{|\Omega|}\sum_{(u,v)\in\Omega} (D_{pred}(u,v)-D_{gt}(u,v))^2}
\]

\[
\text{AbsRel} = \frac{1}{|\Omega|}\sum_{(u,v)\in\Omega} \frac{|D_{pred}(u,v)-D_{gt}(u,v)|}{D_{gt}(u,v)}
\]

Also report:

- number of valid evaluation pixels: \(|\Omega|\)

### Sparse LiDAR limitation

LiDAR projection is sparse and non-uniform across the image, so metrics describe performance only on sampled pixels, not full dense image quality.

---

## 5) Optional Obstacle-Based Evaluation (YOLO)

For each detection box \(B\):

- Predicted obstacle distance: \(\min_{(u,v)\in B} D_{pred}(u,v)\)
- LiDAR obstacle distance: \(\min_{(u,v)\in B \cap \Omega} D_{gt}(u,v)\)

Why minimum depth matters for collision avoidance:

- Risk is driven by the closest point on an obstacle.
- Mean depth can hide nearby protrusions by averaging with farther pixels.

---

## 6) Demo Outputs

The script `nuscenes_depth_demo.py` writes:

- `frames/*_composite.png` (left: LiDAR-projected RGB, right: depth map, top-right: per-frame metrics)
- `per_frame_metrics.csv`
- `summary_metrics.json`
- `summary_table.txt`
- Optional: `obstacle_box_metrics.csv`, `obstacle_box_summary.json` (YOLO boxes with nearest predicted-vs-LiDAR distance)

---

## Key Assumptions and Constraints (Explicit)

- Demonstration only; no automotive compliance claims.
- No custom data collection.
- No model fine-tuning.
- Dataset is not parking-specific.
- Absolute metric depth needs explicit scale alignment for relative-depth models.
- LiDAR-based GT is sparse after projection.

---

## Run Command

From `depthV2/Depth-Anything`:

```bash
../.venv/bin/python nuscenes_depth_demo.py \
  --dataroot /home/opina/Main/RVC/NUsCENES_DATASET \
  --version v1.0-mini \
  --camera CAM_BACK \
  --lidar LIDAR_TOP \
  --encoder vitl \
  --checkpoint checkpoints/depth_anything_v2_vitl.pth \
  --max-samples 30 \
  --outdir nuscenes_demo_outputs
```

Optional obstacle evaluation:

```bash
../.venv/bin/python nuscenes_depth_demo.py \
  --dataroot /home/opina/Main/RVC/NUsCENES_DATASET \
  --version v1.0-mini \
  --use-yolo \
  --yolo-weights ../../weights/yolo26s.pt
```
