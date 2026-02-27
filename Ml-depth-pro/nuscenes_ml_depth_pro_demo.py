import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion
from tabulate import tabulate

import depth_pro
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, DepthProConfig
from ultralytics import YOLO


@dataclass
class FrameMetrics:
    sample_token: str
    camera_token: str
    lidar_token: str
    valid_pixels: int
    mae_m: float
    rmse_m: float
    abs_rel: float


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_sample_tokens(nusc: NuScenes, camera: str, lidar: str, max_samples: int) -> List[str]:
    tokens: List[str] = []
    for scene in nusc.scene:
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            if camera in sample["data"] and lidar in sample["data"]:
                tokens.append(token)
            token = sample["next"]
            if max_samples > 0 and len(tokens) >= max_samples:
                return tokens
    return tokens


def lidar_to_camera_points(
    nusc: NuScenes,
    lidar_token: str,
    camera_token: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sd_lidar = nusc.get("sample_data", lidar_token)
    sd_cam = nusc.get("sample_data", camera_token)

    cs_lidar = nusc.get("calibrated_sensor", sd_lidar["calibrated_sensor_token"])
    pose_lidar = nusc.get("ego_pose", sd_lidar["ego_pose_token"])

    cs_cam = nusc.get("calibrated_sensor", sd_cam["calibrated_sensor_token"])
    pose_cam = nusc.get("ego_pose", sd_cam["ego_pose_token"])

    pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, sd_lidar["filename"]))

    pc.rotate(Quaternion(cs_lidar["rotation"]).rotation_matrix)
    pc.translate(np.array(cs_lidar["translation"]))

    pc.rotate(Quaternion(pose_lidar["rotation"]).rotation_matrix)
    pc.translate(np.array(pose_lidar["translation"]))

    pc.translate(-np.array(pose_cam["translation"]))
    pc.rotate(Quaternion(pose_cam["rotation"]).rotation_matrix.T)

    pc.translate(-np.array(cs_cam["translation"]))
    pc.rotate(Quaternion(cs_cam["rotation"]).rotation_matrix.T)

    points_cam = pc.points[:3, :]
    depths = points_cam[2, :]

    intrinsic = np.array(cs_cam["camera_intrinsic"], dtype=np.float32)
    points_img = view_points(points_cam, intrinsic, normalize=True)
    u = points_img[0, :]
    v = points_img[1, :]

    return points_cam, depths, u, v, intrinsic


def build_sparse_depth_map(
    image_h: int,
    image_w: int,
    depths: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    min_depth_m: float = 0.1,
) -> np.ndarray:
    sparse = np.zeros((image_h, image_w), dtype=np.float32)
    valid = (
        (depths > min_depth_m)
        & (u >= 0)
        & (u < image_w)
        & (v >= 0)
        & (v < image_h)
    )

    uu = np.floor(u[valid]).astype(np.int32)
    vv = np.floor(v[valid]).astype(np.int32)
    uu = np.clip(uu, 0, image_w - 1)
    vv = np.clip(vv, 0, image_h - 1)
    dd = depths[valid].astype(np.float32)

    for x, y, d in zip(uu, vv, dd):
        existing = sparse[y, x]
        if existing == 0.0 or d < existing:
            sparse[y, x] = d

    return sparse


def infer_metric_depth(
    model,
    transform,
    image_bgr: np.ndarray,
    f_px: Optional[float],
) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_tensor = transform(image_rgb)
    f_px_tensor = None
    if f_px is not None:
        f_px_tensor = torch.tensor(float(f_px), device=image_tensor.device, dtype=image_tensor.dtype)
    pred = model.infer(image_tensor, f_px=f_px_tensor)
    depth = pred["depth"].detach().float().cpu().numpy()
    return depth.astype(np.float32)


def compute_metrics(pred_metric: np.ndarray, gt_sparse_m: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    valid = (gt_sparse_m > 0.0) & np.isfinite(pred_metric) & (pred_metric > 0.0)
    pred = pred_metric[valid]
    gt = gt_sparse_m[valid]

    if pred.size == 0:
        return {"valid_pixels": 0, "mae_m": np.nan, "rmse_m": np.nan, "abs_rel": np.nan}, valid

    abs_err = np.abs(pred - gt)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))
    abs_rel = float(np.mean(abs_err / np.clip(gt, 1e-6, None)))
    return {"valid_pixels": int(pred.size), "mae_m": mae, "rmse_m": rmse, "abs_rel": abs_rel}, valid


def colorize_depth(depth_map: np.ndarray) -> np.ndarray:
    d = depth_map.copy()
    valid = np.isfinite(d)
    if not np.any(valid):
        return np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)

    dmin = np.percentile(d[valid], 2)
    dmax = np.percentile(d[valid], 98)
    if dmax <= dmin:
        dmax = dmin + 1e-6

    d_norm = np.clip((d - dmin) / (dmax - dmin), 0.0, 1.0)
    cmap = matplotlib.colormaps.get_cmap("Spectral")
    colored = (cmap((d_norm * 255).astype(np.uint8))[:, :, :3] * 255).astype(np.uint8)
    return colored[:, :, ::-1]


def overlay_lidar_points(image_bgr: np.ndarray, sparse_depth_m: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    ys, xs = np.where(sparse_depth_m > 0)
    if ys.size == 0:
        return out

    depths = sparse_depth_m[ys, xs]
    dmin = np.percentile(depths, 5)
    dmax = np.percentile(depths, 95)
    if dmax <= dmin:
        dmax = dmin + 1e-6

    for x, y, d in zip(xs, ys, depths):
        t = float(np.clip((d - dmin) / (dmax - dmin), 0.0, 1.0))
        color = (int(255 * (1.0 - t)), int(255 * t), 255)
        cv2.circle(out, (int(x), int(y)), 1, color, -1)

    return out


def evaluate_boxes(
    pred_metric: np.ndarray,
    gt_sparse_m: np.ndarray,
    image_bgr: np.ndarray,
    draw_image_bgr: np.ndarray,
    yolo_model,
    conf_threshold: float,
    frame_idx: int,
    sample_token: str,
) -> List[Dict[str, float]]:
    records: List[Dict[str, float]] = []
    results = yolo_model(image_bgr, verbose=False)
    if len(results) == 0:
        return records

    result = results[0]
    if result.boxes is None:
        return records

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy()
    names = result.names if hasattr(result, "names") else {}

    h, w = pred_metric.shape

    for box, conf, cls_id in zip(boxes, confs, clss):
        if float(conf) < conf_threshold:
            continue

        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        pred_roi = pred_metric[y1:y2, x1:x2]
        gt_roi = gt_sparse_m[y1:y2, x1:x2]

        pred_valid = pred_roi[np.isfinite(pred_roi) & (pred_roi > 0)]
        gt_valid = gt_roi[gt_roi > 0]
        if pred_valid.size == 0 or gt_valid.size == 0:
            continue

        pred_min = float(np.min(pred_valid))
        gt_min = float(np.min(gt_valid))
        abs_err = abs(pred_min - gt_min)
        abs_rel = abs_err / max(gt_min, 1e-6)

        class_name = names.get(int(cls_id), str(int(cls_id))) if isinstance(names, dict) else str(int(cls_id))

        cv2.rectangle(draw_image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_name} p:{pred_min:.1f}m gt:{gt_min:.1f}m"
        y_label = max(20, y1 - 8)
        cv2.putText(
            draw_image_bgr,
            label,
            (x1, y_label),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        records.append(
            {
                "frame_idx": int(frame_idx),
                "sample_token": sample_token,
                "class_id": int(cls_id),
                "class_name": class_name,
                "conf": float(conf),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "pred_min_m": pred_min,
                "gt_min_m": gt_min,
                "abs_err_m": abs_err,
                "abs_rel": float(abs_rel),
            }
        )

    return records


def save_composite_output(
    outdir: str,
    idx: int,
    lidar_overlay: np.ndarray,
    pred_metric: np.ndarray,
    metrics: Dict[str, float],
) -> None:
    os.makedirs(outdir, exist_ok=True)

    depth_vis = colorize_depth(pred_metric)
    composite = cv2.hconcat([lidar_overlay, depth_vis])

    table_lines = [
        "Frame Metrics (Depth Pro)",
        "Scale: 1.0000 (metric)",
        f"Valid px: {int(metrics['valid_pixels'])}",
        f"MAE (m): {metrics['mae_m']:.4f}",
        f"RMSE (m): {metrics['rmse_m']:.4f}",
        f"AbsRel: {metrics['abs_rel']:.4f}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    line_h = 24
    padding = 12

    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in table_lines]
    box_w = max(w for w, _ in text_sizes) + padding * 2
    box_h = line_h * len(table_lines) + padding

    x2 = composite.shape[1] - 20
    y1 = 20
    x1 = max(0, x2 - box_w)
    y2 = min(composite.shape[0], y1 + box_h)

    overlay = composite.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, composite, 0.25, 0, composite)
    cv2.rectangle(composite, (x1, y1), (x2, y2), (255, 255, 255), 1)

    for i, line in enumerate(table_lines):
        y_text = y1 + padding + (i + 1) * line_h - 8
        cv2.putText(composite, line, (x1 + padding, y_text), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    output_path = os.path.join(outdir, f"{idx:04d}_composite.png")
    cv2.imwrite(output_path, composite)


def main() -> None:
    parser = argparse.ArgumentParser("nuScenes mini depth-pro + YOLO + LiDAR demo")
    parser.add_argument("--dataroot", type=str, required=True)
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--camera", type=str, default="CAM_BACK")
    parser.add_argument("--lidar", type=str, default="LIDAR_TOP")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/depth_pro.pt")
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--outdir", type=str, default="nuscenes_ml_depth_pro_outputs")
    parser.add_argument("--use-yolo", action="store_true")
    parser.add_argument("--yolo-weights", type=str, default="../weights/yolo26s.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Depth Pro checkpoint not found: {args.checkpoint}")

    device = get_device()
    precision = torch.half if device.type in {"cuda", "mps"} else torch.float32
    model, transform = depth_pro.create_model_and_transforms(
        config=DepthProConfig(
            patch_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.patch_encoder_preset,
            image_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.image_encoder_preset,
            checkpoint_uri=args.checkpoint,
            decoder_features=DEFAULT_MONODEPTH_CONFIG_DICT.decoder_features,
            use_fov_head=DEFAULT_MONODEPTH_CONFIG_DICT.use_fov_head,
            fov_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.fov_encoder_preset,
        ),
        device=device,
        precision=precision,
    )
    model.eval()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)
    sample_tokens = load_sample_tokens(nusc, args.camera, args.lidar, args.max_samples)
    if len(sample_tokens) == 0:
        raise RuntimeError(f"No samples found containing {args.camera} and {args.lidar}.")

    yolo_model = YOLO(args.yolo_weights) if args.use_yolo else None

    frame_metrics: List[FrameMetrics] = []
    box_records: List[Dict[str, float]] = []

    all_pred: List[np.ndarray] = []
    all_gt: List[np.ndarray] = []

    frame_outdir = os.path.join(args.outdir, "frames")
    os.makedirs(frame_outdir, exist_ok=True)

    for idx, sample_token in enumerate(sample_tokens):
        sample = nusc.get("sample", sample_token)
        cam_token = sample["data"][args.camera]
        lidar_token = sample["data"][args.lidar]

        sd_cam = nusc.get("sample_data", cam_token)
        image_path = os.path.join(nusc.dataroot, sd_cam["filename"])
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            continue

        _, depths, u, v, intrinsic = lidar_to_camera_points(nusc, lidar_token, cam_token)

        h, w = image_bgr.shape[:2]
        sparse_depth = build_sparse_depth_map(h, w, depths, u, v)

        fx = float(intrinsic[0, 0]) if intrinsic.shape == (3, 3) else None
        pred_metric = infer_metric_depth(model, transform, image_bgr, fx)

        metrics, valid_mask = compute_metrics(pred_metric, sparse_depth)
        frame_metrics.append(
            FrameMetrics(
                sample_token=sample_token,
                camera_token=cam_token,
                lidar_token=lidar_token,
                valid_pixels=metrics["valid_pixels"],
                mae_m=metrics["mae_m"],
                rmse_m=metrics["rmse_m"],
                abs_rel=metrics["abs_rel"],
            )
        )

        if metrics["valid_pixels"] > 0:
            all_pred.append(pred_metric[valid_mask])
            all_gt.append(sparse_depth[valid_mask])

        lidar_overlay_vis = overlay_lidar_points(image_bgr, sparse_depth)
        if yolo_model is not None:
            box_records.extend(
                evaluate_boxes(
                    pred_metric,
                    sparse_depth,
                    image_bgr,
                    lidar_overlay_vis,
                    yolo_model,
                    args.yolo_conf,
                    idx,
                    sample_token,
                )
            )

        save_composite_output(frame_outdir, idx, lidar_overlay_vis, pred_metric, metrics)

    os.makedirs(args.outdir, exist_ok=True)

    per_frame_df = pd.DataFrame([fm.__dict__ for fm in frame_metrics])
    per_frame_df.to_csv(os.path.join(args.outdir, "per_frame_metrics.csv"), index=False)

    if len(all_pred) > 0:
        pred_all = np.concatenate(all_pred)
        gt_all = np.concatenate(all_gt)
        valid = np.isfinite(pred_all) & np.isfinite(gt_all) & (gt_all > 0)

        pred_all = pred_all[valid]
        gt_all = gt_all[valid]

        abs_err = np.abs(pred_all - gt_all)
        summary = {
            "num_frames": int(len(frame_metrics)),
            "valid_pixels": int(pred_all.size),
            "mae_m": float(np.mean(abs_err)),
            "rmse_m": float(np.sqrt(np.mean((pred_all - gt_all) ** 2))),
            "abs_rel": float(np.mean(abs_err / np.clip(gt_all, 1e-6, None))),
        }
    else:
        summary = {
            "num_frames": int(len(frame_metrics)),
            "valid_pixels": 0,
            "mae_m": np.nan,
            "rmse_m": np.nan,
            "abs_rel": np.nan,
        }

    with open(os.path.join(args.outdir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_table = tabulate(
        [[summary["num_frames"], summary["valid_pixels"], summary["mae_m"], summary["rmse_m"], summary["abs_rel"]]],
        headers=["num_frames", "valid_pixels", "mae_m", "rmse_m", "abs_rel"],
        tablefmt="github",
        floatfmt=".4f",
    )
    with open(os.path.join(args.outdir, "summary_table.txt"), "w", encoding="utf-8") as f:
        f.write(summary_table + "\n")

    print("\n=== Aggregate Metrics ===")
    print(summary_table)

    if len(box_records) > 0:
        box_df = pd.DataFrame(box_records)
        box_df.to_csv(os.path.join(args.outdir, "obstacle_box_metrics.csv"), index=False)

        abs_err = box_df["abs_err_m"].to_numpy()
        gt_min = box_df["gt_min_m"].to_numpy()
        box_summary = {
            "num_boxes": int(len(box_df)),
            "mae_min_depth_m": float(np.mean(abs_err)),
            "rmse_min_depth_m": float(np.sqrt(np.mean(abs_err**2))),
            "abs_rel_min_depth": float(np.mean(abs_err / np.clip(gt_min, 1e-6, None))),
        }
        with open(os.path.join(args.outdir, "obstacle_box_summary.json"), "w", encoding="utf-8") as f:
            json.dump(box_summary, f, indent=2)


if __name__ == "__main__":
    main()
