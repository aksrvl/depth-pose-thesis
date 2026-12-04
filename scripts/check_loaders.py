import numpy as np
import src.io_tum as io_tum
import src.io_colmap as io_colmap
import src.associate as associate
import src.poses as poses
from scipy.spatial.transform import Rotation

timestamps, positions, quaternions = io_tum.load_groundtruth("data/raw/rgbd_dataset_freiburg1_xyz/groundtruth.txt")

print("Loaded ground truth data:")
print(f"Timestamp shape: {timestamps.shape}, Translation shape: {positions.shape}, Quaternion shape: {quaternions.shape}")

print("First timestamp:", timestamps[0])
print("First position:", positions[0])
print(np.linalg.norm(quaternions, axis=1).max())
print(np.linalg.norm(quaternions, axis=1).min())
print(np.all(np.diff(timestamps) > 0))


image_ids, colmap_positions, colmap_quaternions, camera_ids, image_timestamps = io_colmap.load_colmap_images("outputs/xyz_every5/text0/images.txt")

print("\nLoaded COLMAP image data:")
print(f"Image IDs shape: {image_ids.shape}, Position shape: {colmap_positions.shape}, Quaternion shape: {colmap_quaternions.shape}, Camera IDs shape: {camera_ids.shape}, Timestamps shape: {image_timestamps.shape}")
print("First timestamp:", image_timestamps[0])
print("First position:", colmap_positions[0])
print(np.linalg.norm(colmap_quaternions, axis=1).max())
print(np.linalg.norm(colmap_quaternions, axis=1).min())
print(np.all(np.diff(image_timestamps) > 0))

gt_idx, query_idx, diffs = associate.time_match(timestamps, image_timestamps, max_diff=0.02)
print("\nMatching COLMAP -> ground truth:")
print(f"Matched {len(query_idx)} of {len(image_timestamps)} frames")
print(f"Time diff: max = {diffs.max():.4f} s, mean = {diffs.mean():.4f} s")
print("All diffs within limit:", np.all(diffs <= 0.02))

gt_positions_matched = positions[gt_idx]
gt_quats_matched = quaternions[gt_idx]
print("Matched GT shapes:", gt_positions_matched.shape, gt_quats_matched.shape)

i = 0
print("First frame COLMAP ts:", image_timestamps[query_idx[i]])
print("Matched GT ts:        ", timestamps[gt_idx[i]])
print("Difference:           ", diffs[i])

q_wc = colmap_quaternions[query_idx]
t_wc = colmap_positions[query_idx]
C_colmap = poses.camera_centers(q_wc, t_wc)
C_gt = positions[gt_idx]

print("\nCamera centers:")
print("C_colmap shape:", C_colmap.shape, "C_gt shape:", C_gt.shape)

R_wc = Rotation.from_quat(q_wc).as_matrix()
print("R orthogonal:", np.allclose(R_wc @ R_wc.transpose(0, 2, 1), np.eye(3), atol=1e-6))
dets = np.linalg.det(R_wc)
print("det min/max:", dets.min(), dets.max())

residual = np.einsum('nij,nj->ni', R_wc, C_colmap) + t_wc
print("max |R*C + t|:", np.abs(residual).max())

step_colmap = np.linalg.norm(np.diff(C_colmap, axis=0), axis=1)
step_gt = np.linalg.norm(np.diff(C_gt, axis=0), axis=1)
print(f"COLMAP step: mean = {step_colmap.mean():.4f}, max = {step_colmap.max():.4f}")
print(f"GT step:     mean = {step_gt.mean():.4f}, max = {step_gt.max():.4f}")

path_colmap = step_colmap.sum()
path_gt = step_gt.sum()
print(f"Path length COLMAP = {path_colmap:.3f}, GT = {path_gt:.3f}, ratio = {path_colmap / path_gt:.3f}")

