import numpy as np
import src.io_tum as io_tum
import src.io_colmap as io_colmap
import src.associate as associate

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