import numpy as np
import src.io_tum as io_tum

timestamps, positions, quaternions = io_tum.load_groundtruth("data/raw/rgbd_dataset_freiburg1_xyz/groundtruth.txt")

print("Loaded ground truth data:")
print(f"Timestamp shape: {timestamps.shape}, Translation shape: {positions.shape}, Quaternion shape: {quaternions.shape}")

print("First timestamp:", timestamps[0])
print("First position:", positions[0])
print(np.linalg.norm(quaternions, axis=1).max())
print(np.linalg.norm(quaternions, axis=1).min())
print(np.all(np.diff(timestamps) > 0))