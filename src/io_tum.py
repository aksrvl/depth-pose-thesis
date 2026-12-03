import numpy as np

def load_groundtruth(path):
    timestamps = []
    positions = []
    quaternions = []
    with open(path, 'r') as f:
        for line in f:
            if line.startswith("#") or line.isspace():
                continue
            parts = line.strip().split()
            timestamp = float(parts[0])
            timestamps.append(timestamp)
            tx, ty, tz = map(float, parts[1:4])
            positions.append([tx, ty, tz])
            qx, qy, qz, qw = map(float, parts[4:8])
            quaternions.append([qx, qy, qz, qw])
    return np.array(timestamps), np.array(positions), np.array(quaternions)
        