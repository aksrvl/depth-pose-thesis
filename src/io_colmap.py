import numpy as np

def load_colmap_images(path):
    with open(path, 'r') as f:
        image_ids = []
        t_wc = []
        q_wc = []
        camera_ids = []
        timestamps = []
        
        for line in f:
            if line.startswith("#"):
                continue

            if line.strip().endswith(".png"):
                parts = line.strip().split()
                image_id = int(parts[0])
                image_ids.append(image_id)
                qw, qx, qy, qz = map(float, parts[1:5])
                q_wc.append((qx, qy, qz, qw))
                tx, ty, tz = map(float, parts[5:8])
                t_wc.append((tx, ty, tz))
                camera_id = int(parts[8])
                camera_ids.append(camera_id)
                timestamp = float(parts[9].replace(".png", ""))
                timestamps.append(timestamp)

    image_ids = np.array(image_ids)
    t_wc = np.array(t_wc)
    q_wc = np.array(q_wc)
    camera_ids = np.array(camera_ids)
    timestamps = np.array(timestamps)

    order = np.argsort(timestamps)

    return (image_ids[order], t_wc[order], q_wc[order],
            camera_ids[order], timestamps[order])