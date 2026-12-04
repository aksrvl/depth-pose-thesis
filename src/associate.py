import numpy as np

def time_match(ref_ts, query_ts, max_diff=0.02):
    ref_ts = np.array(ref_ts)
    query_indices = []
    ref_indices = []
    best_diffs = []
    for (index, query) in enumerate(query_ts):
        diffs = np.abs(ref_ts - query)
        best = np.argmin(diffs)
        if diffs[best] <= max_diff:
            query_indices.append(index)
            ref_indices.append(best)
            best_diffs.append(diffs[best])
    return np.array(ref_indices), np.array(query_indices), np.array(best_diffs)