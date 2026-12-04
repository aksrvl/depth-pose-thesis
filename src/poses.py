import numpy as np
from scipy.spatial.transform import Rotation

def camera_centers(q_wc, t_wc):
    R_wc = Rotation.from_quat(q_wc).as_matrix()
    R_cw = R_wc.transpose(0, 2, 1)
    C = -np.einsum('nij,nj->ni', R_cw, t_wc)
    return C