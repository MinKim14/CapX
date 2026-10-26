"""Hand geometry: MediaPipe landmarks -> per-bone relative rotations.

The model's joint channel is not the 21x3 landmark coordinates but the rotations
between consecutive bone segments of the thumb and index finger, as unit
quaternions (24 values per frame). Rotations are invariant to hand size and
position, which is what makes the representation transfer across wearers.

Self-contained: the two rotation conversions are implemented here rather than
pulled from an external library.
"""
import numpy as np
import torch

# MediaPipe hand landmark indices, wrist first.
FINGER_CHAIN = {
    "thumb": [0, 1, 2, 3, 4],
    "index": [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring": [0, 13, 14, 15, 16],
    "little": [0, 17, 18, 19, 20],
}
JOINT_FINGERS = ("thumb", "index")      # the two the model uses
JOINT_DIM = 24                          # 2 fingers x 3 joints x 4 quaternion


def rotation_matrix_from_vectors(vec1, vec2):
    """Rotation aligning vec1 onto vec2 (Rodrigues' formula)."""
    a = (vec1 / np.linalg.norm(vec1)).reshape(3)
    b = (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))


def get_relative_rotation(landmarks, fingers=None):
    """Per-finger stack of rotations between consecutive bone vectors.

    landmarks: (21, 3) array. Returns ``{finger: (3, 3, 3)}`` for the requested
    fingers, or for all five when ``fingers`` is None.
    """
    out = {}
    for finger in (fingers or FINGER_CHAIN):
        chain = FINGER_CHAIN[finger]
        vectors = [landmarks[chain[i]] - landmarks[chain[i - 1]]
                   for i in range(1, 5)]
        out[finger] = np.array([
            rotation_matrix_from_vectors(vectors[i - 1], vectors[i])
            for i in range(1, 4)
        ])
    return out


def rotation_matrix_to_axis_angle(r):
    """(..., 3, 3) rotation matrices -> (N, 3) axis-angle."""
    r = r.reshape(-1, 3, 3).to(torch.float64)
    trace = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
    cos = ((trace - 1) / 2).clamp(-1.0, 1.0)
    angle = torch.acos(cos)
    axis = torch.stack([r[:, 2, 1] - r[:, 1, 2],
                        r[:, 0, 2] - r[:, 2, 0],
                        r[:, 1, 0] - r[:, 0, 1]], dim=1)
    sin = torch.sin(angle).unsqueeze(1)
    small = sin.abs() < 1e-7
    axis = torch.where(small, torch.zeros_like(axis), axis / (2 * sin))
    return (axis * angle.unsqueeze(1)).float()


def axis_angle_to_quaternion(a):
    """(N, 3) axis-angle -> (N, 4) unit quaternion, w first."""
    a = a.reshape(-1, 3)
    angle = a.norm(dim=1, keepdim=True)
    axis = torch.where(angle > 1e-12, a / angle.clamp(min=1e-12),
                       torch.zeros_like(a))
    half = angle / 2
    return torch.cat([half.cos(), half.sin() * axis], dim=1)
