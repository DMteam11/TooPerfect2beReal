"""Landmark symmetry, image symmetry and facial-proportion distance."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from skimage.color import rgb2gray


GEOMETRY_FIELDS = ("shape_symmetry", "image_symmetry", "proportion_typicality")
PROPORTION_NAMES = (
    "eye_distance_over_jaw_width",
    "face_height_over_jaw_width",
    "nose_width_over_jaw_width",
    "mouth_width_over_jaw_width",
    "eye_to_mouth_over_face_height",
)
MIRROR_PAIRS = (
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22), (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
)
MIRROR_INDEX = np.arange(68)
for left, right in MIRROR_PAIRS:
    MIRROR_INDEX[left], MIRROR_INDEX[right] = right, left


def eye_centers(landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return landmarks[36:42].mean(axis=0), landmarks[42:48].mean(axis=0)


def facial_ratios(landmarks: np.ndarray) -> np.ndarray | None:
    left_eye, right_eye = eye_centers(landmarks)
    jaw_width = np.linalg.norm(landmarks[16] - landmarks[0])
    face_height = np.linalg.norm(landmarks[8] - landmarks[27])
    if min(jaw_width, face_height) < 1:
        return None
    return np.array([
        np.linalg.norm(right_eye - left_eye) / jaw_width,
        face_height / jaw_width,
        np.linalg.norm(landmarks[35] - landmarks[31]) / jaw_width,
        np.linalg.norm(landmarks[54] - landmarks[48]) / jaw_width,
        np.linalg.norm((left_eye + right_eye) / 2 - landmarks[48:60].mean(axis=0)) / face_height,
    ])


@dataclass
class ProportionReference:
    mean: np.ndarray
    factor: np.ndarray

    @classmethod
    def fit(cls, ratios: list[np.ndarray]) -> "ProportionReference":
        dimensions = len(PROPORTION_NAMES)
        if len(ratios) <= dimensions:
            raise ValueError(f"比例參考集至少需要 {dimensions + 1} 張有效真人影像")
        observations = np.asarray(ratios)
        covariance = np.cov(observations, rowvar=False)
        ridge = max(float(np.trace(covariance)) / dimensions, 1e-12) * 1e-6
        factor = np.linalg.cholesky(covariance + ridge * np.eye(dimensions))
        return cls(observations.mean(axis=0), factor)

    def distance(self, ratios: np.ndarray | None) -> float | None:
        if ratios is None:
            return None
        return float(np.linalg.norm(np.linalg.solve(self.factor, ratios - self.mean)))


def measure_geometry(
    rgb: np.ndarray,
    landmarks: np.ndarray | None,
    face: np.ndarray | None,
    reference: ProportionReference,
) -> dict[str, float | None]:
    values = dict.fromkeys(GEOMETRY_FIELDS)
    if landmarks is None:
        return values

    values["proportion_typicality"] = reference.distance(facial_ratios(landmarks))
    left_eye, right_eye = eye_centers(landmarks)
    center = (left_eye + right_eye) / 2
    eye_vector = right_eye - left_eye
    eye_distance = np.linalg.norm(eye_vector)
    if eye_distance < 1:
        return values
    horizontal = eye_vector / eye_distance

    mirrored_landmarks = landmarks - 2 * ((landmarks - center) @ horizontal)[:, None] * horizontal
    values["shape_symmetry"] = float(
        np.linalg.norm(mirrored_landmarks - landmarks[MIRROR_INDEX], axis=1).mean() / eye_distance
    )

    y, x = np.nonzero(face)
    points = np.column_stack((x, y))
    reflected = points - 2 * ((points - center) @ horizontal)[:, None] * horizontal
    coords = reflected[:, ::-1].T
    # Require the reflected position and its interpolation neighbors to be on the face.
    matched = map_coordinates(face.astype(float), coords, order=1, mode="constant") >= 1 - 1e-8
    if np.count_nonzero(matched) < 16:
        return values
    gray = rgb2gray(rgb)
    direct = gray[y[matched], x[matched]]
    flipped = map_coordinates(gray, coords[:, matched], order=1, mode="constant")
    direct = direct - direct.mean()
    flipped = flipped - flipped.mean()
    scale = np.linalg.norm(direct) * np.linalg.norm(flipped)
    if scale > 1e-12:
        values["image_symmetry"] = float(np.clip(np.dot(direct, flipped) / scale, -1, 1))
    return values
