import numpy as np


def angle_3points(a: tuple, b: tuple, c: tuple) -> float:
    """Angle in degrees at point b between vectors b->a and b->c."""
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def angle_to_vertical(a: tuple, b: tuple) -> float:
    """Angle in degrees of vector a->b relative to vertical (downward)."""
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    vec = b - a
    vertical = np.array([0.0, 1.0])
    cos_angle = np.dot(vec, vertical) / (np.linalg.norm(vec) + 1e-9)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def horizontal_distance(a: tuple, b: tuple) -> float:
    """Horizontal pixel distance between two points."""
    return abs(float(a[0]) - float(b[0]))


def angular_velocity(angles: list[float], fps: float = 30.0) -> list[float]:
    """Rate of angle change in degrees/second between consecutive frames."""
    if len(angles) < 2:
        return [0.0] * len(angles)
    diffs = np.diff(angles) * fps
    return [float(diffs[0])] + list(diffs)


def smooth(values: list[float], window: int = 5) -> list[float]:
    """Moving average with edge padding."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return list(np.convolve(padded, kernel, mode="valid")[: len(values)])


def compute_angles(side_landmarks: dict, angle_definitions: dict) -> dict[str, float]:
    """
    Compute all angles defined in exercise config from side landmarks.

    side_landmarks: {joint_name: (x, y, z, visibility)}
    angle_definitions: from YAML angles section
    """
    JOINT_MAP = {
        "hip": "hip",
        "knee": "knee",
        "ankle": "ankle",
        "shoulder": "shoulder",
        "elbow": "elbow",
        "wrist": "wrist",
        "foot": "foot_index",
        "heel": "heel",
    }

    def get_pt(name: str):
        mapped = JOINT_MAP.get(name, name)
        lm = side_landmarks.get(mapped)
        if lm is None:
            raise KeyError(f"Landmark '{mapped}' not found")
        return lm[:2]

    results: dict[str, float] = {}

    for angle_name, defn in angle_definitions.items():
        try:
            angle_type = defn.get("type", "angle")

            if angle_type == "horizontal_distance":
                joints = defn["joints"]
                a = get_pt(joints[0])
                b = get_pt(joints[1])
                results[angle_name] = horizontal_distance(a, b)

            elif "vertical" in defn.get("joints", []):
                joints = defn["joints"]
                non_vertical = [j for j in joints if j != "vertical"]
                if len(non_vertical) == 2:
                    a = get_pt(non_vertical[0])
                    b = get_pt(non_vertical[1])
                    results[angle_name] = angle_to_vertical(a, b)
                else:
                    results[angle_name] = 0.0

            else:
                joints = defn["joints"]
                a = get_pt(joints[0])
                b = get_pt(joints[1])
                c = get_pt(joints[2])
                results[angle_name] = angle_3points(a, b, c)

        except (KeyError, IndexError):
            results[angle_name] = 0.0

    return results
