"""Draw the 54 landmarks the pipeline extracts over one clip.

Runs the same extraction, normalization and resampling as `preprocess.py` on a
single video, then writes a three-panel PNG with the landmarks drawn over the
first, middle and last frame, and prints the tensor shape the pipeline produces
for that clip.

Usage:
    python src/demo_skeleton.py --video path/to/clip.mp4 --out skeleton.png

The two MediaPipe model files are downloaded into models/ on first run, the same
way the pipeline does it.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from preprocess import (
    CONFIG,
    FEATURE_DIM,
    N_COORDS,
    N_LANDMARKS,
    LandmarkExtractor,
    ensure_models,
    normalize_landmarks,
    resample_sequence,
)

# Pose points 0 and 1 are the shoulders; 2-5 are the elbows and wrists, and 6-11
# are the pinky, index and thumb of each hand. Only the arm chain is joined here:
# the three hand points of each side are drawn as dots, because joining them to
# the wrist crosses the hand skeleton drawn on top of them.
POSE_EDGES = (
    (0, 1),                                             # shoulder to shoulder
    (0, 2), (2, 4),                                     # left arm
    (1, 3), (3, 5),                                     # right arm
)

# Standard 21-point MediaPipe hand topology.
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

POSE_COLOUR = (255, 170, 60)      # BGR
LEFT_COLOUR = (90, 200, 90)
RIGHT_COLOUR = (70, 90, 235)


def read_frames(video: Path, indices):
    """Read the frames at the given indices, in order."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Error: could not open {video}")

    wanted = set(indices)
    frames = {}
    i = 0
    while wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frames[i] = frame
            wanted.discard(i)
        i += 1
    cap.release()
    return frames


def draw_landmarks(frame, landmarks: np.ndarray, radius: int = 3) -> np.ndarray:
    """Draw one frame's 54 landmarks. `landmarks` is a flat (162,) row of x, y, z
    in image coordinates, as the extractor returns them."""
    out = frame.copy()
    height, width = out.shape[:2]
    pts = landmarks.reshape(N_LANDMARKS, N_COORDS)[:, :2] * (width, height)

    pose, left, right = pts[:12], pts[12:33], pts[33:54]

    def visible(point) -> bool:
        # A landmark the detector missed is all zeros, which would otherwise be
        # drawn in the top-left corner.
        return bool(np.any(point != 0))

    def draw_chain(points, edges, colour):
        for a, b in edges:
            if visible(points[a]) and visible(points[b]):
                cv2.line(out, tuple(points[a].astype(int)), tuple(points[b].astype(int)), colour, 2, cv2.LINE_AA)
        for point in points:
            if visible(point):
                cv2.circle(out, tuple(point.astype(int)), radius, colour, -1, cv2.LINE_AA)

    for a, b in POSE_EDGES:
        if visible(pose[a]) and visible(pose[b]):
            cv2.line(out, tuple(pose[a].astype(int)), tuple(pose[b].astype(int)), POSE_COLOUR, 2, cv2.LINE_AA)
    for point in pose:
        if visible(point):
            cv2.circle(out, tuple(point.astype(int)), 2, POSE_COLOUR, -1, cv2.LINE_AA)

    draw_chain(left, HAND_EDGES, LEFT_COLOUR)
    draw_chain(right, HAND_EDGES, RIGHT_COLOUR)

    return out


def caption(frame, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Draw the 54 extracted landmarks over the first, middle and last frame of one clip.")
    parser.add_argument("--video", required=True, help="Path to one clip (.mp4, .mov, .avi)")
    parser.add_argument("--out", required=True, help="Where to write the PNG")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    video = Path(args.video)
    out_path = Path(args.out)
    if not video.exists():
        raise SystemExit(f"Error: no such video: {video}")

    ensure_models()
    extractor = LandmarkExtractor()
    try:
        raw = extractor.extract(str(video))
    finally:
        extractor.close()

    if raw is None or len(raw) == 0:
        raise SystemExit(f"Error: could not read any frame from {video}")

    normalized = normalize_landmarks(raw)
    tensor = resample_sequence(normalized)

    total = len(raw)
    picked = [0, total // 2, total - 1]
    frames = read_frames(video, picked)
    if len(frames) != len(picked):
        raise SystemExit(f"Error: only read {len(frames)} of the {len(picked)} frames wanted from {video}")

    panels = []
    for i in picked:
        label = f"frame {i + 1} / {total}"
        panels.append(caption(draw_landmarks(frames[i], raw[i]), label))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), np.hstack(panels)):
        raise SystemExit(f"Error: could not write {out_path}")

    frames_with_hands = int(np.any(raw[:, 36:] != 0, axis=1).sum())
    print(f"[Demo] clip              : {video}")
    print(f"[Demo] frames read       : {total} ({frames_with_hands} with a hand detected)")
    print(f"[Demo] landmarks per frame: {N_LANDMARKS} (12 pose + 21 left hand + 21 right hand)")
    print(f"[Demo] after normalize   : {normalized.shape} {normalized.dtype} "
          f"({FEATURE_DIM} features per frame)")
    print(f"[Demo] tensor for the model: {tensor.shape} {tensor.dtype} "
          f"({CONFIG['frames']} frames)")
    print(f"[Demo] wrote             : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
