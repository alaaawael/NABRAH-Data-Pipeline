"""ASL Citizen preprocessing: videos and split CSVs in, (3, 64, 115) chunks out.

Reads ASL Citizen's own train/val/test CSVs, extracts MediaPipe Holistic landmarks
per frame (33 pose + 21 left hand + 21 right hand + 40 lip), centres on the nose,
scales by shoulder width and writes (C, T, V) arrays in .npz chunks per split.

Usage:
    python preprocess_asl.py --dataset-root /path/to/ASL_Citizen --output-dir processed_chunks

Needs the legacy MediaPipe Solutions API, which current releases removed; install
from requirements-asl.txt rather than the Arabic script's requirements.txt.
"""

import os
import json
import gc
import argparse
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

# ===========================
# CONFIGURATION
# ===========================

CONFIG = {
    "dataset_root": None,     # --dataset-root, holds videos/ and splits/
    "videos_dir": None,       # --videos-dir, defaults to <dataset-root>/videos
    "splits_dir": None,       # --splits-dir, defaults to <dataset-root>/splits
    "output_dir": "processed_chunks",
    "frames": 64,             # fixed number of frames per sample (T)
    "chunk_size": 256,        # how many samples per .npz chunk
    "save_dtype": "float32",  # "float16" to save disk space
}

# Things worth reporting that are discovered while the pipeline runs.
RUN_NOTES = {
    "missing_videos": [],
    "unreadable_videos": [],
    "skipped_sequences": 0,
}

# ===========================
# SUPPRESS TENSORFLOW LOGS
# ===========================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ===========================
# MEDIAPIPE SETUP
# ===========================
def get_mp_holistic():
    """Create a MediaPipe Holistic model instance."""
    if not hasattr(mp, "solutions") or not hasattr(getattr(mp, "solutions", None), "holistic"):
        raise RuntimeError(
            f"mediapipe {getattr(mp, '__version__', 'unknown')} has no mp.solutions.holistic. "
            "This script uses the legacy Solutions API, which newer releases removed. "
            "Install the pinned version from requirements-asl.txt."
        )
    return mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


class ASLPreprocessor:
    """
    Extracts pose(33) + left hand(21) + right hand(21) + lips(40) = 115 landmarks/frame.
    For each video:
      - Uniformly sample up to TARGET_FRAMES frames
      - Interpolate missing (NaN) values
      - Center on nose (pose landmark index 0)
      - Normalize by shoulder width (distance between pose 11 & 12)
      - Pad/crop to TARGET_FRAMES
      - Output shape: (C, T, V) = (3, TARGET_FRAMES, 115)   <-- ST-GCN friendly
    """
    def __init__(self, target_frames: int = 64):
        self.target_frames = target_frames

        # Lip landmark indices for MediaPipe face mesh
        self.lip_indices = [
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
            146, 91, 181, 84, 17, 314, 405, 321, 375,
            78, 191, 80, 81, 82, 13, 312, 311, 310,
            415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308
        ]

        self.num_pose = 33
        self.num_hand = 21
        self.num_lips = 40
        self.total_landmarks = self.num_pose + 2 * self.num_hand + self.num_lips  # 115

        # MediaPipe pose indices for shoulders (BlazePose)
        self.LEFT_SHOULDER = 11
        self.RIGHT_SHOULDER = 12

    # -----------------------
    # Helper: fixed number of landmarks
    # -----------------------
    def _fixed_lm(self, lm, count: int):
        """
        Given a MediaPipe landmark list `lm`, return exactly `count` (x,y,z) rows,
        padding with NaNs if fewer landmarks are present.
        """
        if lm:
            arr = []
            lm_list = lm.landmark
            for i in range(count):
                if i < len(lm_list):
                    p = lm_list[i]
                    arr.append([p.x, p.y, p.z])
                else:
                    arr.append([np.nan, np.nan, np.nan])
            return arr
        else:
            return [[np.nan, np.nan, np.nan]] * count

    # -----------------------
    # Helper: frame sampling
    # -----------------------
    def _sample_indices(self, total_frames: int) -> List[int]:
        """
        Uniformly sample up to target_frames indices from [0, total_frames - 1].
        """
        if total_frames <= 0:
            return []
        if total_frames <= self.target_frames:
            return list(range(total_frames))
        return np.linspace(
            0, total_frames - 1,
            num=self.target_frames,
            dtype=int
        ).tolist()

    # -----------------------
    # Video → raw landmarks (T, 115, 3)
    # -----------------------
    def extract(self, video_path: Path, holistic) -> np.ndarray:
        """
        Extract pose + hands + lips landmarks from the given video.
        Returns:
            data: np.ndarray of shape (T, 115, 3) or empty array if failed.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] Cannot open {video_path}")
            return np.array([])

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = self._sample_indices(total_frames)
        if not indices:
            cap.release()
            return np.array([])

        idx_set = set(indices)
        max_idx = max(indices)

        frames = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in idx_set:
                frame = cv2.resize(frame, (256, 256))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame.flags.writeable = False

                res = holistic.process(frame)
                fr = []

                # Pose
                fr.extend(self._fixed_lm(res.pose_landmarks, self.num_pose))
                # Left hand
                fr.extend(self._fixed_lm(res.left_hand_landmarks, self.num_hand))
                # Right hand
                fr.extend(self._fixed_lm(res.right_hand_landmarks, self.num_hand))

                # Lips
                if res.face_landmarks:
                    face_lm = res.face_landmarks.landmark
                    lips = []
                    for idx in self.lip_indices:
                        if idx < len(face_lm):
                            p = face_lm[idx]
                            lips.append([p.x, p.y, p.z])
                        else:
                            lips.append([np.nan, np.nan, np.nan])
                    fr.extend(lips)
                else:
                    fr.extend([[np.nan, np.nan, np.nan]] * self.num_lips)

                frames.append(fr)

                if frame_idx >= max_idx:
                    break

            frame_idx += 1
            if frame_idx > max_idx:
                break

        cap.release()

        if not frames:
            return np.array([])

        data = np.array(frames, dtype=np.float32)  # (T, 115, 3)
        return data

    # -----------------------
    # Process single sequence
    # -----------------------
    def process(self, seq: np.ndarray) -> Optional[np.ndarray]:
        """
        Process a single raw landmark sequence.

        Steps:
          1. Interpolate NaNs over time for each feature.
          2. Center around nose (pose landmark index 0).
          3. Pad/crop to TARGET_FRAMES.
          4. Shoulder-width normalization (distance between pose 11 and 12).
          5. Rearrange to (C, T, V) = (3, TARGET_FRAMES, 115).
        Returns:
          seq: np.ndarray with shape (3, TARGET_FRAMES, 115), dtype float32
        """
        if seq.size == 0:
            return None

        T, N, C = seq.shape
        if N != self.total_landmarks or C != 3:
            print(f"[WARN] Unexpected seq shape {seq.shape}, skipping.")
            return None

        # Landmarks MediaPipe never found in this clip are NaN in every frame.
        # Recorded before interpolation, which fills them with 0 and then shifts
        # them onto the nose once the clip is centred.
        never_detected = np.isnan(seq).all(axis=(0, 2))  # (N,)

        # (1) Interpolate NaNs
        flat = seq.reshape(T, -1)  # (T, N*C)
        for j in range(flat.shape[1]):
            col = flat[:, j]
            mask = ~np.isnan(col)
            if not mask.any():
                col[:] = 0.0
            else:
                idx = np.arange(T)
                flat[:, j] = np.interp(idx, idx[mask], col[mask])

        seq = flat.reshape(T, N, C)

        # (2) Center on nose (pose landmark index 0)
        nose = seq[:, 0, :]              # (T, 3)
        seq = seq - nose[:, None, :]     # broadcast

        # (3) Pad/crop in time dimension
        if T < self.target_frames:
            pad_len = self.target_frames - T
            pad = np.zeros((pad_len, N, C), dtype=np.float32)
            seq = np.concatenate([seq, pad], axis=0)
        elif T > self.target_frames:
            start = (T - self.target_frames) // 2
            seq = seq[start:start + self.target_frames]

        # Now seq.shape == (TARGET_FRAMES, N, C)
        T2, N2, C2 = seq.shape
        if T2 != self.target_frames or N2 != N or C2 != C:
            print(f"[WARN] Post-resize shape mismatch: {seq.shape}")
            return None

        # (4) Shoulder-width normalization
        # Use pose landmarks 11 (left_shoulder) and 12 (right_shoulder)
        if self.LEFT_SHOULDER < N and self.RIGHT_SHOULDER < N:
            left_shoulder = seq[:, self.LEFT_SHOULDER, :]   # (T, 3)
            right_shoulder = seq[:, self.RIGHT_SHOULDER, :] # (T, 3)
            d = np.linalg.norm(left_shoulder - right_shoulder, axis=1)  # (T,)

            # Use only positive distances to avoid NaN/zero issues
            valid = d > 1e-6
            if np.any(valid):
                scale = float(np.mean(d[valid]))
            else:
                scale = 1.0
        else:
            scale = 1.0

        if scale < 1e-6:
            scale = 1.0

        seq = seq / scale  # geometry-preserving global scale

        # (4b) A landmark that was never detected reads as absent (zeros), not as
        # a point on the nose. Landmarks found in at least one frame keep their
        # interpolated values.
        if never_detected.any():
            seq[:, never_detected, :] = 0.0

        # (5) Rearrange to (C, T, V) = (3, TARGET_FRAMES, 115)
        # seq: (T, V, C) -> (C, T, V)
        seq = seq.transpose(2, 0, 1)  # (3, T, 115)

        return seq.astype(np.float32)


# ===========================
# UTILITIES
# ===========================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lowercase and replace spaces with underscores for easier column access.
    For your dataset, this turns:
      'participant_id' -> 'participant_id'
      'video_file'     -> 'video_file'
      'gloss'          -> 'gloss'
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def detect_label_column(df: pd.DataFrame) -> str:
    """
    For Kaggle ASL Citizen: label column is 'gloss'.
    """
    candidates = ["gloss", "sign", "label"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find label column among {candidates}. Got: {list(df.columns)}")


def detect_video_file_column(df: pd.DataFrame) -> str:
    """
    For Kaggle ASL Citizen: video filename column is 'video_file'.
    """
    candidates = ["video_file", "video", "filename", "file"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find video file column among {candidates}. Got: {list(df.columns)}")


def save_chunk(out_dir: Path, split_name: str,
               chunk_idx: int,
               X: List[np.ndarray], Y: List[int], V: List[str],
               save_dtype: str = "float32"):
    """
    Save one chunk of data as an .npz file:
      - x: (N, C, T, V)  # ST-GCN input (without M)
      - y: (N,)
      - video_ids: (N,)
    """
    if not X:
        return

    x = np.stack(X, axis=0)          # (N, 3, T, 115)
    y = np.array(Y, dtype=np.int64)
    vids = np.array(V)

    if save_dtype == "float16":
        x = x.astype(np.float16)
    else:
        x = x.astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{split_name}_chunk_{chunk_idx:04d}.npz"
    np.savez_compressed(fname, x=x, y=y, video_ids=vids)
    print(f"[INFO] Saved {fname} with {len(X)} samples")


# ===========================
# MAIN
# ===========================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe Holistic landmarks from ASL Citizen into ST-GCN chunks.")
    parser.add_argument("--dataset-root", required=True,
                        help="ASL Citizen root folder, holding videos/ and splits/")
    parser.add_argument("--videos-dir", default=None,
                        help="Folder of clips (default: <dataset-root>/videos)")
    parser.add_argument("--splits-dir", default=None,
                        help="Folder holding train.csv, val.csv and test.csv "
                             "(default: <dataset-root>/splits)")
    parser.add_argument("--output-dir", default=CONFIG["output_dir"],
                        help="Where the .npz chunks and label_map.json are written "
                             "(default: processed_chunks)")
    parser.add_argument("--frames", type=int, default=CONFIG["frames"],
                        help="Frames every clip is sampled to (default: 64)")
    parser.add_argument("--chunk-size", type=int, default=CONFIG["chunk_size"],
                        help="Samples per .npz chunk (default: 256)")
    parser.add_argument("--save-dtype", choices=["float32", "float16"],
                        default=CONFIG["save_dtype"],
                        help="Stored dtype for the arrays (default: float32)")
    return parser.parse_args(argv)


def run_pipeline(args=None):
    if args is None:
        args = parse_args()
    CONFIG["dataset_root"] = args.dataset_root
    CONFIG["videos_dir"] = args.videos_dir or str(Path(args.dataset_root) / "videos")
    CONFIG["splits_dir"] = args.splits_dir or str(Path(args.dataset_root) / "splits")
    CONFIG["output_dir"] = args.output_dir
    CONFIG["frames"] = args.frames
    CONFIG["chunk_size"] = args.chunk_size
    CONFIG["save_dtype"] = args.save_dtype

    videos_dir = Path(CONFIG["videos_dir"])
    splits_dir = Path(CONFIG["splits_dir"])
    out_root = Path(CONFIG["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ASL Citizen — Holistic landmark extraction")
    print("=" * 60)
    print(f"[Config] videos dir      : {videos_dir}")
    print(f"[Config] splits dir      : {splits_dir}")
    print(f"[Config] output dir      : {out_root}")
    print(f"[Config] frames          : {CONFIG['frames']}")
    print(f"[Config] chunk size      : {CONFIG['chunk_size']}")
    print(f"[Config] save dtype      : {CONFIG['save_dtype']}")

    # Load split CSVs: train.csv, val.csv, test.csv
    split_files = {
        "train": splits_dir / "train.csv",
        "val":   splits_dir / "val.csv",
        "test":  splits_dir / "test.csv",
    }

    dfs = {}
    for split, path in split_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
        df = pd.read_csv(path)
        df = normalize_columns(df)
        dfs[split] = df

    # Detect columns using train split
    label_col = detect_label_column(dfs["train"])        # should be 'gloss'
    file_col  = detect_video_file_column(dfs["train"])   # should be 'video_file'

    print(f"[INFO] Label column      : {label_col}")
    print(f"[INFO] Video file column : {file_col}")

    # Build label map from all splits
    all_glosses = pd.concat(
        [dfs["train"][label_col], dfs["val"][label_col], dfs["test"][label_col]],
        ignore_index=True
    )
    glosses = sorted(all_glosses.unique())
    label_map = {g: i for i, g in enumerate(glosses)}

    with open(out_root / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Num labels: {len(label_map)}")

    processor = ASLPreprocessor(CONFIG["frames"])

    # Process each split separately: train, val, test
    with get_mp_holistic() as holistic:
        for split_name, df in dfs.items():
            print(f"\n[INFO] Processing split: {split_name} with {len(df)} samples")

            X, Y, V = [], [], []
            chunk_idx = 0

            for row in tqdm(df.itertuples(index=False), total=len(df)):
                video_file = getattr(row, file_col)    # e.g. 'VID_0001.mp4'
                gloss      = getattr(row, label_col)   # e.g. 'BOOK'

                video_path = videos_dir / video_file
                if not video_path.exists():
                    # Adjust this if your videos are in subfolders
                    # e.g. VIDEOS_DIR / "train" / video_file
                    RUN_NOTES["missing_videos"].append(f"{split_name}/{video_file}")
                    continue

                raw = processor.extract(video_path, holistic)
                if raw.size == 0:
                    RUN_NOTES["unreadable_videos"].append(f"{split_name}/{video_file}")
                    continue

                seq = processor.process(raw)
                if seq is None:
                    RUN_NOTES["skipped_sequences"] += 1
                    continue

                vid_id = Path(video_file).stem  # store without extension

                X.append(seq)                  # (3, T, 115)
                Y.append(label_map[gloss])
                V.append(vid_id)

                if len(X) >= CONFIG["chunk_size"]:
                    save_chunk(out_root, split_name, chunk_idx, X, Y, V, CONFIG["save_dtype"])
                    chunk_idx += 1
                    X, Y, V = [], [], []
                    gc.collect()

            # Save final partial chunk
            if X:
                save_chunk(out_root, split_name, chunk_idx, X, Y, V, CONFIG["save_dtype"])
                X, Y, V = [], [], []
                gc.collect()

    missing = RUN_NOTES["missing_videos"]
    unreadable = RUN_NOTES["unreadable_videos"]
    if missing:
        print(f"[WARN] {len(missing)} listed videos were not found, first few: {missing[:5]}")
    if unreadable:
        print(f"[WARN] {len(unreadable)} videos could not be read, first few: {unreadable[:5]}")
    if RUN_NOTES["skipped_sequences"]:
        print(f"[WARN] {RUN_NOTES['skipped_sequences']} sequences were skipped after extraction")

    print("\n[DONE] Preprocessing complete.")


if __name__ == "__main__":
    try:
        run_pipeline()
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}")
