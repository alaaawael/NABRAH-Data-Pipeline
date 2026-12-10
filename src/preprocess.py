import os
import cv2
import json
import numpy as np
import pickle
import warnings
from scipy.interpolate import interp1d
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# Import the modern Tasks API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# COLAB CONFIGURATION
# ─────────────────────────────────────────────
RAW_VIDEO_ROOT       = "/content/drive/MyDrive/raw_videos"
OUTPUT_DIR           = "/content/drive/MyDrive/Processed_Holistic_Dataset"

FRAMES_PER_SEQ       = 80
MIN_SAMPLES_PER_WORD = 60

# 12 Pose + 21 Left Hand + 21 Right Hand = 54 landmarks
N_LANDMARKS          = 54
N_COORDS             = 3
FEATURE_DIM          = N_LANDMARKS * N_COORDS  # 162 features

# Ensure output directory exists for checkpoints
os.makedirs(OUTPUT_DIR, exist_ok=True)
CHECKPOINT_FILE      = os.path.join(OUTPUT_DIR, "extraction_checkpoint.pkl")

# ─────────────────────────────────────────────
# STEP 1 — VIDEO DISCOVERY
# ─────────────────────────────────────────────
def discover_videos(root: str):
    records = []
    valid_exts = {".mp4", ".mov", ".MOV", ".avi"}

    for word_dir in sorted(os.listdir(root)):
        word_path = os.path.join(root, word_dir)
        if not os.path.isdir(word_path): continue

        for fname in sorted(os.listdir(word_path)):
            ext = os.path.splitext(fname)[1]
            if ext not in valid_exts: continue

            full_path = os.path.join(word_path, fname)
            signer_id, video_num = _parse_filename(fname)

            records.append({
                "path":      full_path,
                "word":      word_dir,
                "signer_id": signer_id,
                "video_num": video_num,
            })

    print(f"[Discover] Found {len(records)} videos across {len(set(r['word'] for r in records))} words.")
    return records

def _parse_filename(fname: str):
    stem = os.path.splitext(fname)[0]
    if "__" in stem:
        parts = stem.split("__", 1)[1].rsplit("_", 1)
    else:
        parts = stem.rsplit("_", 2)[1:]
    try:
        signer_id  = int(parts[0])
        video_num  = int(parts[1]) if len(parts) > 1 else 0
        return signer_id, video_num
    except (ValueError, IndexError):
        return None, None

# ─────────────────────────────────────────────
# STEP 2 — TASKS API EXTRACTION
# ─────────────────────────────────────────────
class LandmarkExtractor:
    def __init__(self):
        base_options_hand = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options_hand = vision.HandLandmarkerOptions(
            base_options=base_options_hand,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options_hand)

        base_options_pose = python.BaseOptions(model_asset_path='pose_landmarker.task')
        options_pose = vision.PoseLandmarkerOptions(
            base_options=base_options_pose,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options_pose)

    def extract(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return None
        landmarks_list = []

        while True:
            ret, frame = cap.read()
            if not ret: break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_result = self.pose_landmarker.detect(mp_image)
            hand_result = self.hand_landmarker.detect(mp_image)

            if pose_result.pose_landmarks:
                pose = np.array([[lm.x, lm.y, lm.z] for lm in pose_result.pose_landmarks[0][11:23]])
            else:
                pose = np.zeros((12, 3))

            lh = np.zeros((21, 3))
            rh = np.zeros((21, 3))

            if hand_result.hand_landmarks:
                for idx, handedness in enumerate(hand_result.handedness):
                    hand_label = handedness[0].category_name
                    lms = np.array([[lm.x, lm.y, lm.z] for lm in hand_result.hand_landmarks[idx]])
                    if hand_label == "Left": lh = lms
                    elif hand_label == "Right": rh = lms

            frame_lms = np.vstack([pose, lh, rh]).flatten()
            landmarks_list.append(frame_lms)

        cap.release()
        if len(landmarks_list) == 0: return None
        return np.array(landmarks_list, dtype=np.float32)

    def close(self):
        self.hand_landmarker.close()
        self.pose_landmarker.close()

# ─────────────────────────────────────────────
# STEP 3 — TRIM DEAD FRAMES
# ─────────────────────────────────────────────
def trim_sign_boundaries(landmarks: np.ndarray, buffer_frames: int = 2):
    T = len(landmarks)
    if T == 0: return landmarks

    hand_data = landmarks[:, 36:]
    active_frames = np.where(np.sum(np.abs(hand_data), axis=1) > 0)[0]

    if len(active_frames) == 0: return landmarks

    start = max(0, active_frames[0] - buffer_frames)
    end   = min(T - 1, active_frames[-1] + buffer_frames)
    trimmed = landmarks[start:end + 1]

    if len(trimmed) < 5: return landmarks
    return trimmed

# ─────────────────────────────────────────────
# STEP 4 — NORMALIZE POSITION (SHOULDER ANCHOR)
# ─────────────────────────────────────────────
def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    T = len(landmarks)
    pts = landmarks.reshape(T, N_LANDMARKS, N_COORDS).copy()

    for t in range(T):
        frame = pts[t]
        left_shoulder = frame[0]
        right_shoulder = frame[1]

        if np.all(left_shoulder == 0) or np.all(right_shoulder == 0): continue

        midpoint = (left_shoulder + right_shoulder) / 2.0
        frame -= midpoint

        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
        if shoulder_width > 1e-6: frame /= shoulder_width
        pts[t] = frame

    return pts.reshape(T, FEATURE_DIM)

# ─────────────────────────────────────────────
# STEP 5 — TEMPORAL RESAMPLING
# ─────────────────────────────────────────────
def resample_sequence(landmarks: np.ndarray, target_len: int = FRAMES_PER_SEQ) -> np.ndarray:
    T = len(landmarks)
    if T == target_len: return landmarks
    if T < 2: return np.tile(landmarks[0:1], (target_len, 1))

    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_len)
    kind = "cubic" if T >= 4 else "linear"

    f = interp1d(x_old, landmarks, axis=0, kind=kind)
    return f(x_new).astype(np.float32)

# ─────────────────────────────────────────────
# STEP 6 — AUGMENTATION
# ─────────────────────────────────────────────
def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    seq = seq.copy()
    T = len(seq)
    pts = seq.reshape(T, N_LANDMARKS, N_COORDS)

    aug_pool = ["noise", "speed", "rotate", "scale", "translate", "dropout"]
    n_augs = rng.integers(2, 5)
    chosen = rng.choice(aug_pool, size=n_augs, replace=False)

    for aug in chosen:
        if aug == "noise":
            sigma = rng.uniform(0.005, 0.02)
            pts += rng.normal(0, sigma, pts.shape).astype(np.float32)
        elif aug == "speed":
            factor = rng.uniform(0.8, 1.2)
            new_T  = max(4, int(T * factor))
            x_old  = np.linspace(0, 1, T)
            x_new  = np.linspace(0, 1, new_T)
            flat   = pts.reshape(T, FEATURE_DIM)
            kind   = "cubic" if T >= 4 else "linear"
            f      = interp1d(x_old, flat, axis=0, kind=kind)
            flat   = f(x_new).astype(np.float32)
            x2, x3 = np.linspace(0, 1, new_T), np.linspace(0, 1, T)
            f2 = interp1d(x2, flat, axis=0, kind="linear")
            pts = f2(x3).reshape(T, N_LANDMARKS, N_COORDS).astype(np.float32)
        elif aug == "rotate":
            angle = rng.uniform(-15, 15) * np.pi / 180
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
            xy = pts[:, :, :2].reshape(-1, 2)
            pts[:, :, :2] = (rot @ xy.T).T.reshape(T, N_LANDMARKS, 2)
        elif aug == "scale": pts *= rng.uniform(0.85, 1.15)
        elif aug == "translate": pts += rng.uniform(-0.1, 0.1, size=(1, 1, 3)).astype(np.float32)
        elif aug == "dropout":
            drop_idx = rng.choice(T, size=rng.integers(1, 4), replace=False)
            for di in drop_idx:
                pts[di] = (pts[max(0, di - 1)] + pts[min(T - 1, di + 1)]) / 2.0

    return pts.reshape(T, FEATURE_DIM).astype(np.float32)

def augment_word_samples(samples: list, target_count: int, rng: np.random.Generator) -> list:
    if len(samples) >= target_count: return samples
    augmented = list(samples)
    for _ in range(target_count - len(samples)):
        augmented.append(augment_sequence(samples[rng.integers(0, len(samples))], rng))
    return augmented

# ─────────────────────────────────────────────
# STEP 7 — THE AUTO-RESUME PIPELINE
# ─────────────────────────────────────────────
def process_all_videos(records: list):
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'rb') as f:
            word_to_samples, processed_paths = pickle.load(f)
        print(f"\n🔄 Resuming from checkpoint! Skipped {len(processed_paths)} videos.")
    else:
        word_to_samples = {}
        processed_paths = set()

    extractor = LandmarkExtractor()
    failed = 0

    for i, rec in enumerate(tqdm(records, desc="Extracting landmarks")):
        if rec["path"] in processed_paths:
            continue

        landmarks = extractor.extract(rec["path"])
        if landmarks is None:
            failed += 1
        else:
            trimmed = trim_sign_boundaries(landmarks)
            normed = normalize_landmarks(trimmed)
            seq = resample_sequence(normed, FRAMES_PER_SEQ)

            word = rec["word"]
            if word not in word_to_samples: word_to_samples[word] = []
            word_to_samples[word].append((seq, rec["signer_id"]))

        processed_paths.add(rec["path"])

        if i > 0 and i % 100 == 0:
            with open(CHECKPOINT_FILE, 'wb') as f:
                pickle.dump((word_to_samples, processed_paths), f)

    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump((word_to_samples, processed_paths), f)

    extractor.close()
    print(f"\n[Extract] Done. Failed/Corrupted videos skipped: {failed}")
    return word_to_samples

# ─────────────────────────────────────────────
# STEP 8 — ENROLLED SIGNER SPLIT & AUGMENT
# ─────────────────────────────────────────────
def split_enrolled_signers(word_to_samples: dict):
    """
    Pools all signers together and splits 80% Train, 10% Val, 10% Test
    per class BEFORE any augmentations happen.
    """
    train_seqs, train_labels = [], []
    val_seqs, val_labels = [], []
    test_seqs, test_labels = [], []

    # Using a fixed seed so your split is identical every time you run it
    rng = np.random.default_rng(42)

    for word, sample_list in word_to_samples.items():
        # Shuffle the videos for this specific word
        rng.shuffle(sample_list)

        n = len(sample_list)
        n_train = max(1, int(n * 0.8))
        n_val   = max(1, int(n * 0.1))
        n_test  = n - n_train - n_val

        # Fallback for incredibly small classes
        if n_test <= 0 and n >= 3:
            n_train -= 1
            n_test += 1

        for i, (seq, signer_id) in enumerate(sample_list):
            if i < n_train:
                train_seqs.append(seq)
                train_labels.append(word)
            elif i < n_train + n_val:
                val_seqs.append(seq)
                val_labels.append(word)
            else:
                test_seqs.append(seq)
                test_labels.append(word)

    return (np.array(train_seqs), train_labels,
            np.array(val_seqs), val_labels,
            np.array(test_seqs), test_labels)

def augment_training_set(train_seqs: np.ndarray, train_labels: list, seed: int = 42):
    rng = np.random.default_rng(seed)
    word_to_idx = {}
    for i, label in enumerate(train_labels):
        word_to_idx.setdefault(label, []).append(i)

    all_seqs, all_labels = [], []
    for word, indices in word_to_idx.items():
        seqs = [train_seqs[i] for i in indices]
        augmented = augment_word_samples(seqs, MIN_SAMPLES_PER_WORD, rng)
        all_seqs.extend(augmented)
        all_labels.extend([word] * len(augmented))

    return np.array(all_seqs, dtype=np.float32), all_labels

def encode_and_save(train_X, train_y_raw, val_X, val_y_raw, test_X, test_y_raw, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    le = LabelEncoder()
    le.fit(train_y_raw + val_y_raw + test_y_raw)

    train_y = le.transform(train_y_raw).astype(np.int64)
    val_y   = le.transform(val_y_raw).astype(np.int64)
    test_y  = le.transform(test_y_raw).astype(np.int64)

    np.save(os.path.join(output_dir, "train_X.npy"), train_X)
    np.save(os.path.join(output_dir, "train_y.npy"), train_y)
    np.save(os.path.join(output_dir, "val_X.npy"),   val_X)
    np.save(os.path.join(output_dir, "val_y.npy"),   val_y)
    np.save(os.path.join(output_dir, "test_X.npy"),  test_X)
    np.save(os.path.join(output_dir, "test_y.npy"),  test_y)

    label_map = {int(i): str(cls) for i, cls in enumerate(le.classes_)}
    with open(os.path.join(output_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    stats = {
        "n_classes":    len(le.classes_),
        "frames":       FRAMES_PER_SEQ,
        "feature_dim":  FEATURE_DIM,
        "train_size":   len(train_X),
        "val_size":     len(val_X),
        "test_size":    len(test_X),
    }
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("\n[Save] Dataset saved to:", output_dir)
    print(f"       Shape   : ({FRAMES_PER_SEQ}, {FEATURE_DIM}) per sample")

def run_pipeline():
    print("=" * 60)
    print("Egyptian Sign Language — Enrolled Signer Preprocessing")
    print("=" * 60)

    records = discover_videos(RAW_VIDEO_ROOT)
    if len(records) == 0: raise RuntimeError("No videos found. Check your shortcut name and path!")

    word_to_samples = process_all_videos(records)

    print("\n[Split] Pooling all signers and splitting 80/10/10...")
    train_X_raw, train_y_raw, val_X, val_y_raw, test_X, test_y_raw = split_enrolled_signers(word_to_samples)

    print(f"[Augment] Synthesizing extra training data to hit {MIN_SAMPLES_PER_WORD} samples per word...")
    # Notice we only pass train_X_raw here! Val and Test remain untouched.
    train_X, train_y_raw_aug = augment_training_set(train_X_raw, train_y_raw)

    encode_and_save(train_X, train_y_raw_aug, val_X, val_y_raw, test_X, test_y_raw, OUTPUT_DIR)

    print("\n✅ [Done] Pipeline complete. Check your Google Drive for the Processed_Holistic_Dataset folder.")

if __name__ == "__main__":
    run_pipeline()