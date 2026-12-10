"""Tests for the EgySL pipeline in src/preprocess.py.

These pin down what the shipped code does, including the behaviour that is
deliberate rather than ideal (the small-class split rule, the per-clip copy cap
being off by default). Nothing here builds a MediaPipe extractor, so no model
files are downloaded.
"""

import json

import numpy as np
import pytest

import preprocess as pp


# ─────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────
def make_clip(n_frames, left_shoulder=(0.4, 0.5), right_shoulder=(0.6, 0.5),
              hand_frames=()):
    """A (T, 162) landmark array with the two shoulder points filled in.

    Pose points 0 and 1 are the shoulders; the hand blocks are landmarks 12-32
    (left) and 33-53 (right), which is what trim_sign_boundaries looks at.
    """
    clip = np.zeros((n_frames, pp.N_LANDMARKS, pp.N_COORDS), dtype=np.float32)
    clip[:, 0] = (*left_shoulder, 0.0)
    clip[:, 1] = (*right_shoulder, 0.0)
    for t in hand_frames:
        clip[t, 12:33, 0] = 0.5
        clip[t, 33:54, 0] = 0.7
    return clip.reshape(n_frames, pp.FEATURE_DIM)


def labelled(n, shape=(4, pp.FEATURE_DIM)):
    """n distinguishable sequences, so a split can be checked by content."""
    return [(np.full(shape, float(i), dtype=np.float32), 1) for i in range(n)]


# ─────────────────────────────────────────────
# normalize_landmarks
# ─────────────────────────────────────────────
def test_normalize_puts_the_shoulder_midpoint_at_the_origin():
    clip = make_clip(6)
    out = pp.normalize_landmarks(clip)

    pts = out.reshape(len(out), pp.N_LANDMARKS, pp.N_COORDS)
    midpoint = (pts[:, 0] + pts[:, 1]) / 2.0
    assert np.allclose(midpoint, 0.0, atol=1e-6)


def test_normalize_scales_the_shoulder_width_to_one():
    clip = make_clip(6, left_shoulder=(0.3, 0.5), right_shoulder=(0.7, 0.5))
    out = pp.normalize_landmarks(clip)

    pts = out.reshape(len(out), pp.N_LANDMARKS, pp.N_COORDS)
    width = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)
    assert np.allclose(width, 1.0, atol=1e-6)


def test_normalize_returns_float32_rows_of_162():
    out = pp.normalize_landmarks(make_clip(5))
    assert out.shape == (5, pp.FEATURE_DIM)
    assert out.dtype == np.float32


def test_normalize_borrows_the_nearest_anchor_for_a_frame_without_shoulders():
    """A frame missing a shoulder is not left in raw coordinates: it takes the
    nearest valid anchor and scale (forward fill, then backward fill)."""
    clip = make_clip(5)
    clip = clip.reshape(5, pp.N_LANDMARKS, pp.N_COORDS).copy()
    clip[2, 0] = 0.0                      # both shoulders gone in frame 2
    clip[2, 1] = 0.0
    clip[2, 2] = (0.6, 0.3, 0.0)          # a point to read back
    clip = clip.reshape(5, pp.FEATURE_DIM)

    out = pp.normalize_landmarks(clip)
    assert len(out) == 5                  # the frame is kept, not dropped

    pts = out.reshape(len(out), pp.N_LANDMARKS, pp.N_COORDS)
    # neighbours anchor at (0.5, 0.5) with width 0.2, so (0.6, 0.3) becomes (0.5, -1.0)
    assert np.allclose(pts[2, 2], [0.5, -1.0, 0.0], atol=1e-5)


def test_normalize_backfills_frames_before_the_first_valid_anchor():
    """Frames at the start of a clip borrow the anchor of the first frame that has
    one, so no frame is dropped for being early."""
    clip = make_clip(4).reshape(4, pp.N_LANDMARKS, pp.N_COORDS).copy()
    clip[0, 0] = 0.0
    clip[0, 1] = 0.0
    clip[0, 2] = (0.6, 0.3, 0.0)
    out = pp.normalize_landmarks(clip.reshape(4, pp.FEATURE_DIM))

    assert out.shape == (4, pp.FEATURE_DIM)
    pts = out.reshape(4, pp.N_LANDMARKS, pp.N_COORDS)
    assert np.allclose(pts[0, 2], [0.5, -1.0, 0.0], atol=1e-5)


def test_normalize_returns_nothing_when_no_frame_has_shoulders():
    clip = np.zeros((5, pp.FEATURE_DIM), dtype=np.float32)
    out = pp.normalize_landmarks(clip)
    assert out.shape == (0, pp.FEATURE_DIM)
    assert out.dtype == np.float32


# ─────────────────────────────────────────────
# resample_sequence
# ─────────────────────────────────────────────
def test_resample_returns_the_configured_number_of_frames():
    out = pp.resample_sequence(make_clip(12), target_len=80)
    assert out.shape == (80, pp.FEATURE_DIM)


def test_resample_defaults_to_the_configured_frame_count(config):
    config["frames"] = 25
    assert pp.resample_sequence(make_clip(12)).shape[0] == 25


def test_resample_is_the_identity_at_the_target_length():
    clip = make_clip(80)
    assert pp.resample_sequence(clip, target_len=80) is clip


def test_resample_tiles_a_single_frame():
    clip = make_clip(1, left_shoulder=(0.2, 0.3))
    out = pp.resample_sequence(clip, target_len=10)
    assert out.shape == (10, pp.FEATURE_DIM)
    assert np.array_equal(out, np.tile(clip[0:1], (10, 1)))


def test_resample_uses_the_linear_path_below_four_frames():
    """Under four frames the cubic interpolator cannot run, so the code falls back
    to linear. Endpoints are exact either way; the shape is the check that the
    path is reachable at all."""
    clip = make_clip(3)
    out = pp.resample_sequence(clip, target_len=80)
    assert out.shape == (80, pp.FEATURE_DIM)
    assert np.allclose(out[0], clip[0], atol=1e-6)
    assert np.allclose(out[-1], clip[-1], atol=1e-6)


def test_resample_keeps_the_endpoints_with_cubic_interpolation():
    clip = make_clip(10)
    out = pp.resample_sequence(clip, target_len=40)
    assert out.shape == (40, pp.FEATURE_DIM)
    assert np.allclose(out[0], clip[0], atol=1e-5)
    assert np.allclose(out[-1], clip[-1], atol=1e-5)


# ─────────────────────────────────────────────
# trim_sign_boundaries
# ─────────────────────────────────────────────
def test_trim_cuts_to_the_hand_window_plus_the_buffer():
    clip = make_clip(10, hand_frames=(3, 4, 5, 6))
    out = pp.trim_sign_boundaries(clip, buffer_frames=2)
    assert out.shape == (8, pp.FEATURE_DIM)          # frames 1..8
    assert np.array_equal(out, clip[1:9])


def test_trim_honours_a_different_buffer():
    clip = make_clip(10, hand_frames=(2, 3, 4, 5, 6, 7))
    assert pp.trim_sign_boundaries(clip, buffer_frames=0).shape[0] == 6
    assert pp.trim_sign_boundaries(clip, buffer_frames=1).shape[0] == 8


def test_trim_clamps_at_the_clip_edges():
    clip = make_clip(10, hand_frames=(0, 1, 2))
    out = pp.trim_sign_boundaries(clip, buffer_frames=2)
    assert out.shape == (5, pp.FEATURE_DIM)          # frames 0..4, no negative index


def test_trim_keeps_the_whole_clip_when_the_window_is_under_five_frames():
    """A window of four frames or fewer is thrown away and the whole clip is used,
    which is also what happens when the buffer is set to zero on a short sign."""
    clip = make_clip(4, hand_frames=(0,))
    out = pp.trim_sign_boundaries(clip, buffer_frames=2)
    assert out.shape == (4, pp.FEATURE_DIM)          # window is 3 frames, so no trim
    assert out is clip

    longer = make_clip(10, hand_frames=(3, 4, 5, 6))
    assert pp.trim_sign_boundaries(longer, buffer_frames=0) is longer   # 4-frame window


def test_trim_leaves_a_clip_with_no_hands_alone():
    clip = make_clip(10)
    out = pp.trim_sign_boundaries(clip)
    assert out is clip


def test_trim_handles_an_empty_clip():
    clip = np.zeros((0, pp.FEATURE_DIM), dtype=np.float32)
    assert pp.trim_sign_boundaries(clip).shape[0] == 0


# ─────────────────────────────────────────────
# split_enrolled_signers
# ─────────────────────────────────────────────
def test_split_is_80_10_10_per_class():
    train, train_y, val, val_y, test, test_y = pp.split_enrolled_signers({"A": labelled(10)})
    assert (len(train), len(val), len(test)) == (8, 1, 1)
    assert (len(train_y), len(val_y), len(test_y)) == (8, 1, 1)
    assert set(train_y) == set(val_y) == set(test_y) == {"A"}


def test_split_treats_each_class_separately():
    words = {"A": labelled(10), "B": labelled(20)}
    train, _, val, _, test, _ = pp.split_enrolled_signers(words)
    assert (len(train), len(val), len(test)) == (8 + 16, 1 + 2, 1 + 2)


def test_split_is_reproducible_with_seed_42():
    first = pp.split_enrolled_signers({"A": labelled(10)})
    second = pp.split_enrolled_signers({"A": labelled(10)})
    for a, b in zip(first, second):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_split_moves_a_clip_into_test_for_a_class_of_three():
    """The small-class fallback: with three clips, one would otherwise get no test
    sample, so one comes out of train."""
    train, _, val, _, test, _ = pp.split_enrolled_signers({"A": labelled(3)})
    assert (len(train), len(val), len(test)) == (1, 1, 1)


def test_split_puts_a_class_of_two_in_train_and_validation_only():
    """Intentional, not a bug: two clips cannot fill three partitions."""
    train, _, val, _, test, _ = pp.split_enrolled_signers({"A": labelled(2)})
    assert (len(train), len(val), len(test)) == (1, 1, 0)


def test_split_puts_a_single_clip_in_train_only():
    train, _, val, _, test, _ = pp.split_enrolled_signers({"A": labelled(1)})
    assert (len(train), len(val), len(test)) == (1, 0, 0)


def test_split_returns_arrays_for_the_sequence_partitions():
    train, _, val, _, test, _ = pp.split_enrolled_signers({"A": labelled(10)})
    assert train.shape == (8, 4, pp.FEATURE_DIM)
    assert val.shape == (1, 4, pp.FEATURE_DIM)
    assert test.shape == (1, 4, pp.FEATURE_DIM)


# ─────────────────────────────────────────────
# augmentation
# ─────────────────────────────────────────────
def test_augmentation_fills_a_class_up_to_the_floor():
    samples = [make_clip(8)]
    out = pp.augment_word_samples(samples, target_count=5, rng=np.random.default_rng(0))
    assert len(out) == 5
    assert out[0] is samples[0]                   # the real clip stays first


def test_augmentation_leaves_a_class_at_or_above_the_floor_alone():
    samples = [make_clip(8), make_clip(8)]
    out = pp.augment_word_samples(samples, target_count=2, rng=np.random.default_rng(0))
    assert len(out) == 2


def test_augmented_copies_keep_the_shape_and_dtype():
    samples = [make_clip(8)]
    out = pp.augment_word_samples(samples, target_count=3, rng=np.random.default_rng(1))
    for seq in out:
        assert seq.shape == (8, pp.FEATURE_DIM)
        assert seq.dtype == np.float32


def test_augmentation_does_not_change_the_source_clips():
    samples = [make_clip(8)]
    before = samples[0].copy()
    pp.augment_word_samples(samples, target_count=6, rng=np.random.default_rng(2))
    assert np.array_equal(samples[0], before)


def test_copy_cap_limits_what_one_clip_can_contribute():
    samples = [make_clip(8)]
    out = pp.augment_word_samples(samples, target_count=10, rng=np.random.default_rng(3),
                                  max_copies_per_clip=3)
    assert len(out) == 4                          # the clip itself plus three copies


def test_copy_cap_of_zero_means_no_cap():
    samples = [make_clip(8)]
    out = pp.augment_word_samples(samples, target_count=10, rng=np.random.default_rng(4),
                                  max_copies_per_clip=0)
    assert len(out) == 10


def test_augment_training_set_reaches_the_floor_for_every_class(config):
    config["min_samples_per_word"] = 12
    train = np.stack([make_clip(8), make_clip(8), make_clip(8)])
    labels = ["A", "A", "B"]

    out, out_labels = pp.augment_training_set(train, labels)

    assert out.shape == (24, 8, pp.FEATURE_DIM)
    assert out.dtype == np.float32
    assert out_labels.count("A") == 12
    assert out_labels.count("B") == 12


def test_augment_training_set_records_a_class_that_hits_the_cap(config, run_notes):
    config["min_samples_per_word"] = 12
    config["max_copies_per_clip"] = 2
    train = np.stack([make_clip(8), make_clip(8)])
    labels = ["A", "A"]

    out, _ = pp.augment_training_set(train, labels)

    assert len(out) == 6                          # 2 clips + 2 copies each
    assert run_notes["classes_hitting_augmentation_cap"] == ["A"]


def test_augment_training_set_is_reproducible():
    train = np.stack([make_clip(8)])
    labels = ["A"]
    first, _ = pp.augment_training_set(train, labels)
    second, _ = pp.augment_training_set(train, labels)
    assert np.array_equal(first, second)


# ─────────────────────────────────────────────
# filenames, discovery, export
# ─────────────────────────────────────────────
@pytest.mark.parametrize("name,expected", [
    ("3adwa__6_1.mp4", (6, 1)),
    ("3adwa__15_12.mp4", (15, 12)),
    ("word_6_1.mp4", (6, 1)),
    ("nosigner.mp4", (None, None)),
])
def test_parse_filename(name, expected):
    assert pp._parse_filename(name) == expected


def test_discover_videos_reads_one_folder_per_word(tmp_path, run_notes):
    (tmp_path / "3adwa").mkdir()
    (tmp_path / "5amsa").mkdir()
    (tmp_path / "3adwa" / "3adwa__6_1.mp4").touch()
    (tmp_path / "3adwa" / "3adwa__6_2.MOV").touch()
    (tmp_path / "3adwa" / "notes.txt").touch()
    (tmp_path / "5amsa" / "nosigner.mp4").touch()

    records = pp.discover_videos(str(tmp_path))

    assert len(records) == 3                                   # the .txt is skipped
    assert {r["word"] for r in records} == {"3adwa", "5amsa"}
    assert [r for r in records if r["word"] == "5amsa"][0]["signer_id"] is None
    assert run_notes["files_without_signer_id"] == [str(__import__("pathlib").Path("5amsa") / "nosigner.mp4")]


def test_encode_and_save_writes_the_arrays_the_label_map_and_the_stats(tmp_path, config):
    config["frames"] = 4
    config["min_samples_per_word"] = 1
    config["max_copies_per_clip"] = 0

    seqs = np.zeros((2, 4, pp.FEATURE_DIM), dtype=np.float32)
    pp.encode_and_save(seqs, ["A", "B"], seqs[:1], ["A"], seqs[1:], ["B"], str(tmp_path))

    train_X = np.load(tmp_path / "train_X.npy")
    assert train_X.shape == (2, 4, pp.FEATURE_DIM)
    assert np.load(tmp_path / "train_y.npy").tolist() == [0, 1]

    label_map = json.loads((tmp_path / "label_map.json").read_text())
    assert label_map == {"0": "A", "1": "B"}

    stats = json.loads((tmp_path / "dataset_stats.json").read_text())
    assert stats["n_classes"] == 2
    assert stats["train_size"] == 2
    assert stats["val_size"] == 1
    assert stats["test_size"] == 1
    assert stats["feature_dim"] == pp.FEATURE_DIM
