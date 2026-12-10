# Data Preprocessing Pipeline

How the raw Egyptian Arabic Sign Language (EgySL) recordings were turned into model-ready skeleton tensors. NABRAH graduation project, data pipeline documentation.

---

## 1. Overview

This document describes the complete preprocessing pipeline that transforms raw Arabic Sign Language (ArSL) video recordings into a structured, model-ready dataset for training a Transformer + BiLSTM hybrid classifier. The pipeline addresses data cleaning, skeleton extraction, normalization, augmentation, and dataset splitting, with each design decision driven by empirical analysis of the dataset's specific characteristics.

The dataset consists of isolated-word ArSL signs, manually recorded via front-facing (selfie) camera by 19 distinct signers across 408 distinct Arabic words. The preprocessing pipeline evolved through three iterations as data quality and methodological issues were identified and corrected, culminating in a final dataset that produced a Top-1 accuracy of 85.35% and Top-5 accuracy of 92.32% on held-out test data.

---

## 2. Dataset Characteristics

| Property | Value |
| :---- | :---- |
| Total word classes | 408 |
| Total raw video files (post-cleaning) | 5,634 |
| Total signers | 19 (signer IDs: 1–10, 15–23) |
| Average videos per word | ~14 |
| Video resolution range | 368×640 to 1440×1440 |
| Frame rate range | 23.4 – 60 fps |
| Video duration range | 0.5 – 4.1 seconds |
| Recording method | Front-facing (selfie) camera, upper-body framing |
| Average frame brightness (sampled) | ~60/255 (low; ideal range 120–180) |

### 2.1 Class Distribution

The dataset exhibits significant class imbalance, driven by the manual, uncoordinated nature of data collection across multiple signers. Words were stratified into three tiers based on video count and signer diversity:

| Tier | Criteria | Word Count | Treatment |
| :---- | :---- | :---- | :---- |
| Group 1 | ≤3 videos OR single signer | 86 words | Train only — never appears in validation or test |
| Group 2 | 4–10 videos, 2+ signers | 28 words | Train + validation |
| Group 3 | ≥11 videos, 3+ signers | 294 words | Full pipeline — train, validation, and test |

This tiering directly informed augmentation intensity and split logic, described in Sections 6 and 7.

---

## 3. Raw Data Cleaning

Before any pose extraction occurred, the raw video corpus was audited and corrected. Three independent classes of file-level corruption were identified:

### 3.1 Duplicate Folders (Naming Inconsistency)

Thirteen words existed under two separate folder names due to inconsistent transliteration of Arabic terms into Latin script (e.g., `esharet_meroor` and `isharatmoror` both referring to the same sign for "traffic signal"). These folders were manually identified and merged, with file-level naming verified to ensure no filename collisions occurred during consolidation.

| Merged word | Resulting video count |
| :---- | :---- |
| esharet_meroor | 15 |
| esm el marid | 20 |
| mo2ablt sho8l | 20 |
| tameen | 20 |
| ta2meen se7y | 20 |
| tar2eya | 20 |
| mokaf2a | 20 |
| gehaz tanafos | 20 |
| 5ebra | 20 |
| 7amel | 20 |
| el3omr | 20 |
| waqt | 20 |
| dwam | 20 |

### 3.2 Filename Format Corruption

Three word folders (`da8t sho8l`, `maghod`, `tawzeef`) contained 45 files using a single-underscore separator (`word_signerID_videoNum.ext`) instead of the pipeline's expected double-underscore convention (`word__signerID_videoNum.ext`). These files were entirely invisible to the manifest-building stage prior to correction. An automated regular-expression-based rename pass was implemented with explicit guarding against double-application (skipping any filename already containing `__`), correcting all 45 files without introducing a documented secondary corruption (triple-underscore) observed during an early debugging pass.

### 3.3 Duplicate File Copies

Fifteen files across five word folders (`Beid`, `Egaba`, `madah`, `saa`, `shebsheb`) contained Windows-generated copy artifacts (filename suffix  `(1)`, e.g., `shebsheb__6_1 (1).mp4`). These were programmatically detected via suffix pattern matching and deleted.

### 3.4 Folder/Filename Label Mismatch

Twelve folders contained internal files whose filename prefix did not match the containing folder name (e.g., folder `bacteria` containing files named both `Bacteria__15_1.mp4` and `bakterya__7_1.MOV`). This was determined to be a result of inconsistent naming conventions used by different signers recording the same word, not a data organization error. The pipeline resolves this by using the **folder name as the authoritative class label**, ignoring the filename prefix entirely during manifest construction.

**Total file-level issues identified and corrected: 73**, prior to any video frame being processed.

---

## 4. Skeletal Pose Extraction

### 4.1 Rationale

Raw video frames were not used as direct model input. Instead, each video was converted into a sequence of body landmark coordinates ("skeletons") using **MediaPipe Holistic**. This approach was selected for three reasons:

1. **Signer invariance** — coordinate-based representations, once normalized, remove dependence on body size, distance from camera, and physical appearance, forcing the model to learn movement patterns rather than person identity.  
2. **Resolution/lighting invariance** — skeletal coordinates are normalized to [0, 1] regardless of source video resolution or frame rate.  
3. **Data compression** — the full video corpus (~50GB estimated) compresses to approximately 415MB of skeleton arrays, a more tractable size for iterative model development.

### 4.2 Joint Layout

MediaPipe Holistic was configured to extract 75 landmarks per frame:

| Landmark group | Index range | Count |
| :---- | :---- | :---- |
| Body pose | 0–32 | 33 |
| Left hand | 33–53 | 21 |
| Right hand | 54–74 | 21 |

Facial landmarks (468 additional points available from MediaPipe) were deliberately **excluded**. This decision was based on the following analysis:

- The dataset consists of isolated single-word signs, not continuous sentence-level signing. Facial expressions in sign language primarily encode grammatical information (interrogatives, negation, topic marking) that is only meaningful in sentence-level context, which is absent here.  
- Including the full face mesh would expand the graph from 75 to 543 nodes — a 52× increase in graph edges for the downstream model to learn — which is computationally disproportionate and prone to overfitting given the dataset's limited sample size (~14 videos/word average).  
- The 75-joint (33+21+21) layout is the established convention in published skeleton-based sign language recognition literature, preserving comparability with prior work.

### 4.3 Per-Joint Feature Encoding

Each landmark is stored as a 3-tuple per frame: `(x, y, detection_state)`. Two iterations of this encoding were implemented:

**Initial implementation:** the third channel stored MediaPipe's raw `visibility` confidence score (a continuous float in [0, 1]).

**Corrected implementation:** the third channel was changed to a **binary detection flag** (1.0 if the joint was detected in that frame, 0.0 otherwise). This correction was necessitated by an identified flaw: the raw confidence score encodes detector uncertainty driven by extraneous factors (lighting, camera angle, occlusion) rather than information relevant to sign identity. Using it as a model input channel risked the model learning spurious correlations between lighting conditions and sign labels rather than the signs themselves.

### 4.4 Brightness Enhancement (CLAHE)

Empirical inspection of sample videos revealed a systematic lighting issue: average frame brightness across sampled videos measured approximately 60/255, substantially below the 120–180 range typically associated with reliable pose detection. This directly correlated with detection failures — nine word classes (`3aqd`, `hadsa`, `harara`, `jurh`, `kasr`, `kobri`, `oddam`, `tabib`, `yemshe`) exhibited **zero valid hand detections** across all constituent videos in the initial extraction pass.

To address this, **Contrast Limited Adaptive Histogram Equalization (CLAHE)** was applied to the L-channel of each frame (in LAB color space) immediately prior to MediaPipe processing:

```python
def enhance_frame(frame, clip_limit=3.0, tile_size=(8, 8)):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    enhanced = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
```

CLAHE was selected over global histogram equalization because it operates on local tiles (8×8 grid), boosting contrast in underexposed regions without saturating already well-lit areas of the frame.

In conjunction with this fix, two additional extraction parameters were adjusted:

| Parameter | Original | Revised | Rationale |
| :---- | :---- | :---- | :---- |
| MediaPipe model complexity | 1 | 2 | Higher-fidelity pose model at increased computational cost (~40% slower extraction) |
| Detection confidence threshold | 0.5 | 0.4 | More permissive threshold to recover marginal detections in low-contrast frames |

### 4.5 Extraction Results

The full corpus of 5,634 videos was processed with a 100% success rate (0 unreadable/failed videos). Total extraction runtime was approximately 5 hours 11 minutes for the initial pass (model complexity 1) and approximately 6–7 hours for subsequent passes using model complexity 2.

---

## 5. Skeleton Normalization

### 5.1 Anchor Point Selection — A Critical Correction

The initial normalization strategy centered each frame's skeleton on the **hip midpoint** (mean of landmarks 23 and 24), scaling by torso height (distance from hip midpoint to shoulder midpoint). This is a standard convention in general human action recognition datasets (e.g., NTU RGB+D), where full-body framing is typical.

**This convention was identified as inappropriate for this dataset.** Because all recordings were captured via front-facing (selfie) camera with upper-body framing, hip landmarks are frequently positioned at the bottom edge of the frame or entirely outside it. When a landmark is not visually present, MediaPipe extrapolates its position using its internal body model rather than reporting a true absence — producing a position estimate, but one substantially less reliable than a directly observed landmark.

Empirical analysis demonstrated that hip-anchor positional error scaled inversely with hip visibility confidence, with low-visibility signers exhibiting anchor instability on the order of ±0.035 normalized units across frames — meaning the coordinate origin itself was unstable for a significant portion of the dataset, independent of any actual signer movement.

**Corrected approach:** the anchor point was changed to the **shoulder midpoint** (mean of landmarks 11 and 12), with scale computed as the **Euclidean distance between the two shoulder landmarks** (shoulder width) rather than torso height. Shoulders are reliably within frame for upper-body selfie recordings, yielding substantially more stable anchor estimates (empirically, error reduced to approximately ±0.002 units — a 25× improvement in stability).

```python
def normalize(skel):
    """Shoulder-centred, shoulder-width-scaled normalization."""
    for t in range(len(skel)):
        f = skel[t]
        l_sh, r_sh = f[L_SHOULDER, :2], f[R_SHOULDER, :2]
        anchor = (l_sh + r_sh) / 2.0
        scale = np.linalg.norm(l_sh - r_sh) + 1e-6
        skel[t, :, 0] = (f[:, 0] - anchor[0]) / scale
        skel[t, :, 1] = (f[:, 1] - anchor[1]) / scale
    skel[:, :, :2] = np.clip(skel[:, :, :2], -3.0, 3.0)
    return skel
```

The coordinate clipping range was correspondingly widened from [-2, 2] to [-3, 3], since hand landmarks can extend approximately 2.5–3× the shoulder-width unit from the anchor point during natural signing motion — a wider reach than is typical relative to torso-height scaling.

### 5.2 Missing Joint Imputation

A secondary issue was identified downstream of the anchor correction: when MediaPipe failed to detect a hand in a given frame, all 21 corresponding joint coordinates defaulted to `(0, 0)`. Following normalization (anchor subtraction), these zero-coordinates resolve to the anchor point itself — meaning an *undetected* hand becomes indistinguishable from a hand *positioned exactly at the shoulder midpoint*, a false and misleading signal for the model.

This was corrected via **forward-fill imputation**: for each joint independently, any frame where the joint's detection flag is 0 has its position copied from the most recent frame in which that joint was detected. For leading frames preceding the first valid detection (no prior frame to copy from), a backward-fill from the first valid detection is applied.

```python
def forward_fill_missing(skel):
    for v in range(skel.shape[1]):
        detected = np.where(skel[:, v, 2] > 0)[0]
        if len(detected) == 0:
            continue
        last_pos = None
        for t in range(skel.shape[0]):
            if skel[t, v, 2] > 0:
                last_pos = skel[t, v, :2].copy()
            elif last_pos is not None:
                skel[t, v, :2] = last_pos
        first = detected[0]
        if first > 0:
            skel[:first, v, :2] = skel[first, v, :2]
    return skel
```

The binary detection flag (Section 4.3) is preserved unchanged through this process — the model retains explicit information about which positions are imputed versus directly observed.

---

## 6. Temporal Normalization

### 6.1 Sequence Length Standardization

Source video lengths varied from 49 to 96 frames (0.5–4.1 seconds at 23–60 fps). CTRGCN-style architectures require fixed-length input sequences. Sequence length standardization was performed via **linear interpolation**:

```python
def resample(skel, T):
    src = skel.shape[0]
    if src == T:
        return skel
    idx = np.linspace(0, src - 1, T)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, src - 1)
    alpha = (idx - lo)[:, None, None]
    return skel[lo] * (1 - alpha) + skel[hi] * alpha
```

The target frame count was set to **80 frames**, revised upward from an initial value of 64. This revision was made because, at 64 frames, longer source videos (up to 96 frames / 4.1 seconds) underwent approximately 33% temporal compression, disproportionately discarding motion detail for slower-paced signers. Eighty frames was selected as a value that preserves substantially more temporal resolution while remaining computationally tractable for sequence model training.

### 6.2 Velocity Channel Augmentation

Two additional channels were appended to the per-joint feature representation, encoding frame-to-frame positional change:

```python
def add_velocity(skel):
    """Input (T, 75, 3) -> Output (T, 75, 5): x, y, flag, dx, dy"""
    vel = np.zeros((skel.shape[0], skel.shape[1], 2), dtype=np.float32)
    vel[1:, :, 0] = skel[1:, :, 0] - skel[:-1, :, 0]
    vel[1:, :, 1] = skel[1:, :, 1] - skel[:-1, :, 1]
    return np.concatenate([skel, vel], axis=2)
```

**Rationale:** static positional data alone cannot distinguish between signs that share similar hand configurations but differ in motion trajectory (e.g., a hand moving upward versus the same hand moving laterally, captured at a single frame, may appear similar; the velocity vector disambiguates them). Velocity is computed as the final step in preprocessing, after all spatial transformations (normalization, augmentation) have been applied, ensuring the derivative is always consistent with final joint positions.

### 6.3 Final Feature Tensor

The complete per-sample feature tensor has shape `(80, 75, 5)`, with channel semantics:

| Channel index | Content |
| :---- | :---- |
| 0 | x position (shoulder-centred, shoulder-width-normalized) |
| 1 | y position (shoulder-centred, shoulder-width-normalized) |
| 2 | binary detection flag |
| 3 | dx (frame-to-frame x velocity) |
| 4 | dy (frame-to-frame y velocity) |

For export to a CTRGCN-style model, this is transposed to `(C, T, V, M) = (5, 80, 75, 1)`.

---

## 7. Data Augmentation

### 7.1 Motivation

Given the class distribution described in Section 2.1, augmentation was required to provide sufficient training signal for under-represented classes — particularly the 86 Group 1 words, some with as few as one or two source videos. The augmentation target was set uniformly at **20 samples minimum per class** (later raised to 60 in a subsequent training configuration), with augmentation intensity scaled by tier to compensate for the more limited source diversity available to Group 1 and Group 2 classes.

### 7.2 Augmentation Techniques

All augmentation operations are applied to normalized skeleton coordinates (not raw pixels), and operate prior to final temporal resampling and velocity computation, ensuring the derived velocity channels remain physically consistent with the augmented trajectory.

| Technique | Group 1 parameters | Group 2/3 parameters | Effect simulated |
| :---- | :---- | :---- | :---- |
| Gaussian joint noise | σ = 0.007 | σ = 0.004 | Minor pose detection jitter |
| Rotation (xy-plane) | ±15° | ±8° | Camera angle variation |
| Uniform scale | 0.85–1.15× | 0.92–1.08× | Signer distance from camera |
| Horizontal flip | 60% probability | 40% probability | Left-handed vs. right-handed signing |
| Speed jitter | ±25% | ±15% | Natural variation in signing pace |
| Frame drop | 40% probability, ~10% of frames | 20% probability, ~10% of frames | Transient occlusion |

The horizontal flip operation requires coordinated transformation beyond simple x-axis mirroring: the left-hand and right-hand joint blocks (indices 33–53 and 54–74) are swapped, and all bilaterally symmetric body joint pairs (e.g., left/right shoulder, left/right elbow) are exchanged, to maintain anatomical consistency in the mirrored skeleton.

### 7.3 Removed Technique: Temporal Reversal

An initial augmentation configuration included **temporal sequence reversal** (playing the joint trajectory backward in time) with 30–50% application probability depending on tier. This technique is common in general action recognition augmentation pipelines, where many actions remain physically plausible when reversed.

**This technique was identified as fundamentally unsuitable for sign language data and removed.** Arabic Sign Language, like other sign languages, encodes meaning partially through the *direction* of hand motion — a sign meaning "give" (hand moving away from the body toward a recipient) reversed in time produces a trajectory resembling "take" (hand moving toward the body), or in many cases, no valid sign at all. Applying temporal reversal during augmentation was determined to have introduced systematically mislabeled training examples for a substantial fraction of augmented samples, representing a direct source of label noise in earlier pipeline iterations.

### 7.4 Augmentation Outcomes

| Metric | Before augmentation | After augmentation |
| :---- | :---- | :---- |
| Total training samples | ~4,600 (varies by pipeline version) | 7,435 (5,634 original + augmented) |
| Minimum samples per class | 1 | 20 (pipeline-enforced floor) |
| Classes below 5 samples | 86 | 0 |
| Classes below 10 samples | 114 | 0 |
| Augmented samples generated | — | 2,386 |

Augmentation was applied **exclusively to the training partition**. Validation and test partitions retain only original, unaugmented recordings, to ensure evaluation metrics reflect genuine model generalization rather than memorization of near-duplicate augmented variants of training samples.

---

## 8. Dataset Splitting Strategy

### 8.1 Initial Approach: Signer-Based Holdout

The first split strategy partitioned the dataset by signer identity, designating signers 22 and 23 as a held-out test set and signers 20 and 21 as a held-out validation set, with all remaining signers used for training. This strategy directly tests whether the model generalizes to **entirely unseen individuals** — a strong and conservative evaluation standard.

**Limitation identified:** because individual signers did not record every one of the 408 word classes, this split strategy produced highly incomplete class coverage in validation and test partitions — validation covered only 237 of 408 classes, and test covered only 91 of 408 classes. Eighty-six Group 1 words (single-signer or near-single-signer classes) were entirely absent from both partitions by construction.

Model evaluation under this split produced an overall Top-1 accuracy of 49.75% (Top-5: 69.43%), which on closer inspection proved to be a **misleading aggregate metric**: per-class mean accuracy was only 7.47%, with 74 of the 91 represented test classes scoring exactly 0%. Diagnostic analysis confirmed this was not solely attributable to model underperformance, but partly to the structural inadequacy of the evaluation set itself — many of the 0%-scoring classes had only a single test sample, where one incorrect prediction guarantees a 0% per-class score regardless of underlying model competence on that class.

### 8.2 Revised Approach: Per-Class 80/10/10 Split

The split strategy was revised to a **per-class stratified split**: for each of the 408 word classes independently, 80% of its available real (non-augmented) video samples were allocated to training, 10% to validation, and 10% to test, with all 19 signers pooled together (i.e., no signer-identity holdout). A fixed random seed was used to ensure split reproducibility.

This revised strategy answers a different, narrower evaluation question than the signer-holdout approach: rather than "can the model recognize signs from an individual it has never observed at all," it tests "can the model recognize signs from signers it has seen demonstrating other words." This is judged the appropriate evaluation standard for the target application, in which users are expected to be enrolled or otherwise represented within the training population, rather than the system being deployed against entirely anonymous, unseen signers.

Two additional procedural safeguards were applied:

1. **Augmentation strictly post-split.** Augmented samples are generated only from the training partition's real videos, after the train/val/test split has been finalized. An earlier configuration generated augmented samples prior to splitting, resulting in near-duplicate augmented copies of the same source video appearing in both training and validation partitions — producing artificially inflated validation accuracy (98% in one diagnostic run) that did not reflect genuine generalization.  
2. **Automated leakage verification.** A leakage check is run at training time, comparing L2-norm-filtered candidate pairs between training and validation/test partitions for near-exact duplicates, confirming no augmented-original pairs have crossed the split boundary.

### 8.3 Split Outcomes

| Partition | Samples | Classes represented | Contains augmented samples |
| :---- | :---- | :---- | :---- |
| Train | 5,719 (v1) / variable by config | 408 / 408 | Yes |
| Validation | 1,184 (v1) | 237 / 408 (signer-holdout) | No |
| Test | 532 (v1) | 91 / 408 (signer-holdout) | No |

Under the revised per-class 80/10/10 strategy, all partitions achieve full 408-class coverage by construction, eliminating the structural evaluation gaps present in the signer-holdout configuration.

---

## 9. Quality Filtering

A quality gate was applied based on joint detection completeness, evaluated independently for hand and body landmark groups:

```python
def quality_ok(skel, min_hand=0.4, min_body=0.25):
    left_detected = (skel[:, 33:54, 2] > 0).any(axis=1)
    right_detected = (skel[:, 54:75, 2] > 0).any(axis=1)
    hand_rate = (left_detected | right_detected).mean()
    if hand_rate < min_hand:
        return False
    body_rate = (skel[:, :33, 2] > 0).mean()
    return body_rate >= min_body
```

A sample is rejected if fewer than 40% of frames have at least one hand detected, or fewer than 25% of frames have adequate body landmark detection. This filter is applied both during augmentation source selection and, in the corrected pipeline version, during final dataset export for all samples (original and augmented alike) — an earlier version applied this filter only during augmentation, allowing low-quality original videos to pass directly into the training/validation/test arrays unchecked.

Nine word classes (`3aqd`, `hadsa`, `harara`, `jurh`, `kasr`, `kobri`, `oddam`, `tabib`, `yemshe`) had zero samples pass quality filtering even after CLAHE enhancement, indicating these specific recordings have hand visibility issues not attributable to lighting alone (e.g., signer positioning, occlusion, or camera framing). These classes remain in the training set using whatever marginal data is available, are explicitly flagged in the pipeline's generated report, and receive elevated class weighting (Section 10) to partially compensate for their reduced representation.

---

## 10. Class Weighting

To further mitigate the residual effects of class imbalance during model training, an inverse-frequency class weight array is computed from the final training partition:

```python
def compute_class_weights(train_df, class2idx, final_dir):
    counts = np.ones(len(class2idx), dtype=np.float32)
    for word, grp in train_df.groupby("word"):
        counts[class2idx[word]] = len(grp)
    w = 1.0 / counts
    for word, idx in class2idx.items():
        if tier_map.get(word) == 1:
            w[idx] *= 2.0   # additional boost for Group 1 classes
    w /= w.sum()
    return w
```

Group 1 classes receive an additional 2× multiplier beyond standard inverse-frequency weighting, reflecting their structurally limited data availability. This weight array is intended for direct use in the downstream model's loss function (e.g., `nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)`).

---

## 11. Output Specification

The finalized preprocessing pipeline produces the following artifacts:

| File | Shape / Format | Description |
| :---- | :---- | :---- |
| `train_data.npy` | (N_train, 5, 80, 75, 1) | Training feature tensors |
| `train_labels.npy` | (N_train,) int64 | Training class labels |
| `val_data.npy` | (N_val, 5, 80, 75, 1) | Validation feature tensors |
| `val_labels.npy` | (N_val,) int64 | Validation class labels |
| `test_data.npy` | (N_test, 5, 80, 75, 1) | Test feature tensors |
| `test_labels.npy` | (N_test,) int64 | Test class labels |
| `classes.json` | JSON | Ordered list of 408 class names, index-aligned to labels |
| `class_weights.npy` | (408,) float32 | Inverse-frequency class weights for loss weighting |
| `preprocessing_report.json` | JSON | Full per-class statistics, tier assignments, and pipeline metadata |

Channel semantics for all `*_data.npy` arrays: `[x, y, detection_flag, dx, dy]`, as detailed in Section 6.3.

---

## 12. Summary of Identified Issues and Corrections

The following table consolidates every methodological issue identified during pipeline development.

| # | Issue | Impact | Correction |
| :---- | :---- | :---- | :---- |
| 1 | Duplicate folders from inconsistent transliteration | 13 words under-counted | Manually merged folders, verified no filename collisions |
| 2 | Single-underscore filename separator | 45 videos invisible to manifest builder | Automated rename with double-application guard |
| 3 | Windows duplicate file copies | 15 redundant files | Pattern-matched and deleted |
| 4 | Folder/filename label mismatch | 12 folders, ambiguous labeling | Folder name adopted as authoritative label |
| 5 | Low frame brightness (~60/255) | 9 classes with zero valid hand detections | CLAHE contrast enhancement pre-MediaPipe |
| 6 | Hip-based normalization anchor | Anchor instability ±0.035 units (hips often out-of-frame) | Shoulder-midpoint anchor, shoulder-width scale |
| 7 | Raw visibility score as model feature | Model conflates lighting confidence with sign identity | Replaced with binary detection flag |
| 8 | Undetected joints defaulting to (0,0) | False signal — appears as detection at anchor point | Forward/backward-fill imputation from nearest valid frame |
| 9 | Quality filter not applied to original samples at export | Low-quality originals entering train/val/test unchecked | Filter applied uniformly to all samples at export |
| 10 | Temporal sequence reversal augmentation | Label corruption — directional signs reversed produce wrong/invalid signs | Augmentation technique removed entirely |
| 11 | Fixed 64-frame temporal resampling | Up to 33% compression of longer sequences | Increased to 80 frames |
| 12 | Signer-holdout split producing incomplete class coverage | Validation/test covered only 58%/22% of classes; per-class accuracy 7.47% despite 49.75% aggregate accuracy | Revised to per-class 80/10/10 stratified split |
| 13 | Augmentation applied prior to splitting | Near-duplicate leakage between train and validation partitions | Augmentation restricted to post-split training data only, with automated leakage verification |

---

## 13. Final Model Performance

Following all corrections described above, the preprocessed dataset was used to train a Transformer-encoder + Bidirectional LSTM hybrid classifier (294-dimensional dynamic feature representation per frame, derived from hand shape, hand-to-chest distance, and hand velocity). Final evaluation on the held-out per-class test partition (703 samples) yielded:

| Metric | Result |
| :---- | :---- |
| Top-1 accuracy | 85.35% (600/703 correct) |
| Top-5 accuracy | 92.32% (649/703 in top 5) |
| Mean confidence when correct | 88.6% |
| Mean confidence when incorrect | 45.5% |
| Accuracy at ≥80% confidence threshold | 96.4% |

The substantial confidence gap between correct and incorrect predictions (43 percentage points) supports the use of a confidence-based rejection threshold in downstream application deployment: predictions below 80% confidence may be flagged as "not recognized" rather than presented as a potentially incorrect classification, which is the appropriate failure mode for a user-facing translation system.
