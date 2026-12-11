# VLM-based Bronchoscopic Video Auto Labeling

Frame-level labeling model for white-light bronchoscopy (WLB), built by post-training a vision-language model (VLM) with LoRA and a small multitask head. For every frame it predicts:

| Output | Kind | Classes |
| --- | --- | --- |
| `lesion` | binary | visible airway lesion yes / no |
| `location` | single label, softmax | 13 airway locations |
| `types` | multi-label, sigmoid | 5 merged lesion types |

This repository is the frame-level core of a video auto-labeling pipeline: a video is sampled at about 1 frame per second, each frame is labeled by this model, consecutive frames with the same labels become segments, and anything flagged as abnormal goes to human review. The video segmentation and review app are application-level and are not part of this release.

> **Research code, not a medical device.** The model has not been clinically validated and must not be used for diagnosis.

---

## Contents

- [Task and label taxonomy](#task-and-label-taxonomy)
- [Datasets](#datasets)
- [Label merging rules](#label-merging-rules)
- [Patient-level split](#patient-level-split)
- [Model and training](#model-and-training)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Data layout (not included in this repository)](#data-layout-not-included-in-this-repository)
- [Video labeling](#video-labeling)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [References](#references)

---

## Task and label taxonomy

**13 airway locations**

`larynx`, `trachea`, `main_carina`, `right_main_bronchus`, `left_main_bronchus`, `right_upper_lobe`, `right_secondary_carina` (RUL / bronchus intermedius spur), `bronchus_intermedius`, `right_middle_lobe`, `right_lower_lobe`, `left_upper_lobe` (including lingula), `left_secondary_carina` (LUL / LLL spur), `left_lower_lobe`.
Segmental names (B1 to B10) roll up to their lobe.

**5 merged lesion types**

`tumor_suspicious`, `stenosis_compression`, `mucosal_inflammation`, `secretion`, `bleeding`.

**Lesion (yes/no)** is yes when the frame has `tumor_suspicious`, `stenosis_compression` or `mucosal_inflammation`. Secretion or bleeding alone is a finding, not a lesion.

The full taxonomy and every mapping table live in [`src/frame_multitask/taxonomy.py`](src/frame_multitask/taxonomy.py) and are written to `taxonomy.json` next to the manifest.

## Datasets

Three public WLB datasets are combined. Each one annotates only some of the three targets; a target that a source does not annotate is stored as **unknown** and masked out of the loss and the metrics, so all three train together.

| Dataset | Source | What it annotates | Used for |
| --- | --- | --- | --- |
| **BERD** (Bronchoscopy Examination Report Dataset) | Luo et al., *Sci. Data* 2026 [[1]](#references); [code](https://github.com/lxj22/BERD), data on Science Data Bank ([10.57760/sciencedb.28018](https://doi.org/10.57760/sciencedb.28018)) | 6,330 images from 3,692 patients; per-image finding tags (neoplasm, mass, narrow, congested, sputum, blood, ...), free-text anatomical location, `patient_id`, official train/test split with no patient overlap | lesion, all 5 types, location |
| **BM-BronchoLC** | *Sci. Data* 2024 [[2]](#references) (Bach Mai Hospital; data on figshare) | Polygons for 10 airway landmarks and 8 lesion classes; 106 lung cancer and 102 non lung cancer patients | lesion, 3 of 5 types, location |
| **BI2K** | Sun et al., *J. Adv. Res.* 2025 [[3]](#references) (Harbin Medical University Cancer Hospital) | 2,900 images from 615 cases, classed normal (1,350) / benign lesion (600) / malignant lesion (950) | lesion, `tumor_suspicious` (malignant) |

The datasets are **not** redistributed here. Obtain each one from its original authors under its own license and cite the original papers.

## Label merging rules

**Lesion types (merged by clinical meaning)**

| Merged type | BERD tags | BM-BronchoLC classes | BI2K |
| --- | --- | --- | --- |
| `tumor_suspicious` | neoplasm, mass, nodules, necrotic, infiltration changes, rough | Tumor, Mucosal infiltration, Vascular growth | malignant |
| `stenosis_compression` | narrow, external pressure | Stenosis | – |
| `mucosal_inflammation` | congested, edematous | Mucosal erythema, Mucosal edema of carina | – |
| `secretion` | sputum | not annotated (unknown) | unknown |
| `bleeding` | blood | not annotated (unknown) | unknown |

Other rules:

- BM-BronchoLC *Anthracosis* counts as lesion = yes, with no merged type.
- BI2K *normal* → lesion = no and the three lesion-defining types = 0. *Benign* → lesion = yes, types unknown. *Malignant* → lesion = yes, `tumor_suspicious` = 1, other types unknown.
- BERD images whose tags mix `normal` with a finding are dropped as contradictory, as are images whose tags map to no merged type.

**Location**

- **BERD**: the free-text `location` field (several hundred spellings) is normalized by ordered regular-expression rules in `normalize_berd_location`. Ambiguous text (for example "main bronchus" with no side), post-surgical sites (stump, anastomosis), stents, fistulas and tubes are left unknown.
- **BM-BronchoLC**: if the main carina is annotated, `main_carina`; RUL + intermediate bronchus together → `right_secondary_carina`; LUL + LLL together → `left_secondary_carina`; vocal cords → `larynx`; otherwise the landmark with the largest total polygon area.
- **BI2K**: no location (unknown).

## Patient-level split

No patient appears in more than one split; the builder checks this and refuses to write the manifest otherwise.

- **BERD**: the official test set stays test. Validation = 15 % of training patients (seed 2026).
- **BM-BronchoLC**: 70 / 15 / 15 by patient within each cohort (seed 2027).
- **BI2K**: a frozen grouped split (`bi2k_grouped_v2.csv`) built earlier by image directory group. The dataset does not expose patient identity, so these groups are the best available proxy.

Dataset version `frame_multitask_v1` (frames resized to a 512 px longest side):

| Split | BERD frames (patients) | BM-BronchoLC frames (patients) | BI2K frames (groups) | Total frames |
| --- | --- | --- | --- | --- |
| train | 4,789 (2,864) | 1,856 (146) | 2,026 (326) | 8,671 |
| validation | 857 (506) | 343 (31) | 446 (70) | 1,646 |
| test | 298 (175) | 407 (31) | 428 (70) | 1,133 |

The manifest is frozen: rebuilding with the same inputs gives byte-identical output, and a different result is refused unless the version name changes.

## Model and training

**Architecture**

- Backbone: Qwen2.5-VL-3B-Instruct (baseline, reported below) or Qwen3-VL-8B-Instruct, loaded in BF16.
- LoRA (r = 16, alpha = 32, dropout 0.05) on the language layers (attention q/k/v/o and MLP) and on the vision transformer blocks.
- Input: one frame plus a fixed prompt, *"Assess this white-light bronchoscopy frame: is there a visible airway lesion, which airway location is shown, and which lesion types are present?"*
- Features: the last prompt-token hidden state concatenated with the mean hidden state over image tokens.
- Head: LayerNorm → Dropout → Linear(2H → 1024) → GELU → Dropout, then three linear outputs (1 / 13 / 5).

**Loss**: lesion BCE with `pos_weight`; location cross-entropy with class weights and label smoothing 0.05; types masked BCE with per-type `pos_weight`. Weights are the square root of the class imbalance in the training split, clipped. Each term only uses frames where its label is known.

**Optimization**: AdamW (LoRA lr 1e-4, head lr 1e-3 with weight decay 0.01), cosine schedule with 3 % warmup, micro-batch 8 × gradient accumulation 2, 5 epochs, gradient checkpointing, gradient clipping 1.0. Augmentation: small affine, color jitter and blur; **no flips**, since they swap left and right airway anatomy.

**Model selection and thresholds**: after each epoch the validation split is scored by the mean of lesion F1, location macro F1 and lesion-type macro F1; the best epoch is kept. Two thresholds per binary output are calibrated on validation: the best-F1 threshold and a high-precision threshold (lowest threshold reaching precision 0.90). The location head gets a confidence cutoff that defines a "confident" subset.

**Hardware**: a GPU with native BF16 (L4 is enough for the 3B model; A100 recommended for 8B). Training saves a mid-epoch checkpoint every 15 minutes and resumes automatically, which makes it robust to Colab disconnects.

## Results

Qwen2.5-VL-3B + LoRA r16, best epoch 5, **test split, 1,133 frames**. "High-P" is the operating point calibrated for precision 0.90 on validation.

**Lesion (yes/no)**

| Test subset | n | AUROC | F1 | Precision / Recall at best-F1 | Precision / Recall at high-P |
| --- | --- | --- | --- | --- | --- |
| All sources | 1,133 | **0.952** | **0.892** | 0.869 / 0.915 | 0.901 / 0.851 |
| BERD | 298 | 0.858 | 0.856 | 0.830 / 0.885 | 0.846 / 0.786 |
| BM-BronchoLC | 407 | 0.946 | 0.839 | 0.812 / 0.868 | 0.870 / 0.775 |
| BI2K | 428 | 0.983 | 0.949 | 0.934 / 0.966 | 0.957 / 0.944 |

**Location (13 classes, 629 test frames with a known location)**

| Top-1 | Top-2 | Macro F1 | Confident subset: coverage / accuracy |
| --- | --- | --- | --- |
| **0.725** | 0.830 | 0.629 | 0.62 / 0.89 |

Per-class F1 (support): larynx 0.90 (38), trachea 0.76 (51), main carina 0.88 (106), right main bronchus 0.10 (14), left main bronchus 0.53 (27), right upper lobe 0.68 (37), right secondary carina 0.85 (70), bronchus intermedius 0.38 (27), right middle lobe 0.53 (35), right lower lobe 0.55 (53), left upper lobe 0.62 (29), left secondary carina 0.88 (100), left lower lobe 0.50 (42). Carinas and the larynx are reliable; most errors are between neighboring segments (bronchus intermedius ↔ right lower lobe, right ↔ left lower lobe).

**Lesion types (macro AUROC 0.90, macro F1 0.65)**

| Type | Positives / known | AUROC | F1 | High-P precision / recall |
| --- | --- | --- | --- | --- |
| `tumor_suspicious` | 294 / 1,045 | **0.960** | 0.817 | 0.934 / 0.527 |
| `stenosis_compression` | 79 / 900 | 0.914 | 0.497 | 0.750 / 0.038 |
| `mucosal_inflammation` | 172 / 900 | 0.907 | 0.674 | 0.900 / 0.105 |
| `secretion` | 78 / 298 | 0.790 | 0.538 | 0.905 / 0.244 |
| `bleeding` | 26 / 298 | 0.932 | 0.741 | 1.000 / 0.308 |

## Repository layout

```
.
├── README.md
├── pyproject.toml / requirements.txt
├── src/frame_multitask/
│   ├── taxonomy.py        # 13 locations, 5 types, all source → taxonomy mapping rules
│   ├── paths.py           # project root (Drive on Colab), local staging dirs
│   ├── build_dataset.py   # CLI: stage sources, merge labels, split by patient, write manifest + images.tar
│   ├── data.py            # manifest reader, FrameDataset (augmentation), processor collator
│   ├── model.py           # backbones, LoRA targets, FrameClassifier head, model loading
│   ├── losses.py          # masked multitask loss
│   ├── metrics.py         # AUROC, F1, threshold calibration, evaluation report (numpy only)
│   ├── train.py           # CLI: training with epoch + mid-epoch checkpoints and auto-resume
│   ├── evaluate.py        # CLI: test-set evaluation of the best epoch
│   ├── video_preview.py   # CLI: 1 fps frame predictions on a video (no ground truth)
│   ├── anatomy.py         # airway adjacency graph, HMM transitions, Viterbi / forward-backward
│   ├── temporal.py        # sliding-window voting, per-second rows, segment merging, consistency stats
│   ├── video_label.py     # CLI: FOV crop, quality-checked sampling, frame model (+TTA / ensemble), constrained decoding
│   ├── tta_eval.py        # CLI: test-split check of TTA / ensemble variants, per-variant thresholds
│   └── review_app.py      # Gradio app: review / edit / merge labels, export time ranges for 3DGS
├── notebooks/
│   ├── 19_Frame_Multitask_Dataset.ipynb   # Colab notebook that built frame_multitask_v1
│   ├── 20_Frame_Multitask_LoRA.ipynb      # Colab notebook that trained and evaluated the reported model
│   └── 21_Video_Labeling.ipynb            # Colab notebook: label whole videos with anatomy constraints
└── tests/                 # CPU unit tests (taxonomy rules, metrics, dataset builder on synthetic data)
```

The notebooks are the versions that produced the reported results (outputs cleared, and the sample video path in the last cell replaced by a placeholder). The `src/` package is the same logic organized as importable modules with command-line entry points.

## Data layout (not included in this repository)

No images, videos, annotations, manifests, model weights or checkpoints are committed; `.gitignore` blocks them. The code expects one **project root**: on Colab the Google Drive folder `/content/drive/MyDrive/VLM`, elsewhere the folder in `$VLM_ROOT` (or `--project-root`).

```
<project root>/                                   # Colab: /content/drive/MyDrive/VLM
├── colab_migration/
│   └── berd_data.tar  (or berd_data.tar.part00, .part01, ...)    # BERD: annotations/dataset_{train,test}.json + images/
├── data/bronchoscopy/
│   ├── BERD/dataset/                             # fallback if the tar is absent
│   ├── BM-BronchoLC/
│   │   ├── Lung_cancer.zip                       # labels.json, annotation.json, objects.json, imgs/<patient>/<video>/*.png
│   │   └── Non_lung_cancer.zip
│   ├── BI2K/
│   │   ├── BI2K_3.zip                            # preferred: one archive
│   │   └── BI2K_3/{0,1,2}/<group>/*.jpg          # or the extracted folder (0 normal, 1 benign, 2 malignant)
│   └── processed/
│       ├── bi2k_grouped_v2.csv                   # frozen BI2K split: image_path, source_label, split, group
│       └── frame_multitask_v1/                   # written by build_dataset
│           ├── manifest.csv                      # one row per frame: uid, source, split, patient, image, targets
│           ├── taxonomy.json                     # taxonomy and mapping tables
│           ├── summary.json                      # counts per source and split
│           └── images.tar                        # images/<source>/<uid>.jpg, 512 px longest side
├── models/
│   ├── Qwen2.5-VL-3B-Instruct/                   # downloaded from Hugging Face on first run
│   └── Qwen3-VL-8B-Instruct/
└── runs/
    └── frame_multitask_v1_<backbone>_r16/        # written by train / evaluate
        ├── epoch_XX/                             # LoRA adapter, head.pt, state.pt (newest + best kept)
        ├── partial_a/, partial_b/                # mid-epoch checkpoints (deleted after each epoch)
        ├── metrics_validation.json               # best epoch, validation metrics, thresholds
        ├── metrics_test.json, cutoffs.json, predictions_test.csv
```

**Local staging.** Reading thousands of small files through the Google Drive mount can stall, so large archives are copied and extracted to local disk first and only local files are read afterwards:

| Local path (Colab) | Contents | Created by |
| --- | --- | --- |
| `/content/frame_cache/source/{berd,bm/<cohort>,bi2k}/` | extracted source datasets (a `.done` marker makes it resumable) | `build_dataset` |
| `/content/frame_cache/frame_multitask_v1/images/` | resized frames before they are packed into `images.tar` | `build_dataset` |
| `/content/frame_multitask_v1/images/` | `images.tar` extracted for training | `train`, `evaluate` |

Outside Colab the staging root is `$VLM_WORK` (default `<project root>/tmp_frame_cache`), and `--local-root` sets where `images.tar` is extracted.

**Qwen3-VL-8B, test-time augmentation and ensemble** (same test split; thresholds calibrated on validation for each variant, [`tta_eval`](src/frame_multitask/tta_eval.py))

| Variant | Lesion AUROC | Lesion F1 | High-P precision / recall | Location top-1 | Location macro F1 | Types macro AUROC | `tumor_suspicious` high-P recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-VL-3B | 0.952 | 0.888 | 0.901 / 0.851 | 0.722 | 0.627 | 0.901 | 0.531 |
| Qwen3-VL-8B | 0.958 | **0.889** | **0.916** / 0.840 | 0.733 | 0.654 | 0.904 | **0.633** |
| Qwen3-VL-8B + TTA | 0.959 | 0.888 | 0.908 / 0.851 | 0.736 | 0.662 | 0.905 | 0.622 |
| 8B + 3B average | **0.960** | 0.886 | 0.896 / **0.875** | 0.744 | 0.663 | 0.909 | **0.633** |
| 8B + 3B average + TTA | **0.960** | 0.885 | 0.912 / 0.858 | **0.750** | **0.673** | **0.912** | 0.622 |

TTA views: original, centre zoom 0.88, horizontal flip (flip used for lesion and types only). The 8B backbone and the ensemble mainly help location; lesion metrics move by less than the sampling noise of a 1,133-frame test set. The video labeler uses the 8B + 3B + TTA variant (best mean of lesion AUROC, lesion F1 and location macro F1).

**BI2K held-out test images only** (428 images, 233 with a lesion, 70 image-directory groups; never used for training, epoch selection or thresholds). F1 at the best-F1 threshold from validation; 95 % interval from a group-level bootstrap.

| Variant | AUROC | F1 (95 % CI) | Precision / Recall | Accuracy |
| --- | --- | --- | --- | --- |
| Qwen2.5-VL-3B | 0.983 | 0.949 | 0.934 / 0.966 | 0.944 |
| Qwen3-VL-8B | 0.989 | **0.958** (0.931–0.979) | 0.946 / 0.970 | 0.953 |
| 8B + 3B average + TTA | **0.990** | 0.951 (0.917–0.976) | 0.941 / 0.961 | 0.946 |

For reference, the BI2K paper reports F1 0.977 (MARN) and 0.911 (ResNet) for normal vs lesion with a random 6:2:2 image-level split; our split keeps image directories together and the model is trained jointly on three datasets, so the numbers are not directly comparable.

## Video labeling

`video_label` turns the frame model into a video labeler (notebook 21). For every second it outputs a **location**, **lesion yes/no** and **review suggested yes/no** (with reasons) plus lesion types, and merges adjacent seconds with identical labels into one row. Priority: location first, then lesion, then lesion types. There is no video ground truth yet, so the output is for review, consistency statistics and manual spot checks.

1. **Field-of-view crop.** The endoscope image is located from the median of a few frames (bright area, rows / columns that are mostly bright) and cut out of the black frame and on-screen text, so frames look like the cropped training images.
2. **Sampling and quality check.** 4 samples per second by default. A sample that is too dark, over-exposed or blurred (relative to the video's median sharpness) is replaced by the best neighbouring frame (±4 frames); if none is usable it is marked unusable and carries no evidence.
3. **Frame model.** One run or several averaged (`--ensemble`), optionally averaged over test-time augmentation views (`--tta light`: original, centre zoom, horizontal flip; the flip is used for lesion and types only, never for location). [`tta_eval`](src/frame_multitask/tta_eval.py) measures each variant on the frame test split and calibrates its thresholds on validation (`--cutoffs`).
4. **Location: HMM over an airway adjacency graph, decoded with Viterbi** ([`anatomy.py`](src/frame_multitask/anatomy.py)). The 13 locations are the states. Between two samples the scope can stay, move one hop, or (rarely) two hops; farther jumps have probability 0, so for example `right_upper_lobe → left_upper_lobe` must pass through the right main bronchus, main carina and left main bronchus. Emissions are the frame softmax outputs, tempered (`temperature` 1.5). Forward-backward posteriors give the confidence of the decoded location.

   ```
   larynx ─ trachea ─ main_carina ─┬─ right_main_bronchus ─┬─ right_upper_lobe
                                   │                       └─ right_secondary_carina ─ bronchus_intermedius ─┬─ right_middle_lobe
                                   │                          (+ right_upper_lobe ─ right_secondary_carina)   └─ right_lower_lobe
                                   │                                                     (+ right_middle_lobe ─ right_lower_lobe)
                                   └─ left_main_bronchus ─ left_secondary_carina ─┬─ left_upper_lobe
                                                                                  └─ left_lower_lobe
   ```

   Stay probability per step is `exp(-step / dwell)` (`dwell` 3 s); 90 % of the moving probability goes to one-hop neighbours and 10 % to two-hop ones.
5. **Lesion, types and review** ([`temporal.py`](src/frame_multitask/temporal.py)). The lesion probability is averaged over a centered 2 s window of usable frames (`--mode vote` uses a majority vote instead); `lesion = yes` at the high-precision threshold. Types use the same smoothing at their own high-precision thresholds. `review = yes` when there is a lesion, a possible lesion (best-F1 threshold), a lone high-probability frame that the smoothing removed, a lesion type, an uncertain location (posterior < 0.5) or no usable frame.
6. **Merging.** One row per second, then adjacent seconds with the same location, lesion, review and types become one segment.

Output per video (`segments.txt`; also `segments.csv` and `segments.json`):

```
     time | location                       | lesion          | lesion types                 | review
     0-6s | trachea                   1.00 | lesion no  0.10 | -                            | -
    7-11s | main_carina               0.99 | lesion no  0.10 | -                            | -
      12s | right_main_bronchus       0.97 | lesion no  0.50 | -                            | review: possible lesion, lesion peak
   13-14s | right_main_bronchus       0.99 | lesion yes 0.90 | -                            | review: lesion
```

`stats.json` holds label-free consistency numbers (raw impossible jumps, location changes per minute before and after decoding, lesion flips before and after smoothing, the visited route), and `contact_sheet.jpg` shows one frame per segment. Frame predictions are cached (`frames.npz`), so decoding parameters can be tuned on CPU with `--decode-only`.

### Results on 7 lab videos (no ground truth)

Seven white-light bronchoscopy videos (722 s in total, 1080p) from one centre, labeled with 8B + 3B + TTA at 4 fps (v2), compared with the first version (8B alone, 2 fps, no crop, 5 s dwell). These are consistency numbers, not accuracy.

| | v1 | v2 |
| --- | --- | --- |
| Merged segments | 277 | 282 |
| Decoded location changes per minute | 9.1 | 10.5 |
| Samples changed by the anatomy constraint | 45.6 % | 37.7 % |
| Mean location confidence | 0.815 | 0.864 |
| Seconds with uncertain location | 97 | 53 |
| Seconds labeled lesion | 285 (39 %) | 401 (56 %) |
| Seconds with review suggested | 178 (25 %) | 525 (73 %) |

The field-of-view crop makes the frame model itself more consistent (fewer anatomy corrections, half the uncertain seconds), and every decoded route starts at the larynx or trachea and passes the main carina before entering either side. Lesion calls rose, and review is suggested for most of the video, mainly through the "possible lesion" and "lesion peak" rules; whether the extra lesion seconds are real (many frames show hyperaemic mucosa) needs the manual spot check, and the review rules need tightening before they are useful.

### Review app

[`review_app.py`](src/frame_multitask/review_app.py) is a Gradio app for checking and correcting the labels:

- timeline (location colour, lesion, review), the video, and the frames of the selected row;
- edit any cell (location, lesion, review, types, note), merge a range of rows, merge all identical neighbours, split a row at a second, mark rows as checked; saving writes `segments_reviewed.json` / `.csv` next to the model output;
- **export for 3DGS**: pick a time range and a frame rate; the frames (cropped to the endoscope field, blurred frames skipped) go to `exports_3dgs/<video>_<start>-<end>s/images/` with a `meta.json` holding the source frame indices and the labels of that range, ready for COLMAP.

```bash
pip install -e ".[video,app]"
python -m frame_multitask.review_app --labels /path/to/runs/video_labels/<folder> --videos /path/to/videos
```

## How to run

**Colab (as used for the results):** put the data on Drive as above, open `notebooks/19_…` on a CPU runtime and run all, then open `notebooks/20_…` on an L4 or A100 runtime, set `BACKBONE`, and run all. Rerunning after a disconnect resumes training.

**Package / command line:**

```bash
pip install -e ".[video,test]"

# 1. build the frozen dataset (CPU)
python -m frame_multitask.build_dataset --project-root /path/to/VLM

# 2. train (GPU with BF16); rerun the same command to resume
python -m frame_multitask.train --backbone qwen2.5-vl-3b --project-root /path/to/VLM --local-root /tmp

# 3. evaluate the best epoch on the test split
python -m frame_multitask.evaluate --backbone qwen2.5-vl-3b --project-root /path/to/VLM --local-root /tmp

# 4. optional: 1 fps predictions on a video
python -m frame_multitask.video_preview --backbone qwen2.5-vl-3b --video case.mp4 --seconds 60

# 5. label whole videos (anatomy-constrained location, voted lesion), then retune the decoding on CPU
python -m frame_multitask.video_label --backbone qwen3-vl-8b --videos "/path/to/videos/*.mp4"
python -m frame_multitask.video_label --backbone qwen3-vl-8b --videos "/path/to/videos/*.mp4" --decode-only --dwell 5

# 6. review and correct the labels, export ranges for 3DGS
python -m frame_multitask.review_app --labels /path/to/runs/video_labels/<folder> --videos /path/to/videos

# unit tests (CPU)
pytest -q
```

## Limitations

- Labels are weak and merged across datasets with different annotation protocols; the merged categories are a clinical grouping, not a validated standard.
- BI2K has no patient identity, so its split groups by image directory; leakage across BI2K splits cannot be fully excluded.
- High-precision recall is low for `stenosis_compression` and `mucosal_inflammation`; these outputs are better used as "send to review" signals than as autonomous labels.
- `right_main_bronchus` and `bronchus_intermedius` are the weakest locations, and lower-lobe left/right confusions remain.
- Evaluation is frame-level only. There is no video-level or temporal ground truth yet; on the lab videos the lesion and review flags are too frequent to use without review.

## References

1. X. Luo et al. "Towards Automated Reporting: A Bronchoscopy Report Dataset for Enhancing Multimodality Large Language Models." *Scientific Data* 13, 339 (2026). [doi:10.1038/s41597-026-06692-8](https://doi.org/10.1038/s41597-026-06692-8). Code: [github.com/lxj22/BERD](https://github.com/lxj22/BERD).
2. "BM-BronchoLC – A rich bronchoscopy dataset for anatomical landmarks and lung cancer lesion recognition." *Scientific Data* (2024). [doi:10.1038/s41597-024-03145-y](https://doi.org/10.1038/s41597-024-03145-y).
3. W. Sun et al. "An accurate prediction for respiratory diseases using deep learning on bronchoscopy diagnosis images." *Journal of Advanced Research* 76, 423–438 (2025). [doi:10.1016/j.jare.2024.11.023](https://doi.org/10.1016/j.jare.2024.11.023).
4. Qwen2.5-VL and Qwen3-VL model cards on Hugging Face: [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

## Roadmap

- Video-level ground truth (from reviewed labels) for proper evaluation of the video labeler.
- 3D Gaussian Splatting reconstruction of labeled segments for review.
