<p align="center"><a href="README.md"><img src=".github/assets/lang-zh-off.svg" alt="繁體中文"></a> <a href="README.en.md"><img src=".github/assets/lang-en-on.svg" alt="English"></a></p>

<h1 align="center">AI CUP 2026 Fall<br>Solar Panel Defect Detection and Root-Cause Analysis</h1>

<p align="center">
  <img src=".github/assets/badge-python.svg" alt="Python 3.12">
  <img src=".github/assets/badge-pytorch.svg" alt="PyTorch">
  <img src=".github/assets/badge-yolo.svg" alt="Ultralytics YOLO11">
  <a href="LICENSE"><img src=".github/assets/badge-license.svg" alt="MIT License"></a>
</p>

<p align="center">Code of TEAM_11305: data processing, model training, inference, rule steps, and a reproduction check of the final submission.</p>

## Contents

| Item | Value |
|---|---|
| Competition | Solar panel defect detection and root-cause analysis with few-shot learning, data generation and multimodal vision-language models (VLM) |
| Team | TEAM_11305 |
| Participants / teams registered | 790 / 514 |
| Final submission | `runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json` |
| SHA-256 | `35cbfbc0d23102529e7e560ca0952bd2994a1e8618ce74d5b4a31a7c2a67d411` |

The system has five modules in sequence; the submission written by one module is the input of the next:

1. Official baseline: PRB-FPN detector and Qwen2.5-0.5B cause sentences (provided by the organizer).
2. Learned correction of IR hotspots: YOLO11m-seg hotspot mask model and DINOv2 hotspot classifier.
3. Rules by image type: pseudo-colour IR, dense gray IR, small-scene gray IR, EO crack.
4. Box geometry: quadrilaterals, YOLO11m-seg segmentation geometry, snapping to the foreground.
5. Cause-sentence selection.

Modules 3–5 are 25 rule steps run in order. Their inputs are the output of module 2 plus stored model outputs and image features.

## Quick start

**1. Get the code and install the environment**

```bash
git clone https://github.com/AuricTW/aicup2026-pvdefect.git
cd aicup2026-pvdefect
pip install -r environment/requirements_rules.txt
```

**2. Place the data**: put the organizer's test images, evaluation kit and `train_groups.csv` where section 4 says, then extract the DJI palette:

```bash
python tools/fetch_dji_ironred.py <downloaded dji_thermal_cli-1.7.0-py3-none-any.whl>
```

**3. Reproduce the final submission** (L2, CPU only, about 11 minutes):

```bash
python repro/run_chain.py
```

The expected last two lines are given in section 5.

**Weights** are needed only to recompute model outputs from weights (section 6) or to train from scratch (section 7). Download them from [Releases v1.0](https://github.com/AuricTW/aicup2026-pvdefect/releases/tag/v1.0); the files and where to put them are listed in section 10.

## 1. Reproduction levels

| Level | What | Command | Result | Time |
|---|---|---|---|---|
| L2 | Rerun the 25 rule steps from the output of module 2 and the stored model outputs | `python repro/run_chain.py` | Every step output has the same SHA-256 as the original; the final file is identical byte for byte | about 11 minutes (CPU) |
| L3 | Recompute model outputs from the weights, then run L2 | see section 6 | Recomputing the YOLO segmentation models on a different GPU changed only 7 solar_panel polygons in the final file (IoU ≥ 0.97); everything else is identical. Modules 1 and 2 were not rerun; their stored outputs are provided | see section 9 |
| L4 | Train all models from scratch | see section 7 | Not rerun | see section 9 |

## 2. Layout

```
README.md, README.en.md          this guide (Traditional Chinese, English)
repro/run_chain.py               L2: rerun the 25 rule steps and compare SHA-256
repro/expected_sha256.json       SHA-256 of the 25 step outputs (the files actually uploaded or used)
tools/fetch_dji_ironred.py       extracts the DJI Iron Red palette from the dji_thermal_cli wheel on PyPI
pvdefect/experiment_budget.py    stand-in for the original project's disk-quota guard (no effect on any result)
runs/hotspot_calibration_submission_20261031_v1/submission.json
                                 output of module 2, the starting point of L2
runs/claude_breakthrough_analysis_20261117_v1/
                                 programs of modules 3–5 (66), 39 stored inputs read by the rule steps and the scene
                                 clustering, 1 cache read by a report figure, 25 official score records read by report table 7
  b5_*.py b13_variants.py e*_build_*.py f*_build_*.py g_review_*/   rule steps (the 32 programs used by the 25 steps: see repro/run_chain.py)
  e18_true_palette.py e47_pseudo_to_gray.py e115_ring_detect.py ...   rule features computed from the test images
  f2_scene_embed.py f5_scenes.py                                     scene clustering
  b2_train_features.py b4_logo_select.py                             synthetic pseudo-colour data and selection of the first rule
  e43_yolo_data.py vm4090/                                           data conversion, training and inference of the YOLO segmentation models
  e59_*.py e69_eo_tau.py e78_*.py f31_snap.py g_review_1201/m1_*.py  train-side validation in report table 6
runs/official_baseline_reproduction_20261025_v1/   module 1: wrapper, records and output of the official baseline run
runs/IR_mask_geometry_only_20261025_v1/            module 2: inference code, records and output of the hotspot mask geometry
runs/hotspot_calibration_submission_20261031_v1/   module 2: inference code, records and output of the DINOv2 hotspot classifier
runs/hotspot_thermal_init_20261030_v1/, runs/hotspot_calibration_candidate_20261031_v1/, other runs/hotspot_*/
                                                   training code and training tables of the DINOv2 hotspot classifier
scripts/, runs/leaderboard_20261008_g4_irROI_eoControl_v1/, runs/rebuild_*/, artifacts/, data/derived/grouped_v1/
                                                   data split, ROI cropping and training of the hotspot mask model
pvdefect/, configs/                                code and path settings shared by modules 1 and 2
runs/text_mode_check_20261212_v1/                  cause-sentence experiment of report section 3.6 (section 11)
runs/report_submission_20261211_v1/report/         programs behind report tables 2, 7, 8, figures 3, 4 and the cause-sentence source counts (section 12)
environment/                                       Python package versions of each module
```

Every program keeps its original file name and relative location, because each one locates its inputs relative to its own folder and writes only into that folder. The file-name prefixes (`a`, `b`, `e`, `f`, `g_review_*`) are batches from the time of writing and carry no meaning.

The research folder contains the programs needed for the final submission and the report: the 32 programs executed by the 25 rule steps, the programs that produced the stored inputs, the train-side validation programs of report table 6, and the modules they import. Among the stored inputs, `e13_gray_ge60_tophat.json`, `e131_gray_hot_cats.json`, `e28_test_rules.npz`, `f1_catalog.json` and `f2_nn.json` were produced by one-off commands during the research and have no separate program.

The code differs from the original project in two places: the 3 research programs that had the project root (`D:/SideProject/AI Cup/PVDefectVLM`) hard-coded now compute `PROJECT_ROOT` from their own location, and the 25 official score records keep only the score fields. The programs of modules 1 and 2 are unchanged (see section 6.2).

## 3. Environment and installation

The rule steps (L2) need only a CPU:

```
python -m venv .venv
.venv\Scripts\activate            # Linux / Colab: source .venv/bin/activate
pip install -r environment/requirements_rules.txt
```

The team ran everything on Windows 11 with Python 3.12.10; all results in section 1 were measured there. Linux and Google Colab use the same commands (with `/` as the path separator and `ln -s` instead of folder junctions); byte-identical output was not checked on Linux.

Google Colab (a CPU runtime is enough):

```
!git clone https://github.com/AuricTW/aicup2026-pvdefect.git
%cd aicup2026-pvdefect
!pip install -q -r environment/requirements_rules.txt
# after placing the organizer data and the DJI palette as in section 4:
!python repro/run_chain.py
```

## 4. Data placement

The following files belong to the organizer or to third parties and are not distributed with this code. Put them at these locations (relative to the repository root):

| File | Location | Source |
|---|---|---|
| Test images (696 EO and 696 IR) | `data/official/9_30_release/9_30_test_set/test/{EO,IR}/image/test_XXX.jpg` | organizer test set |
| Training images and labels (needed only for training and feature computation) | `data/official/9_16_train_set/train/{EO,IR}/{image,label}/` | organizer training set |
| `train_groups.csv` | `runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv` | organizer supplementary data |
| `make_submission.py`, `test_images.csv` | `runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012/` | organizer evaluation kit |
| DJI Iron Red palette | `_runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy` | run `tools/fetch_dji_ironred.py` (see that file) |

## 5. Producing the submission from stored model outputs (L2)

```
python tools/fetch_dji_ironred.py <downloaded dji_thermal_cli-1.7.0-py3-none-any.whl>
python repro/run_chain.py
```

`run_chain.py` first deletes the outputs of all rule steps, then runs the 25 steps in order and compares every output with `repro/expected_sha256.json`. The expected last two lines are:

```
identical 25/25
final submission runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json SHA-256 matches the uploaded file: True
```

A per-step log is written to `repro/run_chain_log.jsonl`.

## 6. Inference from trained weights only (L3)

The weights are attached to the GitHub Release (see section 10); put them in `weights/` after downloading.

### 6.1 YOLO11m-seg segmentation models

The rule steps read 4 prediction files (`e59_yolo_testdense.json`, `e62_yolo_testsmall.json`, `e71_yolo_pseudo.json`, `e65_yolo_eo_test.json`). Recompute them as follows, in the research folder `runs/claude_breakthrough_analysis_20261117_v1/`, with the environment in `environment/requirements_yolo.txt`:

```
cd runs/claude_breakthrough_analysis_20261117_v1
# the inference scripts keep the GPU host's layout: the test images must be at test/test/{EO,IR}/image/
mklink /J test ..\..\data\official\9_30_release\9_30_test_set      # Linux / Colab: ln -s ../../data/official/9_30_release/9_30_test_set test
python -B e47_pseudo_to_gray.py                                     # 200 pseudo-colour IR images to gray -> pseudo_gray/test/IR/image/
python -B vm4090/e53_yolo_dense.py --test f0=../../weights/yolo/IR_f0_m1024_best.pt all=../../weights/yolo/IR_all_m1024_best.pt
python -B vm4090/e53_yolo_dense.py --list test_gray_small_list.txt test e62_yolo_testsmall.json all=../../weights/yolo/IR_all_m1024_best.pt
python -B vm4090/e53_yolo_dense.py --list test_pseudo_list.txt pseudo e71_yolo_pseudo.json all=../../weights/yolo/IR_all_m1024_best.pt f0=../../weights/yolo/IR_f0_m1024_best.pt
python -B vm4090/e65_yolo_eo.py test e65_yolo_eo_test.json all=../../weights/yolo/EO_all_m1536_b2_best.pt
copy vm4090\e59_yolo_testdense.json vm4090\e62_yolo_testsmall.json vm4090\e71_yolo_pseudo.json vm4090\e65_yolo_eo_test.json .
```

Then run `python repro/run_chain.py`. When the team recomputed these on an RTX 4060 Laptop (torch 2.6.0+cu124, ultralytics 8.4.216), the 4 prediction files had exactly the same object counts as the originals (made on an RTX 4090) and more than 99.9% of the objects agreed. After the rule steps, the final file had the same classes, cause sentences and per-image label sets as the uploaded file; only 7 solar_panel polygons on 3 images differed (IoU 0.972–0.990, 2 of them only swapped in list order), so the SHA-256 differs.

### 6.2 Modules 1 and 2: official baseline, hotspot mask geometry, DINOv2 hotspot classifier

These three layers produce the starting point of L2, `runs/hotspot_calibration_submission_20261031_v1/submission.json`. The outputs of all three are included in the repository, and their programs are kept exactly as they ran:

| Layer | Entry point and command | Environment and time | Weights | Output (first 8 hex digits of SHA-256) |
|---|---|---|---|---|
| Official baseline | the official program with default parameters, `python pipeline.py all --reason-model weights/qwen_reason`; wrapper `runs/official_baseline_reproduction_20261025_v1/run_official.py` | `environment/requirements_classifier.txt`; RTX 4060 Laptop, 344 s | organizer-provided PRB-FPN `best.pt` and SFT Qwen2.5-0.5B | `runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json` (`7abd049a`) |
| Hotspot mask geometry | `runs/IR_mask_geometry_only_20261025_v1/run_test_delivery.py`, which runs `mask_geometry.py --split test --reference runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json`, `assemble_review.py`, `seal_delivery.py` | `environment/requirements_mask.txt`; CPU, 384 s (inference 362 s) | `hotspot_mask_IR_fold0_last.pt` | `runs/IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json` (`f923f03a`) |
| DINOv2 hotspot classifier | `runs/hotspot_calibration_submission_20261031_v1/launch.py`, which runs `infer.py`, `reason_export.py` (cause sentences of new hotspots from the official Qwen), `validate.py` | `environment/requirements_classifier.txt`; RTX 4060 Laptop, 1,053 s (classifier 534 s, new-hotspot sentences 219 s) | `hotspot_classifier_full_calibration_delta.pt`, `facebook/dinov2-base` (revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`), the mask model, the official Qwen | `runs/hotspot_calibration_submission_20261031_v1/submission.json` (`ac9072d7`) |

Before running, these programs check every input file by SHA-256, and they use the absolute paths of the machine they ran on: `D:\PVBase26_20261025_v1` (official baseline and its environment), `D:\PVGap26_20261025_v1\packages` (torch 2.8.0+cpu, ultralytics 8.3.221), `D:\PVMaskGeom26_20261025_v1`, `D:\PVDino26_20261025_v1` (DINOv2 encoder). The DINOv2 classifier also imports `reason/common.py` and `reason/reasoner.py` of the official baseline. To rerun them as they are, place the official baseline and the matching environments at those paths (mapping in `configs/runtime_paths.json`). The team did not rerun these three layers inside the repository; the official baseline's output on the team's machine has a different SHA-256 from the baseline submission published by the organizer (different GPU).

## 7. Training from scratch (L4)

### 7.1 YOLO11m-seg segmentation models

```
cd runs/claude_breakthrough_analysis_20261117_v1
python -B e43_yolo_data.py                 # training labels -> yolo_data/{EO,IR}/ (labels, lists, EO_f0/EO_all/IR_f0/IR_all.yaml)
yolo segment train model=yolo11m-seg.pt data=yolo_data/EO/EO_f0.yaml  imgsz=1536 epochs=80  batch=4 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=EO_f0_m1536
yolo segment train model=yolo11m-seg.pt data=yolo_data/IR/IR_f0.yaml  imgsz=1024 epochs=100 batch=8 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=IR_f0_m1024
yolo segment train model=yolo11m-seg.pt data=yolo_data/EO/EO_all.yaml imgsz=1536 epochs=80  batch=2 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=EO_all_m1536_b2
yolo segment train model=yolo11m-seg.pt data=yolo_data/IR/IR_all.yaml imgsz=1024 epochs=100 batch=8 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=IR_all_m1024
```

`vm4090/vm_setup_and_train.sh` is the team's original script that set up the environment on the GPU host and started the first two trainings. Each model uses `weights/best.pt`. The training arguments match the `train_args` stored in the weights; `seed=0` and `deterministic=True` are the Ultralytics defaults.

### 7.2 Hotspot mask model

Run in order (from the repository root; Ubuntu, RTX 4090, Python 3.12.3, torch 2.8.0+cu128, ultralytics 8.3.221):

```
python scripts/audit_similarity.py                              # 64-bit pHash similarity -> artifacts/similarity_audit.json
python -m scripts.prepare_experiment                            # group split 625/211/210 (seed 20260929), polygon repairs -> data/derived/grouped_v1/
python -m scripts.rebuild_panel_only_paired_cv_v4 freeze        # list and grouping of the 625 training images
python -m scripts.prepare_stable_content_roi_pair_v1            # ROI crops from image content (labels not used)
python -m scripts.train_g4_final_candidate_v1 prepare           # writes runs/leaderboard_20261008_g4_irROI_eoControl_v1/{protocol,job_plan}.json
python scripts/run_g4_final_candidate_job_v1.py run             # runs python -m scripts.train_g4_final_candidate_v1 train --modality IR
```

The training arguments that took effect are in `runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/args.yaml`; the model is the last epoch's `last.pt`, trained in 2,501.6 s. `artifacts/split_grouped_v1.json` and `data/derived/grouped_v1/geometry_repairs.json` record the split and repairs of that run. The training program contains a hardware check for the GPU host; remove it before running on another machine.

### 7.3 DINOv2 hotspot classifier

| Stage | Command | Time | Output |
|---|---|---|---|
| RaptorMaps pre-training | `python runs/hotspot_thermal_init_20261030_v1/launch.py` (runs `run.py` in the same folder; downloads the RaptorMaps data from GitHub) | training loop 275 s (RTX 4060 Laptop) | `hotspot_classifier_thermal_initializer.pt` |
| Main training | `python runs/hotspot_calibration_candidate_20261031_v1/launch.py` (runs `run.py` in the same folder) | training loop 296 s, 594 s including loading | `hotspot_classifier_full_calibration_delta.pt` |

The main training stopped at the reload check after writing the weights (`torch.load(weights_only=True)` rejects the numpy values stored in them; see `failure.json`). The weight file was fully written and was loaded and verified separately in `runs/hotspot_calibration_checkpoint_recovery_20261031_v1/`. The main training checks 179 input files by SHA-256. One of them, `runs/hotspot_roi_adaptation_20261030_v1/crops_uint8.npy` (1.34 GB), is not included and can be rebuilt with `gpu_trial.py` in the same folder. The original `pvdefect/experiment_budget.py` no longer exists and the repository has a stand-in, so this check does not pass when the training is rerun as it is.

## 8. Expected outputs

| File | Description |
|---|---|
| `runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json` | final submission: 1,392 images, 64,739 objects (solar_panel 63,731, hotspot 958, crack 50), SHA-256 `35cbfbc0…a67d411` |
| `runs/claude_breakthrough_analysis_20261117_v1/**/*_submission.json`, `*_receipt.json` | the submission and receipt of each of the 25 rule steps (a receipt records the inputs, parameters and the official format check) |
| `repro/run_chain_log.jsonl` | time, SHA-256 and match status of every step |

## 9. Hardware and time

| Task | Hardware | Time |
|---|---|---|
| 25 rule steps (L2) | Intel Core i7-13620H, CPU | about 11 minutes |
| YOLO segmentation inference, 4 prediction files | RTX 4060 Laptop 8 GB, peak GPU memory 0.80 GiB | about 10 minutes |
| YOLO segmentation training, 4 models | RTX 4090 24 GB | 3.51 hours in total |
| Hotspot mask model training | RTX 4090 24 GB | 0.69 hours |
| Hotspot classifier training | RTX 4060 Laptop 8 GB | RaptorMaps pre-training 275 s, main training 594 s |
| Official baseline inference | RTX 4060 Laptop 8 GB | 344 s |
| Hotspot mask geometry inference | CPU | 384 s |
| Hotspot classifier inference and new-hotspot sentences | RTX 4060 Laptop 8 GB | 1,053 s |

## 10. Weights and third-party resources

**Weights (GitHub Release [`v1.0 weights`](https://github.com/AuricTW/aicup2026-pvdefect/releases/tag/v1.0)):**

| File | Model | First 16 hex digits of SHA-256 |
|---|---|---|
| `IR_all_m1024_best.pt` | IR YOLO11m-seg, all train groups | `601e708c721d0de4` |
| `IR_f0_m1024_best.pt` | IR YOLO11m-seg, G01 and G02 held out | `66c21af4bad51418` |
| `EO_all_m1536_b2_best.pt` | EO YOLO11m-seg, all train groups | `8f3234c362a3b2dd` |
| `EO_f0_m1536_best.pt` | EO YOLO11m-seg, G01 and G02 held out (calibration of the proxy metric) | `28167bc289b87172` |
| `hotspot_mask_IR_fold0_last.pt` | hotspot mask model; original location `runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt` | `f3699002efdf9f5a` |
| `hotspot_classifier_thermal_initializer.pt` | RaptorMaps pre-training of the hotspot classifier; original location `runs/hotspot_thermal_init_20261030_v1/thermal_initializer.pt` | `33daa9f249338999` |
| `hotspot_classifier_full_calibration_delta.pt` | hotspot classifier; original location `runs/hotspot_calibration_candidate_20261031_v1/full_calibration_delta.pt` | `99efa19cbf35e306` |

Put the YOLO weights in `weights/yolo/` and the other three back at their original locations. `SHA256SUMS.txt` lists the full SHA-256. The YOLO segmentation models and the hotspot mask model are fine-tuned from the Ultralytics YOLO11m-seg pre-trained weights; YOLO11 weights and code are AGPL-3.0.

**Third-party resources not distributed with this code:**

| Resource | Use | How to get it |
|---|---|---|
| Organizer dataset, evaluation kit, official baseline code and weights (PRB-FPN, Qwen2.5-0.5B SFT) | input data, format check, module 1 | provided by the organizer |
| DJI Iron Red palette (dji_thermal_cli 1.7.0, AGPL-3.0-only AND (MIT OR Apache-2.0 WITH LLVM-exception)) | synthetic pseudo-colour data, first pseudo-colour rule | `tools/fetch_dji_ironred.py` |
| YOLO11m-seg COCO pre-trained weights (Ultralytics, AGPL-3.0) | starting weights of the YOLO segmentation models and the hotspot mask model | downloaded automatically by Ultralytics |
| ResNet18 ImageNet weights (torchvision) | scene clustering features (`f2_scene_embed.py`) | downloaded automatically by torchvision |
| RaptorMaps InfraredSolarModules (MIT) | source-domain pre-training of the hotspot classifier | GitHub `RaptorMaps/InfraredSolarModules`, commit `88e2d1fe`, `2020-02-14_InfraredSolarModules.zip` (SHA-256 `b82c706b…`) |
| bert-base-chinese (Apache-2.0) | sentence scores of the cause-sentence experiment in section 11 | Hugging Face `google-bert/bert-base-chinese`, revision `8f23c25b` (download command in section 11) |

## 11. Cause-sentence experiment (report section 3.6)

`runs/text_mode_check_20261212_v1/` is the experiment cited in report section 3.6. On the validation split cut by the official baseline (133 defects), it compares four output modes of the official Qwen cause model and computes sentence scores with the official scoring settings.

| File | Content |
|---|---|
| `PROTOCOL.md` | comparison and decision rules written before running |
| `RESULT.md` | results, deviations from the pre-registered plan, limitations |
| `predict.py` | step 1: four outputs from the official code and Qwen weights (direct generation, snap to the sentence pool, pool ranking, pure rule) → `preds.json` |
| `score.py` | step 2: sentence scores (bert-base-chinese layer 8, rescaled, no IDF) → `scores.json`, `per_record_A.csv`, `per_record_B.csv` |
| `loo_wording.py` | step 3: scores of annotated sentences with the same cause and different wording (compared with the other sentences of the same group, excluding themselves) → `loo_wording.json` |
| `gap_ci.py` | step 4: 95% CI of the wording gap (bootstrap over the 70 distinct annotated sentences, 10,000 resamples) → `gap_ci.json` |

`preds.json` contains the annotated sentences of the validation split, which are organizer training labels; it is not distributed and is regenerated by step 1. All other outputs are included.

**Required files**

| File | Location | Source |
|---|---|---|
| Official baseline code and SFT Qwen2.5-0.5B weights | anywhere; point the environment variable `PV_BASELINE_APP` to its root (containing `reason/` and `weights/qwen_reason/`) | provided by the organizer |
| SFT data of the official baseline: `val.jsonl`, `candidates.json`, `train.jsonl` | `runs/official_baseline_reproduction_20261025_v1/official_intermediates/sft_data/` (or set `PV_SFT_DATA`) | `outputs/sft_data/` written by the official baseline's `pipeline.py all` with default parameters (`reason/build_sft_data.py`, seed 0, validation ratio 0.15); the first 8 hex digits of the team's three files are `723deaf2`, `eb0b9b02`, `1cbdb209` |
| bert-base-chinese | anywhere; point the environment variable `PV_BERT` to the model folder | the command below; SHA-256 of `model.safetensors` is `3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3` |

```
huggingface-cli download google-bert/bert-base-chinese --revision 8f23c25b06e129b6c986331a13d8d025a92cf0ea --include config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir weights/bert-base-chinese
```

**Commands** (step 1 uses the official baseline environment `environment/requirements_classifier.txt`; steps 2–4 use `environment/requirements_text_check.txt`):

```
cd runs/text_mode_check_20261212_v1
set PV_BASELINE_APP=<official baseline root>         # Linux / Colab: export PV_BASELINE_APP=...
set PV_BERT=..\..\weights\bert-base-chinese
<python of the official baseline environment> -B predict.py
python -B score.py
python -B loo_wording.py
python -B gap_ci.py
```

**Expected output**: the `inputs` field of `preds.json` records the SHA-256 of the three SFT data files. `score.py` prints these four rows for the main analysis (A); in the sensitivity analysis (B) only the raw score of rule differs (0.758):

```
generate  mean_s 0.947  raw 0.860  F1_TEXT 1.000  group_acc 0.887  s|group_ok 1.000 (n=118)  exact 0.045  in_pool 1.000  distinct {'crack': 4, 'hotspot': 8}
snap      mean_s 0.947  raw 0.860  F1_TEXT 1.000  group_acc 0.887  s|group_ok 1.000 (n=118)  exact 0.045  in_pool 1.000  distinct {'crack': 4, 'hotspot': 8}
rank      mean_s 0.857  raw 0.853  F1_TEXT 1.000  group_acc 0.699  s|group_ok 1.000 (n=93)  exact 0.030  in_pool 1.000  distinct {'crack': 4, 'hotspot': 9}
rule      mean_s 0.954  raw 0.760  F1_TEXT 1.000  group_acc 0.895  s|group_ok 1.000 (n=119)  exact 0.053  in_pool 1.000  distinct {'crack': 2, 'hotspot': 2}
```

`loo_wording.py` prints `mean_s_loo` 0.669; the last line of `gap_ci.py` is `items 133  clusters 70  gap +0.331 [0.313, 0.348]`.

**Hardware and time** (RTX 4060 Laptop 8 GB): step 1 126 s in total (direct generation 14.7 s, pool ranking 92.0 s), step 2 54 s, step 3 59 s, step 4 1 s.

The team copied these 4 programs outside the original project, added only the SFT data and set the two environment variables above, and reran them: the 133 outputs in `preds.json`, all values in `scores.json`, both CSV files, `loo_wording.json` and `gap_ci.json` matched the included files. The download command above was not run; the files of that revision were checked against the team's copy through the Hugging Face API.

## 12. Report tables and figures

The programs in `runs/report_submission_20261211_v1/report/` produce the analysis numbers and case figures cited in the report. Use `environment/requirements_rules.txt`.

| Program | Produces | Inputs |
|---|---|---|
| `tables/ablation.py` | table 7 (report section 6.3), Public scores of every adopted upload → `tables/ablation.json` | the 25 official score records `official_*.json` in the research folder (score fields only); the scores of uploads 8, 9 and 11 are written in the program (from the team's upload records) |
| `tables/innovation_deltas.py` | table 2 (report section 3.1), Public total-score change by type of change → `tables/innovation_deltas.json` | Public totals written in the program |
| `tables/reason_sources.py` | sources and counts of the cause sentences in report section 2.4 (printed) | final submission, official baseline output, rule-step submissions, `f5_scenes.json`, `f9_dense_modules.json`, test images |
| `figures/fig_cases.py` | figures 3, 4 and table 8 → `figures/fig3_success.jpg`, `figures/fig4_failure.jpg`, `figures/fig_cases_facts.json` | final submission and two rule-step submissions, `f11_cache.pkl`, test images, training IR images and labels |

`reason_sources.py` and `fig_cases.py` read rule-step submissions, so run `repro/run_chain.py` from section 5 first. With the data placed as in section 4:

```
cd runs/report_submission_20261211_v1/report
python -B tables/ablation.py
python -B tables/innovation_deltas.py
python -B tables/reason_sources.py
python -B figures/fig_cases.py
```

The figure labels of `fig_cases.py` use Windows Arial by default (`C:/Windows/Fonts/arial.ttf`); on other systems set the environment variable `PV_FONT` to any TrueType font file. A different font only changes how the labels look; `fig_cases_facts.json` is not affected.

**Expected output**:

| Output | First 16 hex digits of SHA-256 | Note |
|---|---|---|
| `tables/ablation.json` | `3d8694e80155bae2` | the last printed line is `total gain 0.2503159` |
| `tables/innovation_deltas.json` | `0d10bb00bc6246dd` | |
| `figures/fig_cases_facts.json` | `e43a4dbbed9ba9e3` | |
| last line of `reason_sources.py` | — | `{'rule:sceneG01': 33, 'qwen': 36, 'rule:micro': 934, 'rule:stripe': 5} total 1008` |

The figures contain organizer test and training images; they are not distributed and are regenerated by `fig_cases.py`.

**Hardware and time**: Intel Core i7-13620H, CPU. `reason_sources.py` about 11 s, `fig_cases.py` about 3 s, the other two under 1 s each.

The team copied the repository outside the original project, placed the data as in section 4, ran `repro/run_chain.py` (25/25 identical) and then these 4 programs: the 3 JSON files, the 2 figures and the output of `reason_sources.py` were identical byte for byte to the originals.
