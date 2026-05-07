# VSR-Extent

Code and reproduction scripts for **VSR-Extent: Measuring the Presence and Extent of Video Super-Resolution Artifacts** (NeurIPS 2026 Datasets & Benchmarks).

VSR-Extent is a benchmark of **3,175** video super-resolution (VSR) outputs from **5 VSR systems** on **635 source clips**, with crowd labels for artifact presence and two coarse extent attributes: whether the artifact is *large* or *small* (spatial), and whether it is *persistent* or *momentary* (temporal). Labels come from ~118k retained worker votes across 1,103 workers, with ≥15 valid votes per clip.

## Data on Hugging Face

Video clips and parquet tables are hosted on Hugging Face:

> **[🤗 vsr-extent](https://huggingface.co/datasets/vsr-extent-authors/vsr-extent)** *(anonymized for NeurIPS 2026 double-blind review; the HF organization and author list will be revealed upon acceptance)*

Top-level layout:

| Folder | Contents |
|---|---|
| `data/` | `assignments.parquet`, `items.parquet`, `experts.parquet`, `metrics.parquet` |
| `initial_videos/` | 823 SR clips from the initial REDS round (v6 / v6.1 pools) |
| `extension_videos/` | 2,378 SR clips from the extension round (LDV3 + new REDS methods, v7 / v7.1 pools) |

The video folders include hidden-control and instruction items in addition to the 3,175 primary-release clips; the primary subset is defined by `items.parquet` + `experts.parquet` (see `make_paper_report.py` for the filtering rules).

This repository holds only code: reproduction scripts, dockerized SR-method runners, metric runners, and the REDS-hard degradation pipeline.

## What's in this repo

```
.
├── make_paper_report.py              # Regenerates paper_report.md from the parquet files
├── make_paper_metric_report.py       # Regenerates paper_metrics_report.md from the parquet files
├── paper_report.md                   # Pre-computed human-annotation tables (main + supplementary)
├── paper_metrics_report.md           # Pre-computed metric AUC tables (main + supplementary)
├── SR_and_metric_reproduce/
│   ├── degrade_reds_gt_to_hard_x4_rgb_lossless.py   # Custom stochastic ×4 REDS degradation
│   ├── to_run_methods/                              # 5 VSR methods (+ RVRT, documented-but-excluded)
│   ├── to_run_metrics/                              # 11 SR-quality metrics
│   └── README.md                                    # End-to-end SR + metric runner recipe
├── CITATIONS.bib                     # BibTeX for all third-party methods, metrics, and datasets
├── LICENSE                           # Apache 2.0
└── README.md
```

## Quick start: reproduce the paper tables

Only `pandas` and `pyarrow` are required; `orjson` is optional and speeds up the metric report.

```bash
pip install pandas pyarrow orjson

# Pull the parquet tables (~a few hundred MB, no videos)
huggingface-cli download vsr-extent-authors/vsr-extent \
    --repo-type dataset \
    --local-dir . \
    --include "data/*"

# Main paper Tables 2, 4, 5, 6 and all supplementary human-annotation tables
python make_paper_report.py --data-dir data --out paper_report.md

# Main paper metric AUC table and supplementary metric tables
python make_paper_metric_report.py \
    --data-dir data \
    --metrics-parquet data/metrics.parquet \
    --out paper_metrics_report.md
```

Both scripts run deterministically given `--seed` (default `42`) and `--bootstrap-samples`. The `paper_report.md` and `paper_metrics_report.md` files checked into this repo are the exact outputs of the commands above.

## Running the SR methods and metrics

To regenerate `metrics.parquet` from scratch, or to evaluate a new method on VSR-Extent source clips, use the dockerized runners in `SR_and_metric_reproduce/`. A minimal recipe:

```bash
cd SR_and_metric_reproduce

# Build images
cd to_run_methods/RealBasicVSR && docker build -t sr_rbvsr:latest . && cd -
cd to_run_metrics/vmaf         && docker build -t metric_vmaf:latest . && cd -

# Prepare inputs + JSONL manifests, then run SR:
docker run --rm --gpus all \
    -v "$PWD/inputs:/mnt/in_root:ro" \
    -v "$PWD/outputs:/mnt/out_root" \
    sr_rbvsr:latest \
    --manifest /mnt/out_root/sr_manifest.jsonl \
    --status-out /mnt/out_root/sr_status.jsonl

# Then run the metric the same way.
```

See [`SR_and_metric_reproduce/README.md`](./SR_and_metric_reproduce/README.md) for the full workflow (inputs, manifest formats, metric invocation, output inspection). Each method and metric ships its own `method_config.json`, `Dockerfile`, `batch*.py` entrypoint, and upstream `LICENSE` / `README.md`.

## Regenerating the REDS-hard LR inputs

REDS-hard LR inputs come from a seeded stochastic ×4 RGB degradation pipeline based on the AIM 2025 robust offline VSR challenge setting. Outputs use `libx264rgb -qp 0` in `rgb24` (lossless); AIM 2025's final lossy H.264 stage is dropped, so the benchmark probes restoration of stochastic-degradation artifacts alone.

```bash
python SR_and_metric_reproduce/degrade_reds_gt_to_hard_x4_rgb_lossless.py \
    --input  /path/to/REDS_train_sharp  \
    --output /path/to/REDS_hard_x4_LR   \
    --seed-base 20260411 \
    --jobs 8 --ffmpeg-threads 2
```

Each file's seed is `CRC32(seed_base + ":" + relative_path)`, so outputs are bit-reproducible across runs and machines. The pipeline also writes a `HARD_MANIFEST.json` recording the ffmpeg command, filtergraph, and seed for every file. Full parameter ranges are listed in the paper's supplementary section *Source Manifest, Degradation, and Method Details*.

## Parquet schemas

| File | Granularity | Key columns |
|---|---|---|
| `items.parquet` | one SR clip (candidate for annotation) | `pool_id`, `mp4`, `dataset`, `sr_method`, `input_hash`, `group_key`, `current_category`, temporal-window fields |
| `assignments.parquet` | one worker × item vote | `pool_id`, `mp4`, `q1`, `q2a`, `q2b`, `gold_q1/q2a/q2b`, `assignment_hash`, `worker_hash`, `suite_hash`, `duration_min` |
| `experts.parquet` | expert role verification | `pool_id`, `mp4`, `role`, `manual_role_confirmed`, `current_category` |
| `metrics.parquet` | one metric × SR clip (34,925 rows = 3,175 clips × 11 metrics) | `dataset`, `method`, `input_hash`, `metric`, `frame_mean`, `frame_top{1,5,10}pct`, `frame_support_area_frac`, `frame_bbox_valid/cx_rel/cy_rel`, `rest_json` |

A single SR clip is keyed by `(dataset, sr_method, input_hash)`; this triple joins `items.parquet` to `metrics.parquet`. Worker, assignment, suite, and clip identifiers use stable pseudonymized hashes.

Example load:

```python
import pandas as pd

items       = pd.read_parquet("data/items.parquet")
assignments = pd.read_parquet("data/assignments.parquet")
experts     = pd.read_parquet("data/experts.parquet")
metrics     = pd.read_parquet("data/metrics.parquet")

# All votes for a single clip
votes = assignments[assignments["mp4"] == items["mp4"].iloc[0]]
```

## Licenses

Our benchmark code is released under the Apache License 2.0 ([LICENSE](./LICENSE)). Third-party methods and metrics retain their original licenses in the corresponding subdirectories.

### VSR Methods ('to_run_methods/')

| Method | License | Commercial | Source |
|---|---|:---:|---|
| [Upscale-A-Video](https://github.com/sczhou/Upscale-A-Video) | S-Lab License 1.0 | ❌ | ['10ca1d7'](https://github.com/sczhou/Upscale-A-Video/commit/10ca1d751cad25b8ac0b9b0cab415a82d9df1ac6) |
| [STAR](https://github.com/NJU-PCALab/STAR) | MIT (I2VGen-XL) / CogVideoX (CogVideoX-5B) | ⚠️ | ['69b8bc5'](https://github.com/NJU-PCALab/STAR/commit/69b8bc53e4bb04267265fa9a288ee30882c5b2ed) |
| [RVRT](https://github.com/JingyunLiang/RVRT) | CC BY-NC 4.0 | ❌ | ['a5d406c'](https://github.com/JingyunLiang/RVRT/commit/a5d406cd77c687774c5553bc57048e92b161829b) |
| [RealViformer](https://github.com/Yuehan717/RealViformer) | MIT | ✅ | ['bd5f88d'](https://github.com/Yuehan717/RealViformer/commit/bd5f88d05ba62136727a61cb162da53f22560465) |
| [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR) | Apache 2.0 | ✅ | ['b908e08'](https://github.com/ckkelvinchan/RealBasicVSR/commit/b908e08323c84e96b08f0d58621026ab27f56bcb) |
| [DOVE](https://github.com/zhengchen1999/DOVE) | Apache 2.0 | ✅ | ['ad649cc'](https://github.com/zhengchen1999/DOVE/commit/ad649cccf62780d36cfbdcfd3c1a4a535a5df4da) |

### Metrics and Artifact Detectors ('to_run_metrics/')

| Folder | Metric | Upstream license | Commercial | Source |
|---|---|---|:---:|---|
| 'vmaf' | VMAF | BSD-2-Clause-Patent | ✅ | ['fe756c9'](https://github.com/Netflix/vmaf/commit/fe756c9f917b962e9b99eae5413af3151fc48766) |
| 'tof' | tOF (TecoGAN) | Apache 2.0 | ✅ | ['bc747a4'](https://github.com/thunil/TecoGAN/commit/bc747a4651c1e08bd0a73bed08c4cb9fac99b4d5) |
| 'tlp' | tLP (TecoGAN) | Apache 2.0 | ✅ | ['bc747a4'](https://github.com/thunil/TecoGAN/commit/bc747a4651c1e08bd0a73bed08c4cb9fac99b4d5) |
| 'ssm_jup' | SSM-JUP (prominence) | see prominence release | ⚠️ | [prominence release](https://tinyurl.com/2u9zxtyh) |
| 'bd_jup' | BD-JUP (prominence) | see prominence release | ⚠️ | [prominence release](https://tinyurl.com/2u9zxtyh) |
| 'ssim' | SSIM | public formulation (Wang et al., 2004) | ✅ | — |
| 'lpips' | LPIPS (via prominence) | BSD-2-Clause | ✅ | [prominence release](https://tinyurl.com/2u9zxtyh) |
| 'dists' | DISTS (via prominence) | MIT | ✅ | [prominence release](https://tinyurl.com/2u9zxtyh) |
| 'ldl' | LDL-style residual-variance feature (via prominence) | Apache 2.0 | ✅ | [prominence release](https://tinyurl.com/2u9zxtyh) |
| 'dover' | DOVER | S-Lab License 1.0 | ❌ | ['f1ddc96'](https://github.com/VQAssessment/DOVER/commit/f1ddc96215bc7fbcf8f315c65d47905f339c3419) |
| 'desra' | DeSRA-style artifactness baseline | Apache 2.0 | ✅ | ['84e74fb'](https://github.com/TencentARC/DeSRA/commit/84e74fb6f50c0911e064a9f7a7bf7d4778c3abcf) |

SSM-JUP, BD-JUP, and the LPIPS/DISTS/LDL wrappers are taken from the prominence-aware artifact detection release at <https://tinyurl.com/2u9zxtyh>; consult that release for the licenses covering the prominence components themselves. The underlying LPIPS, DISTS, and LDL models retain their original licenses (BSD-2-Clause, MIT, and Apache 2.0).

### Datasets

| Dataset | License | Commercial | Source |
|---|---|:---:|---|
| [REDS](https://seungjunnah.github.io/Datasets/reds.html) | CC BY 4.0 | ✅ | [site](https://seungjunnah.github.io/Datasets/reds.html) |
| [LDV 3.0](https://github.com/RenYang-home/LDV_dataset) | CC BY (source videos); research use only (dataset) | ❌ | ['ccd3657'](https://github.com/RenYang-home/LDV_dataset/commit/ccd3657048738c07e85624f649f6e2fb536283e5) |

LDV 3.0 source videos carry Creative Commons Attribution, while the dataset is restricted to academic research (Yang et al., *AIM 2022*, [arXiv:2208.11184](https://arxiv.org/pdf/2208.11184)).

STAR ships two variants: the I2VGen-XL-based model under MIT, and the CogVideoX-5B-based model under the [CogVideoX License](https://huggingface.co/THUDM/CogVideoX-5b/blob/main/LICENSE).

## Citation

Pending acceptance. BibTeX for third-party SR methods, metrics, and source datasets is in [`CITATIONS.bib`](./CITATIONS.bib).
