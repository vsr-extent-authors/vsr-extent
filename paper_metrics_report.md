# VSR-Extent paper metric tables

Generated: `2026-05-06T15:44:22.504633+00:00`
Script: `paper-metric-report-2026-05-parquet-metrics`
Final primary subjective rows: 3175
Joined metric rows: 34925

## Table: Metric prediction of crowd binary labels (main paper, `tab:metrics-predict`)

| Metric | Pooled Presence | Pooled Large | Pooled Persistent | Within-strata Presence | Within-strata Large | Within-strata Persistent |
| --- | --- | --- | --- | --- | --- | --- |
| DeSRA | 0.691 [0.67, 0.71] | 0.705 [0.69, 0.72] | 0.688 [0.67, 0.70] | 0.595 | 0.611 | 0.605 |
| BD-JUP | 0.674 [0.66, 0.69] | 0.695 [0.68, 0.71] | 0.673 [0.65, 0.69] | 0.680 | 0.706 | 0.681 |
| SSM-JUP | 0.784 [0.77, 0.80] | 0.815 [0.80, 0.83] | 0.782 [0.76, 0.80] | 0.583 | 0.645 | 0.571 |
| LDL-style | 0.754 [0.74, 0.77] | 0.772 [0.76, 0.79] | 0.753 [0.74, 0.77] | 0.677 | 0.703 | 0.671 |
| DISTS | 0.727 [0.71, 0.74] | 0.759 [0.74, 0.78] | 0.726 [0.71, 0.74] | 0.666 | 0.705 | 0.663 |
| LPIPS | 0.655 [0.63, 0.67] | 0.675 [0.66, 0.69] | 0.650 [0.63, 0.67] | 0.629 | 0.635 | 0.622 |
| SSIM | 0.708 [0.69, 0.73] | 0.743 [0.73, 0.76] | 0.712 [0.69, 0.73] | 0.688 | 0.729 | 0.687 |
| tOF | 0.432 [0.41, 0.45] | 0.418 [0.40, 0.44] | 0.407 [0.39, 0.43] | 0.345 | 0.303 | 0.312 |
| tLP | 0.675 [0.66, 0.69] | 0.729 [0.71, 0.75] | 0.674 [0.66, 0.69] | 0.518 | 0.541 | 0.489 |
| VMAF | 0.768 [0.75, 0.78] | 0.809 [0.79, 0.83] | 0.775 [0.76, 0.79] | 0.687 | 0.772 | 0.712 |
| DOVER | 0.544 [0.52, 0.56] | 0.573 [0.55, 0.59] | 0.551 [0.53, 0.57] | 0.668 | 0.753 | 0.669 |

## Table: Within corpus/method AUCs per corpus (supplement, `tab:supp-metrics-within`)

| Metric | REDS Presence | REDS Large | REDS Persistent | LDV3 Presence | LDV3 Large | LDV3 Persistent |
| --- | --- | --- | --- | --- | --- | --- |
| DeSRA | 0.614 | 0.616 | 0.625 | 0.576 | 0.606 | 0.585 |
| BD-JUP | 0.727 | 0.687 | 0.697 | 0.633 | 0.724 | 0.664 |
| SSM-JUP | 0.609 | 0.642 | 0.563 | 0.557 | 0.647 | 0.579 |
| LDL-style | 0.692 | 0.669 | 0.651 | 0.662 | 0.737 | 0.691 |
| DISTS | 0.702 | 0.705 | 0.682 | 0.631 | 0.706 | 0.644 |
| LPIPS | 0.671 | 0.618 | 0.643 | 0.587 | 0.653 | 0.600 |
| SSIM | 0.720 | 0.699 | 0.689 | 0.656 | 0.760 | 0.686 |
| tOF | 0.410 | 0.345 | 0.378 | 0.281 | 0.260 | 0.246 |
| tLP | 0.554 | 0.535 | 0.504 | 0.482 | 0.546 | 0.475 |
| VMAF | 0.688 | 0.784 | 0.708 | 0.686 | 0.760 | 0.715 |
| DOVER | 0.656 | 0.753 | 0.647 | 0.679 | 0.753 | 0.691 |

## Table: Retrospective metric-location disagreement (supplement, `tab:supp-location-disagreement`)

| Metric pair | n | Mean dist. | Median | P90 | P95 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| LPIPS vs. SSM-JUP | 1759 | 0.356 | 0.340 | 0.609 | 0.692 | 0.945 |
| SSM-JUP vs. DeSRA | 1759 | 0.324 | 0.304 | 0.568 | 0.669 | 1.001 |
| DISTS vs. SSM-JUP | 1759 | 0.320 | 0.291 | 0.577 | 0.659 | 0.982 |
| LDL-style vs. DeSRA | 1761 | 0.282 | 0.257 | 0.508 | 0.592 | 0.900 |
| DISTS vs. DeSRA | 1761 | 0.215 | 0.185 | 0.412 | 0.495 | 0.954 |
| SSIM vs. BD-JUP | 1761 | 0.180 | 0.148 | 0.368 | 0.451 | 0.889 |

## Table: Metric redundancy for mean score aggregates (supplement, `tab:supp-metric-redundancy`)

| Metric A | Metric B | n | Spearman ρ | Pearson r |
| --- | --- | --- | --- | --- |
| DISTS | LPIPS | 3175 | 0.891 | 0.851 |
| BD-JUP | SSIM | 3175 | 0.881 | 0.867 |
| DISTS | SSIM | 3175 | 0.876 | 0.866 |
| BD-JUP | LDL-style | 3175 | 0.873 | 0.797 |
| LDL-style | SSIM | 3175 | 0.845 | 0.762 |
| BD-JUP | LPIPS | 3175 | 0.811 | 0.774 |
| BD-JUP | DISTS | 3175 | 0.799 | 0.784 |
| DeSRA | LPIPS | 3175 | 0.779 | 0.758 |
| DeSRA | DISTS | 3175 | 0.761 | 0.695 |
| LPIPS | SSIM | 3175 | 0.756 | 0.692 |

## Table: Top method-adjusted correlations (supplement, `tab:supp-method-adjusted-correlations`)

| Metric | Feature | n | Spearman ρ | Pearson r |
| --- | --- | --- | --- | --- |
| SSIM | `score_top5pct` | 3175 | 0.373 | 0.370 |
| SSIM | `score_top1pct` | 3175 | 0.371 | 0.333 |
| SSIM | `score_top10pct` | 3175 | 0.360 | 0.363 |
| BD-JUP | `score_top10pct` | 3175 | 0.340 | 0.328 |
| BD-JUP | `score_support_mean` | 3175 | 0.337 | 0.316 |
| SSIM | `score_support_mean` | 3175 | 0.335 | 0.309 |
| VMAF | `score_mean` | 3175 | 0.334 | 0.340 |
| BD-JUP | `score_mean` | 3175 | 0.331 | 0.284 |
| LDL-style | `score_top10pct` | 3175 | 0.320 | 0.267 |
| LDL-style | `score_mean` | 3175 | 0.320 | 0.258 |
