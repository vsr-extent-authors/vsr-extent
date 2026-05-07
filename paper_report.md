## Table 2 (tab:composition): Dataset composition

| Corpus | Source clips | Methods | Annotated SR clips |
| --- | --- | --- | --- |
| REDS-hard | 270 | 5 | 1350 |
| LDV3 | 365 | 5 | 1825 |
| **Total** | 635 | 5 | 3175 |


## Table 4 (tab:reliability): Inter-annotator agreement

| Round | View | Median K | Pairwise | Krippendorff α | Gwet AC1 |
| --- | --- | --- | --- | --- | --- |
| Initial REDS | Five-way label | 30.0 | 0.531 | 0.237 [0.22, 0.25] | 0.439 |
| Initial REDS | Artifact presence | 30.0 | 0.700 | 0.317 [0.29, 0.34] | 0.452 |
| Initial REDS | Large-vs-rest | 30.0 | 0.686 | 0.310 [0.29, 0.33] | 0.374 |
| Initial REDS | Persistent-vs-rest | 30.0 | 0.691 | 0.327 [0.31, 0.35] | 0.393 |
| Extension | Five-way label | 34.0 | 0.546 | 0.242 [0.23, 0.25] | 0.457 |
| Extension | Artifact presence | 34.0 | 0.682 | 0.293 [0.28, 0.31] | 0.398 |
| Extension | Large-vs-rest | 34.0 | 0.699 | 0.321 [0.31, 0.33] | 0.403 |
| Extension | Persistent-vs-rest | 34.0 | 0.682 | 0.305 [0.29, 0.32] | 0.368 |


## Table 5 (tab:permethod-endpoints): Per-method binary label rates

| Corpus | Method | n | Any | Large | Persistent | Large \| any (CI) | Persistent \| any (CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| REDS-hard | DOVE | 270 | 13.9% | 0.7% | 5.6% | 5.4% [1.5%, 17.7%] | 41.7% [27.1%, 57.8%] |
| REDS-hard | RealBasicVSR | 270 | 28.0% | 6.7% | 16.5% | 24.7% [16.2%, 35.6%] | 62.9% [51.1%, 73.2%] |
| REDS-hard | RealViformer | 270 | 29.9% | 8.6% | 18.4% | 29.5% [20.5%, 40.4%] | 64.5% [53.3%, 74.3%] |
| REDS-hard | STAR | 270 | 66.5% | 32.2% | 50.8% | 50.0% [42.6%, 57.4%] | 79.2% [72.4%, 84.6%] |
| REDS-hard | Upscale-A-Video | 270 | 97.0% | 86.1% | 91.5% | 88.8% [84.3%, 92.1%] | 94.3% [90.8%, 96.5%] |
| LDV3 | DOVE | 365 | 28.9% | 9.1% | 21.1% | 32.7% [24.3%, 42.3%] | 75.2% [66.0%, 82.6%] |
| LDV3 | RealBasicVSR | 365 | 46.8% | 24.5% | 38.0% | 54.3% [46.6%, 61.7%] | 84.6% [78.2%, 89.3%] |
| LDV3 | RealViformer | 365 | 56.9% | 35.8% | 45.1% | 64.5% [57.7%, 70.8%] | 81.4% [75.4%, 86.2%] |
| LDV3 | STAR | 365 | 88.9% | 73.5% | 79.3% | 83.8% [79.3%, 87.5%] | 90.4% [86.7%, 93.2%] |
| LDV3 | Upscale-A-Video | 365 | 93.6% | 79.1% | 86.5% | 85.2% [81.0%, 88.6%] | 93.5% [90.3%, 95.6%] |


## Table 6 (tab:paired): Paired exact McNemar tests

| Corpus | Label | Matched source groups | Pair n min/median/max | Significant pairs | Non-significant / closest |
| --- | --- | --- | --- | --- | --- |
| REDS-hard | artifact presence | 270 | 257 / 261.0 / 266 | 9 / 10 | RealBasicVSR vs RealViformer (27.4% vs 30.1%, pair n=259, p=0.2962) |
| REDS-hard | large-vs-rest | 270 | 260 / 264.5 / 269 | 9 / 10 | RealBasicVSR vs RealViformer (6.7% vs 8.2%, pair n=267, p=0.5235) |
| REDS-hard | persistent-vs-rest | 270 | 258 / 263.5 / 269 | 9 / 10 | RealBasicVSR vs RealViformer (15.3% vs 17.6%, pair n=262, p=0.2863) |
| LDV3 | artifact presence | 365 | 350 / 356.0 / 357 | 9 / 10 | STAR vs Upscale-A-Video (89.4% vs 93.8%, pair n=357, p=0.0070) |
| LDV3 | large-vs-rest | 365 | 355 / 358.0 / 362 | 9 / 10 | STAR vs Upscale-A-Video (73.5% vs 78.8%, pair n=358, p=0.0183) |
| LDV3 | persistent-vs-rest | 365 | 352 / 356.0 / 359 | 9 / 10 | RealBasicVSR vs RealViformer (38.5% vs 44.7%, pair n=356, p=0.0103) |


## Table tab:supp-primary-composition: Primary release composition

| Corpus / method group | Source of primary labels | Items |
| --- | --- | --- |
| REDS-hard: DOVE, STAR, Upscale-A-Video | Initial REDS round | 810 |
| REDS-hard: RealBasicVSR, RealViformer | Extension round | 540 |
| LDV3: all five methods | Extension round | 1825 |
| **Primary release** | **Union** | **3175** |


## Table tab:supp-filter-pages: Assignment-level hidden-control filtering

| Assignment source | Wrong controls to fail page | Approved pages | Failed pages | Approved rows | Rows removed | Rows retained |
| --- | --- | --- | --- | --- | --- | --- |
| Historical bbox pilot | 1 | 1047 | 731 | 15115 | 10655 | 4460 |
| Center-crop pilot screening | 2 | 100 | 27 | 1324 | 284 | 1040 |
| Center-crop pilot top-up | 2 | 179 | 27 | 2553 | 394 | 2159 |
| Initial REDS screening | 2 | 699 | 100 | 10401 | 1488 | 8913 |
| Initial REDS top-up | 2 | 1411 | 127 | 20981 | 1897 | 19084 |
| Clean-tier validation | 2 | 42 | 8 | 528 | 84 | 444 |
| Extension screening | 2 | 2532 | 318 | 37837 | 4759 | 33078 |
| Extension top-up | 2 | 4134 | 345 | 61977 | 5173 | 56804 |
| **Total** | --- | 10144 | 1683 | 150716 | 24734 | 125982 |


## Crowd accounting: Crowd accounting (effort and timing)

| Purpose | Scope | Pools | Approved pages | Approved workers | Pages with valid time | Median page time [IQR], min | Winsorized worker-hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primary release annotation pools | {v6, v6.1, v7, v7.1} | {v6}, {v6.1}, {v7}, {v7.1} | 8776 | 1103 | 8776 | 3.0 [2.2, 4.9] | 616.0 |
| production including clean-tier validation | {v6, v6.1, v6.2, v7, v7.1} | {v6}, {v6.1}, {v6.2}, {v7}, {v7.1} | 8818 | 1103 | 8818 | 3.0 [2.2, 4.9] | 618.2 |


## Table tab:supp-control-accuracy: Control accuracy after filter

| Assignment source | Gold responses | Q1 acc. | Q2a acc. | Q2b acc. | Full 5-way acc. |
| --- | --- | --- | --- | --- | --- |
| Center-crop pilot screening | 219 | 84.5% | 80/109 (73.4%) | 75/109 (68.8%) | 177/219 (80.8%) |
| Center-crop pilot top-up | 456 | 95.0% | 220/244 (90.2%) | 196/244 (80.3%) | 396/456 (86.8%) |
| Initial REDS screening | 1797 | 90.8% | 809/873 (92.7%) | 760/873 (87.1%) | 1553/1797 (86.4%) |
| Initial REDS top-up | 3852 | 92.2% | 1748/1910 (91.5%) | 1673/1910 (87.6%) | 3397/3852 (88.2%) |
| Clean-tier validation | 102 | 83.3% | 48/56 (85.7%) | 44/56 (78.6%) | 81/102 (79.4%) |
| Extension screening | 6642 | 92.2% | 3002/3267 (91.9%) | 2889/3267 (88.4%) | 5891/6642 (88.7%) |
| Extension top-up | 11367 | 93.0% | 5245/5625 (93.2%) | 5079/5625 (90.3%) | 10205/11367 (89.8%) |


## Table tab:supp-fiveway-ties: Five-way most-voted ties

| Source | Rows | Five-way most-voted ties | Share |
| --- | --- | --- | --- |
| Initial REDS round | 810 | 15 | 1.9% |
| Extension round | 2365 | 34 | 1.4% |
| Primary release | 3175 | 49 | 1.5% |


## Table tab:supp-overall-endpoints: Overall binary labels in primary release

| Label | Non-tie denominator | Ties / missing | Positive rate |
| --- | --- | --- | --- |
| Artifact presence | 3124 | 51 | 56.4% |
| Large-vs-rest | 3145 | 30 | 36.9% |
| Persistent-vs-rest | 3135 | 40 | 46.6% |


## Table tab:supp-fiveway-distribution: Per-method five-way distribution (percent)

| Corpus | Method | n | NA | PS | PL | MS | ML |
| --- | --- | --- | --- | --- | --- | --- | --- |
| REDS-hard | DOVE | 270 | 95.9 | 0.0 | 3.3 | 0.7 | 0.0 |
| REDS-hard | RealBasicVSR | 270 | 84.1 | 1.9 | 13.0 | 1.1 | 0.0 |
| REDS-hard | RealViformer | 270 | 81.9 | 1.5 | 15.9 | 0.7 | 0.0 |
| REDS-hard | STAR | 270 | 49.6 | 1.5 | 48.1 | 0.7 | 0.0 |
| REDS-hard | Upscale-A-Video | 270 | 7.4 | 0.7 | 91.5 | 0.4 | 0.0 |
| LDV3 | DOVE | 365 | 81.6 | 1.6 | 16.4 | 0.3 | 0.0 |
| LDV3 | RealBasicVSR | 365 | 64.4 | 4.4 | 31.2 | 0.0 | 0.0 |
| LDV3 | RealViformer | 365 | 54.2 | 2.2 | 41.9 | 1.1 | 0.5 |
| LDV3 | STAR | 365 | 20.8 | 0.3 | 78.6 | 0.3 | 0.0 |
| LDV3 | Upscale-A-Video | 365 | 12.9 | 1.9 | 84.9 | 0.3 | 0.0 |


## Table tab:supp-endpoint-sensitivity: Aggregation rule comparison

| Label | Binary ties | Non-tie rows | Binary positive rate | Five-way-derived positive rate | Disagreements |
| --- | --- | --- | --- | --- | --- |
| artifact presence | 51 | 3124 | 56.4% | 46.7% | 301/3124 (9.6%) |
| large-vs-rest | 30 | 3145 | 36.9% | 43.3% | 203/3145 (6.5%) |
| persistent-vs-rest | 40 | 3135 | 46.6% | 45.4% | 92/3135 (2.9%) |


## Table tab:supp-bbox-operational: Historical bbox pilot: operational summary

| Quantity | Value |
| --- | --- |
| v4 main items with valid majority label | 172 |
| Median K | 22.0 |
| Median majority consensus | 56.0% |
| Any artifact majority | 81 / 172 (47.1%) |
| Bbox-positive majority | 66 / 172 (38.4%) |
| Metric-bbox localizable majority | 31 / 172 (18.0%) |
| Localizable among artifact-majority | 31 / 81 (38.3%) |


## Table tab:supp-bbox-labels: Historical bbox pilot: majority label distribution

| Majority label | Count | Share |
| --- | --- | --- |
| box_enough | 12 | 7.0% |
| few_more_boxes | 19 | 11.0% |
| distributed | 35 | 20.3% |
| outside_box | 15 | 8.7% |
| no_artifact | 91 | 52.9% |
| **Localizable** | 31 | 18.0% |


## Table tab:supp-bbox-reliability: Historical bbox pilot reliability

| View | Items | Median K | Pairwise | Krippendorff α | Gwet AC1 |
| --- | --- | --- | --- | --- | --- |
| Five-way bbox label | 172 | 22.0 | 0.409 | 0.171 [0.15, 0.20] | 0.283 |
| Artifact presence, task-native | 172 | 22.0 | 0.629 | 0.233 [0.19, 0.27] | 0.262 |
| Bbox-positive / Q1 yes | 172 | 22.0 | 0.622 | 0.213 [0.17, 0.26] | 0.272 |
| Metric-bbox localizable-vs-rest | 172 | 22.0 | 0.722 | 0.177 [0.12, 0.22] | 0.594 |


## Table tab:supp-cc-agreement: Center-crop pilot reliability

| View | Items | Median K | Pairwise | Krippendorff α | Gwet AC1 |
| --- | --- | --- | --- | --- | --- |
| Five-way label | 121 | 21.0 | 0.484 | 0.201 [0.16, 0.24] | 0.384 |
| Artifact presence | 121 | 21.0 | 0.637 | 0.275 [0.22, 0.32] | 0.275 |
| Large-vs-rest | 121 | 21.0 | 0.704 | 0.265 [0.21, 0.32] | 0.503 |
| Persistent-vs-rest | 121 | 21.0 | 0.655 | 0.277 [0.23, 0.33] | 0.339 |


## Table tab:supp-pilot-topup: Center-crop pilot: label changes after additional votes

| Label | Comparable n | Ties / excluded | Flips | Flip rate |
| --- | --- | --- | --- | --- |
| Five-way label | 120 | 0 | 13 | 10.8% |
| artifact presence | 109 | 11 | 21 | 19.3% |
| large-vs-rest | 110 | 10 | 7 | 6.4% |
| persistent-vs-rest | 111 | 9 | 13 | 11.7% |


## Table tab:supp-vote-calibration: Pilot vote-depth calibration

| View | Status | Reference items | K=5 avg match | Min K for ≥95% avg match |
| --- | --- | --- | --- | --- |
| Artifact presence | Primary screening evidence | 120 | 85.8% | 15 |
| Large-vs-rest | Primary screening evidence | 120 | 91.2% | 11 |
| Five-way label | Descriptive | 120 | 82.1% | 15 |


## Table tab:supp-topup-migration: Initial REDS top-up: vote depth and label migration

| Quantity | Value |
| --- | --- |
| Items with retained top-up votes | 664 |
| Screening K min / median / max | 5 / 9.0 / 15 |
| Additional top-up K min / median / max | 13 / 22.0 / 33 |
| Pooled K min / median / max | 18 / 31.0 / 47 |

| Label | Comparable n | Ties / excluded | Flips | Flip rate |
| --- | --- | --- | --- | --- |
| Five-way label | 664 | 0 | 91 | 91 / 664 (13.7%) |
| artifact presence | 624 | 40 | 61 | 61 / 624 (9.8%), ties/excluded = 40 |
| large-vs-rest | 618 | 46 | 61 | 61 / 618 (9.9%), ties/excluded = 46 |
| persistent-vs-rest | 632 | 32 | 61 | 61 / 632 (9.7%), ties/excluded = 32 |


## Table tab:supp-k15-stability: K=15 stability calibration on primary release

| View | Reference items | Exact K items | Nontrivial K>15 | Reference ties skipped | Avg match |
| --- | --- | --- | --- | --- | --- |
| Artifact presence | 2522 | 22 | 2500 | 41 | 93.2% |
| Large-vs-rest | 2537 | 22 | 2515 | 26 | 93.6% |
| Persistent-vs-rest | 2527 | 22 | 2505 | 36 | 93.4% |
| Five-way label | 2563 | 22 | 2541 | 0 | 91.1% |


## Table tab:supp-clean-validation: Clean-tier validation summary

| Quantity | Value |
| --- | --- |
| Validation retained main items | 30 |
| Pre-validation K min / median / max | 5 / 8.0 / 13 |
| Additional validation K min / median / max | 10 / 11.0 / 13 |
| Post-validation K min / median / max | 15 / 20.0 / 26 |
| Five-way label flips | 0 / 30 (0.0%) |
| Any-artifact flips | 1 / 30 (3.3%); Wilson 95% CI [0.6%, 16.7%] |
| Large-artifact flips | 0 / 30 (0.0%); Wilson 95% CI [0.0%, 11.4%] |
| Persistent-artifact flips | 0 / 29 (0.0%); Wilson 95% CI [0.0%, 11.7%] |

| Method | Validation items |
| --- | --- |
| DOVE | 26 |
| STAR | 4 |
| Upscale-A-Video | 0 |


## Table tab:supp-component-reliability: Component reliability decomposition

| Round | Component | View | Items | Median K | Pairwise | α | AC1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Initial REDS | Screening-only | Five-way label | 810 | 9.0 | 0.523 | 0.269 | 0.428 |
| Initial REDS | Screening-only | Artifact presence | 810 | 9.0 | 0.694 | 0.357 | 0.410 |
| Initial REDS | Screening-only | Large-vs-rest | 810 | 9.0 | 0.683 | 0.338 | 0.382 |
| Initial REDS | Screening-only | Persistent-vs-rest | 810 | 9.0 | 0.702 | 0.388 | 0.405 |
| Initial REDS | Top-up-only | Five-way label | 664 | 22.0 | 0.490 | 0.218 | 0.390 |
| Initial REDS | Top-up-only | Artifact presence | 664 | 22.0 | 0.690 | 0.289 | 0.451 |
| Initial REDS | Top-up-only | Large-vs-rest | 664 | 22.0 | 0.645 | 0.295 | 0.291 |
| Initial REDS | Top-up-only | Persistent-vs-rest | 664 | 22.0 | 0.658 | 0.297 | 0.336 |
| Extension | Screening-only | Five-way label | 2365 | 10.0 | 0.530 | 0.273 | 0.439 |
| Extension | Screening-only | Artifact presence | 2365 | 10.0 | 0.676 | 0.344 | 0.358 |
| Extension | Screening-only | Large-vs-rest | 2365 | 10.0 | 0.696 | 0.361 | 0.426 |
| Extension | Screening-only | Persistent-vs-rest | 2365 | 10.0 | 0.676 | 0.349 | 0.355 |
| Extension | Top-up-only | Five-way label | 1775 | 25.0 | 0.493 | 0.212 | 0.395 |
| Extension | Top-up-only | Artifact presence | 1775 | 25.0 | 0.661 | 0.242 | 0.387 |
| Extension | Top-up-only | Large-vs-rest | 1775 | 25.0 | 0.645 | 0.289 | 0.291 |
| Extension | Top-up-only | Persistent-vs-rest | 1775 | 25.0 | 0.644 | 0.266 | 0.305 |


## Table tab:supp-endpoint-concordance: Pairwise label concordance

| Scope | Label pair | Non-tie n | Ties | Rate A | Rate B | Both + | A only | B only | Discordant | κ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | artifact presence vs large-vs-rest | 3097 | 78 | 56.0% | 37.5% | 1160 | 574 | 0 | 574 | 0.640 |
| all | artifact presence vs persistent-vs-rest | 3087 | 88 | 55.8% | 47.3% | 1461 | 263 | 0 | 263 | 0.831 |
| all | large-vs-rest vs persistent-vs-rest | 3111 | 64 | 37.2% | 46.2% | 1147 | 10 | 291 | 301 | 0.803 |
| REDS-hard | artifact presence vs large-vs-rest | 1316 | 34 | 46.8% | 27.1% | 357 | 259 | 0 | 259 | 0.595 |
| REDS-hard | artifact presence vs persistent-vs-rest | 1312 | 38 | 46.6% | 37.2% | 488 | 124 | 0 | 124 | 0.808 |
| REDS-hard | large-vs-rest vs persistent-vs-rest | 1322 | 28 | 27.0% | 36.1% | 354 | 3 | 123 | 126 | 0.781 |
| LDV3 | artifact presence vs large-vs-rest | 1781 | 44 | 62.8% | 45.1% | 803 | 315 | 0 | 315 | 0.655 |
| LDV3 | artifact presence vs persistent-vs-rest | 1775 | 50 | 62.6% | 54.8% | 973 | 139 | 0 | 139 | 0.839 |
| LDV3 | large-vs-rest vs persistent-vs-rest | 1789 | 36 | 44.7% | 53.7% | 793 | 7 | 168 | 175 | 0.806 |


## Table tab:supp-consensus-rates: Consensus-threshold sensitivity

| Consensus threshold | Retained rows | Retained share | Artifact presence | Large-vs-rest | Persistent-vs-rest | REDS-hard ρ any/large/persistent | LDV3 ρ any/large/persistent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ≥0.50 | 2573 | 81.0% | 46.0% (n=2522) | 44.2% (n=2556) | 44.8% (n=2567) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ≥0.60 | 2005 | 63.1% | 44.4% (n=2005) | 44.2% (n=2005) | 44.4% (n=2005) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ≥0.667 | 1689 | 53.2% | 43.3% (n=1689) | 43.3% (n=1689) | 43.3% (n=1689) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ≥0.75 | 1257 | 39.6% | 42.0% (n=1257) | 42.0% (n=1257) | 42.0% (n=1257) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| ≥0.80 | 1011 | 31.8% | 40.6% (n=1011) | 40.6% (n=1011) | 40.6% (n=1011) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |


## Ranking stability: Ranking stability across analytical choices

| Comparison | Corpus | Methods | Spearman ρ |
| --- | --- | --- | --- |
| Binary vs 5-way-derived, artifact presence | REDS-hard | 5 | 1.00 |
| Binary vs 5-way-derived, artifact presence | LDV3 | 5 | 1.00 |
| Binary vs 5-way-derived, large-vs-rest | REDS-hard | 5 | 1.00 |
| Binary vs 5-way-derived, large-vs-rest | LDV3 | 5 | 1.00 |
| Binary vs 5-way-derived, persistent-vs-rest | REDS-hard | 5 | 1.00 |
| Binary vs 5-way-derived, persistent-vs-rest | LDV3 | 5 | 1.00 |
| Cross-corpus REDS-hard vs LDV3, artifact presence | --- | 5 | 1.00 |
| Cross-corpus REDS-hard vs LDV3, large-vs-rest | --- | 5 | 1.00 |
| Cross-corpus REDS-hard vs LDV3, persistent-vs-rest | --- | 5 | 1.00 |


## Table tab:supp-paired-near-threshold: Non-significant and near-threshold paired comparisons

| Corpus | Label | Pair | Pair n | Rate A | Rate B | Only A / Only B | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LDV3 | artifact presence | STAR vs Upscale-A-Video | 357 | 89.4% | 93.8% | 8 / 24 | 0.0070 |
| LDV3 | large-vs-rest | STAR vs Upscale-A-Video | 358 | 73.5% | 78.8% | 20 / 39 | 0.0183 |
| LDV3 | persistent-vs-rest | STAR vs Upscale-A-Video | 356 | 79.5% | 86.2% | 12 / 36 | 7.2e-04 |
| LDV3 | persistent-vs-rest | RealBasicVSR vs RealViformer | 356 | 38.5% | 44.7% | 23 / 45 | 0.0103 |
| REDS-hard | artifact presence | RealBasicVSR vs RealViformer | 259 | 27.4% | 30.1% | 13 / 20 | 0.2962 |
| REDS-hard | large-vs-rest | RealBasicVSR vs RealViformer | 267 | 6.7% | 8.2% | 9 / 13 | 0.5235 |
| REDS-hard | persistent-vs-rest | RealBasicVSR vs RealViformer | 262 | 15.3% | 17.6% | 8 / 14 | 0.2863 |
