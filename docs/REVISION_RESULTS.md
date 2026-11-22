# REVISION_RESULTS.md: paper revision experiments E1 to E6 (branch exp/paper-revision)
Criteria: `docs/PREREG_REVISION.md` (commit e48ed94, written before any run, unchanged). Every table below is generated from `docs/revision_csv/*.csv` by `scripts/revision_report.py`; each row names its run directory. No push.
## 0. Status and deviations
| trajectory | E1/E2/E3 job | run directory |
|---|---|---|
| int_slow_forward | DONE | 2026-11-22_152439_rev_bistro_interior_slow_forward |
| int_fast_turn | NOT AVAILABLE | - |
| int_static | NOT AVAILABLE | - |
| ext_slow_forward | NOT AVAILABLE | - |
| ext_static | NOT AVAILABLE | - |
| ext_turn_A | NOT AVAILABLE | - |
| ext_turn_B | NOT AVAILABLE | - |
| ext_turn_C | NOT AVAILABLE | - |

## Validity of the new jobs against the stored same-seed runs

Max abs difference between the recomputed LPIPS (seed 1 floor, step k = 3, FREEZE, BLUR) and the stored `frames.csv` of the existing oracle run of the same trajectory (same GPU type, T4):

| traj | run | old_run | max_abs_floor_s1 | max_abs_k3 | max_abs_freeze | max_abs_blur |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | runs/kaggle/m2-oracle-slow-forward/runs/2026-11-18_192858_m2_oracle_bistro_int_slow_forward | 0 | 0 | 0 | 0 |

## E1. Multi-seed seed floor

### Floor distribution (median over seeds 1..10 vs the single seed 1 floor)

| traj | run | n_frames | median_floor_mean | median_floor_p10 | median_floor_median | median_floor_p90 | single_s1_mean | single_s1_p10 | single_s1_median | single_s1_p90 | std_over_seeds_median | std_over_seeds_p90 | cv_median | cv_p90 | ratio_s1_over_median_p10 | ratio_s1_over_median_median | ratio_s1_over_median_p90 | frac_ratio_outside_0p7_1p4 | n_near_zero_median | n_near_zero_single | n_below_0p02_median | floor_min_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0.04408 | 0.03845 | 0.04369 | 0.04876 | 0.04464 | 0.03765 | 0.04352 | 0.0514 | 0.003675 | 0.007359 | 0.08505 | 0.1565 | 0.928 | 1.002 | 1.087 | 0.01342 | 0 | 0 | 0 | 0.03311 |

### R_k with the single seed floor and with the median floor (near zero floors, m < 0.01, excluded; the clamped columns include them with floor 0.01)

| traj | run | floor | k | n_used | n_excluded_near_zero | median | p10 | p90 | frac_below_1 | frac_below_0p5 | clamped_frac_below_1 | clamped_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 1 | 149 | 0 | 5.862 | 4.7 | 6.952 | 0 | 0 | 0 | 5.862 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 2 | 149 | 0 | 1.422 | 1.144 | 1.602 | 0.04698 | 0 | 0.04698 | 1.422 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 3 | 149 | 0 | 0.5957 | 0.5077 | 0.6741 | 1 | 0.08725 | 1 | 0.5957 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 4 | 149 | 0 | 0.3327 | 0.283 | 0.3743 | 1 | 1 | 1 | 0.3327 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 6 | 149 | 0 | 0.1047 | 0.08588 | 0.1259 | 1 | 1 | 1 | 0.1047 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 1 | 149 | 0 | 5.942 | 4.887 | 6.773 | 0 | 0 | 0 | 5.942 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 2 | 149 | 0 | 1.418 | 1.232 | 1.578 | 0.02013 | 0 | 0.02013 | 1.418 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 3 | 149 | 0 | 0.5999 | 0.5337 | 0.6572 | 1 | 0.04027 | 1 | 0.5999 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 4 | 149 | 0 | 0.3315 | 0.2868 | 0.3701 | 1 | 1 | 1 | 0.3315 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 6 | 149 | 0 | 0.1072 | 0.08868 | 0.1263 | 1 | 1 | 1 | 0.1072 |

### FREEZE and BLUR pass fractions and validity of each threshold

| traj | run | floor | n_used | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |

### Fraction of frames with R_3 below 1 and below 0.5

| traj | run | floor | n_used | frac_R3_below_1 | frac_R3_below_0p5 | D3_three_steps_within_floor |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 1 | 0.08725 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 1 | 0.04027 | True |

### Oracle k histograms (frames per k)

| traj | run | floor | threshold | hist | mode_share | constant |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 0.5x | {"3": 13, "4": 136} | 0.9128 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 1.0x | {"2": 7, "3": 142} | 0.953 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 2.0x | {"2": 148, "3": 1} | 0.9933 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 0.5x | {"3": 6, "4": 143} | 0.9597 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 1.0x | {"2": 3, "3": 146} | 0.9799 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 2.0x | {"2": 149} | 1 | True |

### Outdoor replication rule (turns A, B, C), oracle 0.5x

(no data yet)

### Acceptance decisions: single seed floor vs median floor

| traj | decision | single_s1 | median10 | changed |
|---|---|---|---|---|
| int_slow_forward | D1 validity 0.5x | True | True | False |
| int_slow_forward | D2 oracle constant 0.5x | True | True | False |
| int_slow_forward | D1 validity 1.0x | True | True | False |
| int_slow_forward | D2 oracle constant 1.0x | True | True | False |
| int_slow_forward | D1 validity 2.0x | False | False | False |
| int_slow_forward | D2 oracle constant 2.0x | True | True | False |
| int_slow_forward | D3 R_3<1 on >=90% of frames | True | True | False |
| int_slow_forward | frac R_3<1 moved by >5 pp | 1.0 | 1.0 | False |

**Decisions that change: 0 of 8.**

None change.

## E2. Second metrics (DISTS, linear space RMSE) with the same protocol

| traj | run | metric | floor | n_used | R3_median | R3_p10 | R3_p90 | frac_R3_below_1 | D3_three_steps_within_floor | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | single_s1 | 149 | 0.5957 | 0.5077 | 0.6741 | 1 | True | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | median10 | 149 | 0.5999 | 0.5337 | 0.6572 | 1 | True | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | single_s1 | 149 | 0.6718 | 0.5224 | 0.8142 | 1 | True | 0 | 0.2148 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | median10 | 149 | 0.66 | 0.5659 | 0.7692 | 1 | True | 0 | 0.1342 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | single_s1 | 149 | 0.5712 | 0.4908 | 0.6269 | 1 | True | 0 | 0.04027 | 1 | 0 | 0.0604 | 1 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | median10 | 149 | 0.5718 | 0.5165 | 0.6135 | 1 | True | 0 | 0.01342 | 1 | 0 | 0.02685 | 1 | True | True | False |

## E3. Closed loop of the fast configuration

### Per trajectory

| traj | run | n_used | n_near_zero_cl | spearman_t_q | lpips_fast_median | floor_cl_median | q_median_1_30 | q_median_31_60 | q_median_61_90 | q_median_91_120 | q_median_121_149 | q_median_first_1_30 | q_median_last_91_149 | rel_increase | drift_flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0 | -0.1567 | 0.2409 | 0.07209 | 2.9 | 3.633 | 3.643 | 3.315 | 2.905 | 2.9 | 3.208 | 0.1064 | False |

### Per window

| traj | run | window | n | q_median | lpips_fast_median | floor_cl_median |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 1-30 | 30 | 2.9 | 0.2657 | 0.09069 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 31-60 | 30 | 3.633 | 0.2767 | 0.07259 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 61-90 | 30 | 3.643 | 0.2444 | 0.06642 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 91-120 | 30 | 3.315 | 0.233 | 0.07074 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 121-149 | 29 | 2.905 | 0.2113 | 0.07257 |

## E4. Exterior decoder

NOT AVAILABLE: see section 0 and the deviations log.

## E5. Decomposition sensitivity (radius x epsilon)

Run directory: `2026-11-22_203824_rev_e5_sweep`. The (8, 1e-3) row reproduces the Gate A run `2026-11-20_162030_gate_a_demod_indoor` (M1 and flicker shares equal to 6 decimals).

| radius | eps | traj | frames | M1 | seed_low | flick_low | seed_high | flick_high | seed_R | flick_R | flick_n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0001 | slow_forward | 149 | 0.9776 | 0.4893 | 0.1979 | 0.3289 | 0.6073 | 0.1641 | 0.1818 | 148 |
| 4 | 0.0001 | fast_turn | 149 | 0.994 | 0.811 | 0.6713 | 0.1399 | 0.2873 | 0.03332 | 0.03575 | 148 |
| 4 | 0.0001 | static | 149 | 0.9582 | 0.4878 | 0.21 | 0.3214 | 0.606 | 0.1679 | 0.1703 | 148 |
| 4 | 0.001 | slow_forward | 149 | 0.9843 | 0.4759 | 0.1825 | 0.3439 | 0.6214 | 0.1641 | 0.1818 | 148 |
| 4 | 0.001 | fast_turn | 149 | 0.9981 | 0.8035 | 0.6628 | 0.1415 | 0.2987 | 0.03332 | 0.03575 | 148 |
| 4 | 0.001 | static | 149 | 0.966 | 0.4704 | 0.1906 | 0.337 | 0.6263 | 0.1679 | 0.1703 | 148 |
| 4 | 0.01 | slow_forward | 149 | 1.002 | 0.457 | 0.1641 | 0.3633 | 0.6381 | 0.1641 | 0.1818 | 148 |
| 4 | 0.01 | fast_turn | 149 | 1.007 | 0.7988 | 0.6445 | 0.1461 | 0.3195 | 0.03332 | 0.03575 | 148 |
| 4 | 0.01 | static | 149 | 0.987 | 0.4462 | 0.1623 | 0.3598 | 0.654 | 0.1679 | 0.1703 | 148 |
| 8 | 0.0001 | slow_forward | 149 | 0.9738 | 0.4237 | 0.1398 | 0.3991 | 0.6679 | 0.1641 | 0.1818 | 148 |
| 8 | 0.0001 | fast_turn | 149 | 0.9922 | 0.7759 | 0.6085 | 0.1662 | 0.3487 | 0.03332 | 0.03575 | 148 |
| 8 | 0.0001 | static | 149 | 0.9517 | 0.3823 | 0.1346 | 0.4176 | 0.6853 | 0.1679 | 0.1703 | 148 |
| 8 | 0.001 | slow_forward | 149 | 0.9797 | 0.4111 | 0.1337 | 0.4105 | 0.6734 | 0.1641 | 0.1818 | 148 |
| 8 | 0.001 | fast_turn | 149 | 0.9963 | 0.7743 | 0.5974 | 0.1704 | 0.3569 | 0.03332 | 0.03575 | 148 |
| 8 | 0.001 | static | 149 | 0.9601 | 0.3692 | 0.1248 | 0.4307 | 0.6952 | 0.1679 | 0.1703 | 148 |
| 8 | 0.01 | slow_forward | 149 | 0.9999 | 0.3936 | 0.1207 | 0.4316 | 0.6828 | 0.1641 | 0.1818 | 148 |
| 8 | 0.01 | fast_turn | 149 | 1.006 | 0.7683 | 0.583 | 0.1811 | 0.3765 | 0.03332 | 0.03575 | 148 |
| 8 | 0.01 | static | 149 | 0.9864 | 0.3454 | 0.1117 | 0.4523 | 0.7095 | 0.1679 | 0.1703 | 148 |
| 16 | 0.0001 | slow_forward | 149 | 0.9676 | 0.3591 | 0.1031 | 0.4652 | 0.703 | 0.1641 | 0.1818 | 148 |
| 16 | 0.0001 | fast_turn | 149 | 0.9899 | 0.7444 | 0.5453 | 0.2062 | 0.4167 | 0.03332 | 0.03575 | 148 |
| 16 | 0.0001 | static | 149 | 0.9449 | 0.2783 | 0.09085 | 0.5127 | 0.7281 | 0.1679 | 0.1703 | 148 |
| 16 | 0.001 | slow_forward | 149 | 0.9727 | 0.3471 | 0.09889 | 0.4754 | 0.7059 | 0.1641 | 0.1818 | 148 |
| 16 | 0.001 | fast_turn | 149 | 0.9933 | 0.7414 | 0.5327 | 0.2137 | 0.4302 | 0.03332 | 0.03575 | 148 |
| 16 | 0.001 | static | 149 | 0.9526 | 0.2657 | 0.08378 | 0.5248 | 0.733 | 0.1679 | 0.1703 | 148 |
| 16 | 0.01 | slow_forward | 149 | 0.9947 | 0.3329 | 0.0895 | 0.4867 | 0.7124 | 0.1641 | 0.1818 | 148 |
| 16 | 0.01 | fast_turn | 149 | 1.004 | 0.7386 | 0.5147 | 0.2274 | 0.4457 | 0.03332 | 0.03575 | 148 |
| 16 | 0.01 | static | 149 | 0.9844 | 0.2491 | 0.07674 | 0.5422 | 0.7387 | 0.1679 | 0.1703 | 148 |

### Does fine scale > smooth hold on slow_forward and static?

| radius | eps | slow_high_gt_low | static_high_gt_low | slow_high_minus_low | static_high_minus_low | holds |
|---|---|---|---|---|---|---|
| 4 | 0.0001 | True | True | 0.4095 | 0.396 | True |
| 4 | 0.001 | True | True | 0.439 | 0.4358 | True |
| 4 | 0.01 | True | True | 0.4739 | 0.4917 | True |
| 8 | 0.0001 | True | True | 0.5282 | 0.5508 | True |
| 8 | 0.001 | True | True | 0.5396 | 0.5704 | True |
| 8 | 0.01 | True | True | 0.5621 | 0.5978 | True |
| 16 | 0.0001 | True | True | 0.5999 | 0.6372 | True |
| 16 | 0.001 | True | True | 0.607 | 0.6492 | True |
| 16 | 0.01 | True | True | 0.6229 | 0.662 | True |

## E6. Relative latency on a T4

NOT AVAILABLE.

