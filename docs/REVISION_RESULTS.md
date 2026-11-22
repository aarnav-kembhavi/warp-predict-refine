# REVISION_RESULTS.md: paper revision experiments E1 to E6 (branch exp/paper-revision)
Criteria: `docs/PREREG_REVISION.md` (commit e48ed94, written before any run, unchanged). Every table below is generated from `docs/revision_csv/*.csv` by `scripts/revision_report.py`; each row names its run directory. No push.
## 0. Status and deviations
| trajectory | E1/E2/E3 job | run directory |
|---|---|---|
| int_slow_forward | DONE | 2026-11-22_152439_rev_bistro_interior_slow_forward |
| int_fast_turn | NOT AVAILABLE | - |
| int_static | DONE | 2026-11-22_164741_rev_bistro_interior_static |
| ext_slow_forward | DONE | 2026-11-22_185033_rev_bistro_exterior_slow_forward |
| ext_static | NOT AVAILABLE | - |
| ext_turn_A | DONE | 2026-11-22_183142_rev_bistro_exterior_fast_turn |
| ext_turn_B | NOT AVAILABLE | - |
| ext_turn_C | NOT AVAILABLE | - |

## Validity of the new jobs against the stored same-seed runs

Max abs difference between the recomputed LPIPS (seed 1 floor, step k = 3, FREEZE, BLUR) and the stored `frames.csv` of the existing oracle run of the same trajectory (same GPU type, T4):

| traj | run | old_run | max_abs_floor_s1 | max_abs_k3 | max_abs_freeze | max_abs_blur |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | runs/kaggle/m2-oracle-slow-forward/runs/2026-11-18_192858_m2_oracle_bistro_int_slow_forward | 0 | 0 | 0 | 0 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | runs/kaggle/m2-oracle-static/runs/2026-11-18_192856_m2_oracle_bistro_int_static | 0 | 0 | 0 | 0 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | runs/kaggle/m2-oracle-ext-sf2/runs/2026-11-18_214802_m2_oracle_bistro_ext_slow_forward | 0 | 0 | 0 | 0 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn | 0 | 0 | 0 | 0 |

## E1. Multi-seed seed floor

### Floor distribution (median over seeds 1..10 vs the single seed 1 floor)

| traj | run | n_frames | median_floor_mean | median_floor_p10 | median_floor_median | median_floor_p90 | single_s1_mean | single_s1_p10 | single_s1_median | single_s1_p90 | std_over_seeds_median | std_over_seeds_p90 | cv_median | cv_p90 | ratio_s1_over_median_p10 | ratio_s1_over_median_median | ratio_s1_over_median_p90 | frac_ratio_outside_0p7_1p4 | n_near_zero_median | n_near_zero_single | n_below_0p02_median | floor_min_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0.04408 | 0.03845 | 0.04369 | 0.04876 | 0.04464 | 0.03765 | 0.04352 | 0.0514 | 0.003675 | 0.007359 | 0.08505 | 0.1565 | 0.928 | 1.002 | 1.087 | 0.01342 | 0 | 0 | 0 | 0.03311 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 149 | 0.05371 | 0.03611 | 0.05293 | 0.07209 | 0.05548 | 0.03046 | 0.05515 | 0.07939 | 0.01252 | 0.03156 | 0.2682 | 0.6373 | 0.7605 | 0.9894 | 1.364 | 0.1544 | 0 | 0 | 1 | 0.01989 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 149 | 0.05983 | 0.02763 | 0.05169 | 0.09429 | 0.06548 | 0.02441 | 0.05246 | 0.1114 | 0.01915 | 0.06053 | 0.3909 | 1.238 | 0.7307 | 0.985 | 1.637 | 0.2081 | 0 | 1 | 5 | 0.01219 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 0.1054 | 0.05273 | 0.1005 | 0.1664 | 0.11 | 0.05404 | 0.1032 | 0.1711 | 0.01362 | 0.0359 | 0.1599 | 0.3252 | 0.887 | 1.001 | 1.244 | 0.04027 | 0 | 0 | 0 | 0.0276 |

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
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 1 | 149 | 0 | 6.875 | 4.863 | 11.02 | 0 | 0 | 0 | 6.875 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 2 | 149 | 0 | 1.977 | 1.313 | 2.904 | 0.04698 | 0 | 0.04698 | 1.977 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 3 | 149 | 0 | 0.6191 | 0.3852 | 0.8661 | 0.9396 | 0.2148 | 0.9396 | 0.6191 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 4 | 149 | 0 | 0.2705 | 0.1382 | 0.345 | 1 | 0.9933 | 1 | 0.2705 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 6 | 149 | 0 | 0.08721 | 0.03897 | 0.1063 | 1 | 1 | 1 | 0.08721 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 1 | 149 | 0 | 6.928 | 5.435 | 9.733 | 0 | 0 | 0 | 6.928 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 2 | 149 | 0 | 1.947 | 1.549 | 2.514 | 0.02685 | 0.01342 | 0.02685 | 1.947 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 3 | 149 | 0 | 0.6295 | 0.4844 | 0.7349 | 0.9933 | 0.1074 | 0.9933 | 0.6295 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 4 | 149 | 0 | 0.2723 | 0.1796 | 0.3164 | 1 | 1 | 1 | 0.2723 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 6 | 149 | 0 | 0.08571 | 0.04502 | 0.1038 | 1 | 1 | 1 | 0.08571 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 1 | 148 | 1 | 5.708 | 2.672 | 8.953 | 0.01342 | 0 | 0.01342 | 5.713 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 2 | 148 | 1 | 1.599 | 0.6956 | 2.248 | 0.2148 | 0.06711 | 0.2215 | 1.594 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 3 | 148 | 1 | 0.5654 | 0.2355 | 0.777 | 0.9732 | 0.3893 | 0.9799 | 0.5649 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 4 | 148 | 1 | 0.2757 | 0.1024 | 0.3632 | 0.9933 | 0.9799 | 1 | 0.2766 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 6 | 148 | 1 | 0.08529 | 0.03721 | 0.1126 | 0.9933 | 0.9933 | 1 | 0.08663 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 1 | 149 | 0 | 5.459 | 3.553 | 8.291 | 0 | 0 | 0 | 5.459 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 2 | 149 | 0 | 1.561 | 0.7726 | 2.153 | 0.1946 | 0.06711 | 0.1946 | 1.561 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 3 | 149 | 0 | 0.5542 | 0.238 | 0.7461 | 0.9866 | 0.3691 | 0.9866 | 0.5542 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 4 | 149 | 0 | 0.2694 | 0.1234 | 0.3578 | 1 | 0.9933 | 1 | 0.2694 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 6 | 149 | 0 | 0.08311 | 0.04024 | 0.1078 | 1 | 1 | 1 | 0.08311 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 1 | 149 | 0 | 3.473 | 1.932 | 4.291 | 0.02013 | 0 | 0.02013 | 3.473 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 2 | 149 | 0 | 1.351 | 0.7761 | 1.76 | 0.1611 | 0.02013 | 0.1611 | 1.351 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 3 | 149 | 0 | 0.6338 | 0.3914 | 0.8265 | 0.9933 | 0.2483 | 0.9933 | 0.6338 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 4 | 149 | 0 | 0.3379 | 0.203 | 0.4314 | 1 | 0.9664 | 1 | 0.3379 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 6 | 149 | 0 | 0.09474 | 0.05365 | 0.1237 | 1 | 1 | 1 | 0.09474 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 1 | 149 | 0 | 3.475 | 1.997 | 4.284 | 0 | 0 | 0 | 3.475 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 2 | 149 | 0 | 1.416 | 0.8226 | 1.755 | 0.1678 | 0.01342 | 0.1678 | 1.416 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 3 | 149 | 0 | 0.6498 | 0.4047 | 0.8164 | 0.9933 | 0.2282 | 0.9933 | 0.6498 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 4 | 149 | 0 | 0.3434 | 0.2083 | 0.4317 | 1 | 0.9866 | 1 | 0.3434 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 6 | 149 | 0 | 0.09742 | 0.0538 | 0.1245 | 1 | 1 | 1 | 0.09742 |

### FREEZE and BLUR pass fractions and validity of each threshold

| traj | run | floor | n_used | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 149 | 0.09396 | 0.8523 | 0.9933 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 149 | 0.04027 | 0.9128 | 1 | 0 | 0 | 0 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 148 | 0.08784 | 0.4189 | 0.9797 | 0 | 0 | 0.03378 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 149 | 0 | 0.4497 | 0.9799 | 0 | 0 | 0.01342 | True | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 149 | 0 | 0.006711 | 0.08054 | 0 | 0.02685 | 0.1141 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 149 | 0 | 0 | 0.05369 | 0.006711 | 0.01342 | 0.1007 | True | True | False |

### Fraction of frames with R_3 below 1 and below 0.5

| traj | run | floor | n_used | frac_R3_below_1 | frac_R3_below_0p5 | D3_three_steps_within_floor |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 1 | 0.08725 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 1 | 0.04027 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 149 | 0.9396 | 0.2148 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 149 | 0.9933 | 0.1074 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 148 | 0.9797 | 0.3919 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 149 | 0.9866 | 0.3691 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 149 | 0.9933 | 0.2483 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 149 | 0.9933 | 0.2282 | True |

### Oracle k histograms (frames per k)

| traj | run | floor | threshold | hist | mode_share | constant |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 0.5x | {"3": 13, "4": 136} | 0.9128 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 1.0x | {"2": 7, "3": 142} | 0.953 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 2.0x | {"2": 148, "3": 1} | 0.9933 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 0.5x | {"3": 6, "4": 143} | 0.9597 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 1.0x | {"2": 3, "3": 146} | 0.9799 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 2.0x | {"2": 149} | 1 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 0.5x | {"3": 32, "4": 116, "6": 1} | 0.7785 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 1.0x | {"2": 7, "3": 133, "4": 9} | 0.8926 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 2.0x | {"2": 81, "3": 68} | 0.5436 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 0.5x | {"2": 2, "3": 14, "4": 133} | 0.8926 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 1.0x | {"2": 4, "3": 144, "4": 1} | 0.9664 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 2.0x | {"2": 83, "3": 66} | 0.557 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 0.5x | {"2": 10, "3": 48, "4": 88, "6": 2} | 0.5946 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 1.0x | {"1": 2, "2": 30, "3": 113, "4": 3} | 0.7635 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 2.0x | {"1": 9, "2": 111, "3": 28} | 0.75 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 0.5x | {"2": 10, "3": 45, "4": 93, "6": 1} | 0.6242 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 1.0x | {"2": 29, "3": 118, "4": 2} | 0.7919 | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 2.0x | {"1": 3, "2": 120, "3": 26} | 0.8054 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 0.5x | {"2": 3, "3": 34, "4": 107, "6": 5} | 0.7181 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 1.0x | {"1": 3, "2": 21, "3": 124, "4": 1} | 0.8322 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 2.0x | {"1": 17, "2": 128, "3": 4} | 0.8591 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 0.5x | {"2": 2, "3": 32, "4": 113, "6": 2} | 0.7584 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 1.0x | {"2": 25, "3": 123, "4": 1} | 0.8255 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 2.0x | {"1": 16, "2": 131, "3": 2} | 0.8792 | False |

### Outdoor replication rule (turns A, B, C), oracle 0.5x

| traj | run | floor | feature | expected_sign | rho | ci_lo_block20 | ci_hi_block20 | passes_point_rule |
|---|---|---|---|---|---|---|---|---|
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | frac_disoccluded | 1 | 0.5641 | 0.2712 | 0.6522 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | depth_edge_density | 1 | 0.5306 | 0.2113 | 0.6375 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | frac_valid | -1 | -0.5414 | -0.6566 | -0.2738 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | frac_disoccluded | 1 | 0.6646 | 0.3544 | 0.7536 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | depth_edge_density | 1 | 0.6363 | 0.2756 | 0.7394 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | frac_valid | -1 | -0.6626 | -0.7461 | -0.4229 | True |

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
| int_static | D1 validity 0.5x | True | True | False |
| int_static | D2 oracle constant 0.5x | False | False | False |
| int_static | D1 validity 1.0x | False | False | False |
| int_static | D2 oracle constant 1.0x | False | True | True |
| int_static | D1 validity 2.0x | False | False | False |
| int_static | D2 oracle constant 2.0x | False | False | False |
| int_static | D3 R_3<1 on >=90% of frames | True | True | False |
| int_static | frac R_3<1 moved by >5 pp | 0.9395973154362416 | 0.9932885906040269 | True |
| ext_slow_forward | D1 validity 0.5x | True | True | False |
| ext_slow_forward | D2 oracle constant 0.5x | False | False | False |
| ext_slow_forward | D1 validity 1.0x | False | False | False |
| ext_slow_forward | D2 oracle constant 1.0x | False | False | False |
| ext_slow_forward | D1 validity 2.0x | False | False | False |
| ext_slow_forward | D2 oracle constant 2.0x | False | False | False |
| ext_slow_forward | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_slow_forward | frac R_3<1 moved by >5 pp | 0.9797297297297297 | 0.9865771812080537 | False |
| ext_turn_A | D1 validity 0.5x | True | True | False |
| ext_turn_A | D2 oracle constant 0.5x | False | False | False |
| ext_turn_A | D1 validity 1.0x | True | True | False |
| ext_turn_A | D2 oracle constant 1.0x | False | False | False |
| ext_turn_A | D1 validity 2.0x | False | False | False |
| ext_turn_A | D2 oracle constant 2.0x | False | False | False |
| ext_turn_A | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_turn_A | frac R_3<1 moved by >5 pp | 0.9932885906040269 | 0.9932885906040269 | False |
| ext_turn_A | D4 replication rule (3 features |rho|>=0.4, expected signs) | True | True | False |

**Decisions that change: 2 of 33.**

| traj | decision | single_s1 | median10 | changed |
|---|---|---|---|---|
| int_static | D2 oracle constant 1.0x | False | True | True |
| int_static | frac R_3<1 moved by >5 pp | 0.9395973154362416 | 0.9932885906040269 | True |

## E2. Second metrics (DISTS, linear space RMSE) with the same protocol

| traj | run | metric | floor | n_used | R3_median | R3_p10 | R3_p90 | frac_R3_below_1 | D3_three_steps_within_floor | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | single_s1 | 149 | 0.5957 | 0.5077 | 0.6741 | 1 | True | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | median10 | 149 | 0.5999 | 0.5337 | 0.6572 | 1 | True | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | single_s1 | 149 | 0.6718 | 0.5224 | 0.8142 | 1 | True | 0 | 0.2148 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | median10 | 149 | 0.66 | 0.5659 | 0.7692 | 1 | True | 0 | 0.1342 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | single_s1 | 149 | 0.5712 | 0.4908 | 0.6269 | 1 | True | 0 | 0.04027 | 1 | 0 | 0.0604 | 1 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | median10 | 149 | 0.5718 | 0.5165 | 0.6135 | 1 | True | 0 | 0.01342 | 1 | 0 | 0.02685 | 1 | True | True | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | lpips | single_s1 | 149 | 0.6191 | 0.3852 | 0.8661 | 0.9396 | True | 0.09396 | 0.8523 | 0.9933 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | lpips | median10 | 149 | 0.6295 | 0.4844 | 0.7349 | 0.9933 | True | 0.04027 | 0.9128 | 1 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | dists | single_s1 | 149 | 0.7089 | 0.3999 | 0.9572 | 0.9396 | True | 0.07383 | 0.8255 | 0.9866 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | dists | median10 | 149 | 0.7312 | 0.4866 | 0.8707 | 0.9799 | True | 0.04027 | 0.8725 | 1 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | rmse | single_s1 | 149 | 0.6102 | 0.4674 | 0.7785 | 0.9933 | True | 0.02685 | 0.8054 | 1 | 0.02013 | 0.1477 | 0.9463 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | rmse | median10 | 149 | 0.6168 | 0.5138 | 0.7248 | 0.9933 | True | 0.006711 | 0.8926 | 1 | 0.006711 | 0.08054 | 0.9732 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | lpips | single_s1 | 148 | 0.5654 | 0.2355 | 0.777 | 0.9732 | True | 0.08784 | 0.4189 | 0.9797 | 0 | 0 | 0.03378 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | lpips | median10 | 149 | 0.5542 | 0.238 | 0.7461 | 0.9866 | True | 0 | 0.4497 | 0.9799 | 0 | 0 | 0.01342 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | dists | single_s1 | 149 | 0.6639 | 0.2654 | 0.8513 | 0.9799 | True | 0.04698 | 0.604 | 0.9664 | 0 | 0 | 0.03356 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | dists | median10 | 149 | 0.645 | 0.3054 | 0.8215 | 1 | True | 0 | 0.6846 | 0.9799 | 0 | 0 | 0.01342 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | rmse | single_s1 | 149 | 0.5416 | 0.3103 | 0.6819 | 0.9799 | True | 0.02685 | 0.557 | 0.9933 | 0.04698 | 0.2349 | 0.8456 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | rmse | median10 | 149 | 0.5362 | 0.3682 | 0.64 | 1 | True | 0 | 0.5973 | 1 | 0.03356 | 0.1812 | 0.8658 | True | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | lpips | single_s1 | 149 | 0.6338 | 0.3914 | 0.8265 | 0.9933 | True | 0 | 0.006711 | 0.08054 | 0 | 0.02685 | 0.1141 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | lpips | median10 | 149 | 0.6498 | 0.4047 | 0.8164 | 0.9933 | True | 0 | 0 | 0.05369 | 0.006711 | 0.01342 | 0.1007 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | dists | single_s1 | 149 | 0.8064 | 0.4932 | 1.007 | 0.8859 | False | 0 | 0.05369 | 0.8993 | 0 | 0.006711 | 0.1007 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | dists | median10 | 149 | 0.8122 | 0.5356 | 0.9811 | 0.9195 | True | 0 | 0.02013 | 0.9262 | 0 | 0.006711 | 0.09396 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | rmse | single_s1 | 149 | 0.4967 | 0.3035 | 0.5911 | 1 | True | 0 | 0.03356 | 0.2483 | 0.3221 | 0.9933 | 1 | False | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | rmse | median10 | 149 | 0.5026 | 0.3117 | 0.5767 | 1 | True | 0 | 0.006711 | 0.2148 | 0.3289 | 1 | 1 | False | False | False |

## E3. Closed loop of the fast configuration

### Per trajectory

| traj | run | n_used | n_near_zero_cl | spearman_t_q | lpips_fast_median | floor_cl_median | q_median_1_30 | q_median_31_60 | q_median_61_90 | q_median_91_120 | q_median_121_149 | q_median_first_1_30 | q_median_last_91_149 | rel_increase | drift_flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0 | -0.1567 | 0.2409 | 0.07209 | 2.9 | 3.633 | 3.643 | 3.315 | 2.905 | 2.9 | 3.208 | 0.1064 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 149 | 0 | 0.6738 | 0.3479 | 0.1772 | 1.432 | 1.898 | 2.035 | 2.096 | 2.072 | 1.432 | 2.072 | 0.4467 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 149 | 0 | 0.1485 | 0.4375 | 0.2532 | 1.721 | 1.899 | 1.661 | 1.794 | 1.822 | 1.721 | 1.806 | 0.04947 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 0 | -0.04287 | 0.2718 | 0.1661 | 1.528 | 1.88 | 2.377 | 1.755 | 1.531 | 1.528 | 1.589 | 0.03987 | False |

### Per window

| traj | run | window | n | q_median | lpips_fast_median | floor_cl_median |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 1-30 | 30 | 2.9 | 0.2657 | 0.09069 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 31-60 | 30 | 3.633 | 0.2767 | 0.07259 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 61-90 | 30 | 3.643 | 0.2444 | 0.06642 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 91-120 | 30 | 3.315 | 0.233 | 0.07074 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 121-149 | 29 | 2.905 | 0.2113 | 0.07257 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 1-30 | 30 | 1.432 | 0.2681 | 0.1842 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 31-60 | 30 | 1.898 | 0.3535 | 0.183 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 61-90 | 30 | 2.035 | 0.3534 | 0.1745 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 91-120 | 30 | 2.096 | 0.3587 | 0.1728 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 121-149 | 29 | 2.072 | 0.3442 | 0.1663 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 1-30 | 30 | 1.721 | 0.3695 | 0.221 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 31-60 | 30 | 1.899 | 0.4295 | 0.2255 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 61-90 | 30 | 1.661 | 0.4329 | 0.2634 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 91-120 | 30 | 1.794 | 0.4603 | 0.2584 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 121-149 | 29 | 1.822 | 0.4721 | 0.2606 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 1-30 | 30 | 1.528 | 0.2669 | 0.174 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 31-60 | 30 | 1.88 | 0.2393 | 0.1171 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 61-90 | 30 | 2.377 | 0.4249 | 0.189 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 91-120 | 30 | 1.755 | 0.3231 | 0.1853 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 121-149 | 29 | 1.531 | 0.258 | 0.1727 |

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

