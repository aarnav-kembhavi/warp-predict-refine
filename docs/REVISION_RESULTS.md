# REVISION_RESULTS.md: paper revision experiments E1 to E6 (branch exp/paper-revision)
Criteria: `docs/PREREG_REVISION.md` (commit e48ed94, written before any run, unchanged). Every table below is generated from `docs/revision_csv/*.csv` by `scripts/revision_report.py`; each row names its run directory. No push.
## 0. Status and deviations
| trajectory | E1/E2/E3 job | run directory |
|---|---|---|
| int_slow_forward | DONE | 2026-11-22_152439_rev_bistro_interior_slow_forward |
| int_fast_turn | DONE | 2026-11-22_201925_rev_bistro_interior_fast_turn |
| int_static | DONE | 2026-11-22_164741_rev_bistro_interior_static |
| ext_slow_forward | DONE | 2026-11-22_185033_rev_bistro_exterior_slow_forward |
| ext_static | DONE | 2026-11-22_201726_rev_bistro_exterior_static |
| ext_turn_A | DONE | 2026-11-22_183142_rev_bistro_exterior_fast_turn |
| ext_turn_B | DONE | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b |
| ext_turn_C | DONE | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 |

## Validity of the new jobs against the stored same-seed runs

Max abs difference between the recomputed LPIPS (seed 1 floor, step k = 3, FREEZE, BLUR) and the stored `frames.csv` of the existing oracle run of the same trajectory (same GPU type, T4):

| traj | run | old_run | max_abs_floor_s1 | max_abs_k3 | max_abs_freeze | max_abs_blur |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | runs/kaggle/m2-oracle-slow-forward/runs/2026-11-18_192858_m2_oracle_bistro_int_slow_forward | 0 | 0 | 0 | 0 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | runs/kaggle/m2-oracle-fast-turn/runs/2026-11-18_192900_m2_oracle_bistro_int_fast_turn | 0 | 0 | 0 | 0 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | runs/kaggle/m2-oracle-static/runs/2026-11-18_192856_m2_oracle_bistro_int_static | 0 | 0 | 0 | 0 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | runs/kaggle/m2-oracle-ext-sf2/runs/2026-11-18_214802_m2_oracle_bistro_ext_slow_forward | 0 | 0 | 0 | 0 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | runs/kaggle/m2-oracle-st/runs/2026-11-19_222356_m2_oracle_bistro_ext_static | 0 | 0 | 0 | 0 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn | 0 | 0 | 0 | 0 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | runs/kaggle/m2-oracle-ftb/runs/2026-11-19_205911_m2_oracle_bistro_ext_fast_turn_b | 0 | 0 | 0 | 0 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | runs/kaggle/m2-oracle-c1/runs/2026-11-19_231624_m2_oracle_bistro_ext_fast_turn_c1 | 0 | 0 | 0 | 0 |

## E1. Multi-seed seed floor

### Floor distribution (median over seeds 1..10 vs the single seed 1 floor)

| traj | run | n_frames | median_floor_mean | median_floor_p10 | median_floor_median | median_floor_p90 | single_s1_mean | single_s1_p10 | single_s1_median | single_s1_p90 | std_over_seeds_median | std_over_seeds_p90 | cv_median | cv_p90 | ratio_s1_over_median_p10 | ratio_s1_over_median_median | ratio_s1_over_median_p90 | frac_ratio_outside_0p7_1p4 | n_near_zero_median | n_near_zero_single | n_below_0p02_median | floor_min_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0.04408 | 0.03845 | 0.04369 | 0.04876 | 0.04464 | 0.03765 | 0.04352 | 0.0514 | 0.003675 | 0.007359 | 0.08505 | 0.1565 | 0.928 | 1.002 | 1.087 | 0.01342 | 0 | 0 | 0 | 0.03311 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 149 | 0.06694 | 0.05023 | 0.0671 | 0.07922 | 0.06855 | 0.05099 | 0.06644 | 0.0849 | 0.005198 | 0.01175 | 0.08098 | 0.1815 | 0.926 | 1.001 | 1.131 | 0.02013 | 0 | 0 | 0 | 0.0419 |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 149 | 0.05371 | 0.03611 | 0.05293 | 0.07209 | 0.05548 | 0.03046 | 0.05515 | 0.07939 | 0.01252 | 0.03156 | 0.2682 | 0.6373 | 0.7605 | 0.9894 | 1.364 | 0.1544 | 0 | 0 | 1 | 0.01989 |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 149 | 0.05983 | 0.02763 | 0.05169 | 0.09429 | 0.06548 | 0.02441 | 0.05246 | 0.1114 | 0.01915 | 0.06053 | 0.3909 | 1.238 | 0.7307 | 0.985 | 1.637 | 0.2081 | 0 | 1 | 5 | 0.01219 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 149 | 0.05895 | 0.0195 | 0.04613 | 0.1037 | 0.06691 | 0.01752 | 0.05177 | 0.1343 | 0.02254 | 0.06171 | 0.5426 | 1.43 | 0.7049 | 0.9897 | 1.797 | 0.2953 | 2 | 5 | 17 | 0.007261 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 0.1054 | 0.05273 | 0.1005 | 0.1664 | 0.11 | 0.05404 | 0.1032 | 0.1711 | 0.01362 | 0.0359 | 0.1599 | 0.3252 | 0.887 | 1.001 | 1.244 | 0.04027 | 0 | 0 | 0 | 0.0276 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 149 | 0.07693 | 0.01057 | 0.05044 | 0.1853 | 0.07891 | 0.01124 | 0.04881 | 0.1788 | 0.0102 | 0.05266 | 0.2053 | 0.568 | 0.8085 | 0.9979 | 1.293 | 0.1208 | 13 | 10 | 36 | 0.005088 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 149 | 0.08133 | 0.05003 | 0.07057 | 0.1146 | 0.08408 | 0.04798 | 0.07258 | 0.1324 | 0.01295 | 0.02949 | 0.17 | 0.3463 | 0.8736 | 0.9848 | 1.225 | 0.0604 | 0 | 0 | 0 | 0.03548 |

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
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 1 | 149 | 0 | 3.992 | 3.211 | 4.957 | 0 | 0 | 0 | 3.992 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 2 | 149 | 0 | 1.39 | 1.165 | 1.65 | 0.02685 | 0 | 0.02685 | 1.39 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 3 | 149 | 0 | 0.6182 | 0.477 | 0.7069 | 1 | 0.1342 | 1 | 0.6182 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 4 | 149 | 0 | 0.3338 | 0.2345 | 0.3973 | 1 | 1 | 1 | 0.3338 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 6 | 149 | 0 | 0.1024 | 0.06869 | 0.1238 | 1 | 1 | 1 | 0.1024 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 1 | 149 | 0 | 4.038 | 3.37 | 4.978 | 0 | 0 | 0 | 4.038 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 2 | 149 | 0 | 1.397 | 1.198 | 1.631 | 0.01342 | 0 | 0.01342 | 1.397 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 3 | 149 | 0 | 0.6286 | 0.5085 | 0.709 | 1 | 0.08054 | 1 | 0.6286 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 4 | 149 | 0 | 0.3388 | 0.2606 | 0.3956 | 1 | 1 | 1 | 0.3388 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 6 | 149 | 0 | 0.1019 | 0.0726 | 0.123 | 1 | 1 | 1 | 0.1019 |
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
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 1 | 144 | 5 | 6.808 | 2.732 | 13.47 | 0 | 0 | 0 | 6.953 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 2 | 144 | 5 | 1.783 | 0.7563 | 3.069 | 0.1745 | 0.0604 | 0.1879 | 1.779 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 3 | 144 | 5 | 0.5659 | 0.1495 | 0.9156 | 0.9396 | 0.3758 | 0.9732 | 0.5578 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 4 | 144 | 5 | 0.25 | 0.06513 | 0.3626 | 0.9664 | 0.9597 | 1 | 0.2459 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 6 | 144 | 5 | 0.07366 | 0.01892 | 0.1008 | 0.9664 | 0.9664 | 1 | 0.07287 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 1 | 147 | 2 | 7.367 | 3.855 | 13.66 | 0 | 0 | 0 | 7.494 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 2 | 147 | 2 | 1.885 | 0.9167 | 2.936 | 0.1074 | 0.04698 | 0.1074 | 1.885 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 3 | 147 | 2 | 0.5587 | 0.208 | 0.8639 | 0.9597 | 0.3758 | 0.9732 | 0.5572 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 4 | 147 | 2 | 0.2401 | 0.1052 | 0.3592 | 0.9866 | 0.9866 | 1 | 0.2401 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 6 | 147 | 2 | 0.07225 | 0.03272 | 0.09633 | 0.9866 | 0.9866 | 1 | 0.07225 |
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
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 1 | 139 | 10 | 3.962 | 1.42 | 16.59 | 0.03356 | 0 | 0.03356 | 4.33 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 2 | 139 | 10 | 1.173 | 0.5868 | 2.981 | 0.3691 | 0.05369 | 0.3758 | 1.222 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 3 | 139 | 10 | 0.5856 | 0.2571 | 0.9549 | 0.8658 | 0.3826 | 0.9262 | 0.585 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 4 | 139 | 10 | 0.3221 | 0.1215 | 0.4601 | 0.9329 | 0.8725 | 1 | 0.315 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 6 | 139 | 10 | 0.08787 | 0.0316 | 0.1312 | 0.9329 | 0.9329 | 1 | 0.08562 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 1 | 136 | 13 | 3.438 | 1.419 | 19.61 | 0.02013 | 0 | 0.02013 | 4.449 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 2 | 136 | 13 | 1.169 | 0.6101 | 3.307 | 0.3624 | 0.04027 | 0.3691 | 1.253 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 3 | 136 | 13 | 0.6108 | 0.2854 | 0.9197 | 0.8658 | 0.3826 | 0.9463 | 0.5756 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 4 | 136 | 13 | 0.3123 | 0.1409 | 0.4541 | 0.9128 | 0.8658 | 1 | 0.2884 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 6 | 136 | 13 | 0.08738 | 0.03658 | 0.1296 | 0.9128 | 0.9128 | 1 | 0.0812 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 1 | 149 | 0 | 3.518 | 2.232 | 4.641 | 0 | 0 | 0 | 3.518 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 2 | 149 | 0 | 1.421 | 0.9773 | 1.859 | 0.1074 | 0 | 0.1074 | 1.421 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 3 | 149 | 0 | 0.6593 | 0.4621 | 0.9086 | 0.9732 | 0.1275 | 0.9732 | 0.6593 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 4 | 149 | 0 | 0.3406 | 0.2375 | 0.4671 | 1 | 0.9329 | 1 | 0.3406 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 6 | 149 | 0 | 0.0918 | 0.06391 | 0.126 | 1 | 1 | 1 | 0.0918 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 1 | 149 | 0 | 3.349 | 2.544 | 4.471 | 0 | 0 | 0 | 3.349 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 2 | 149 | 0 | 1.436 | 1.095 | 1.729 | 0.03356 | 0 | 0.03356 | 1.436 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 3 | 149 | 0 | 0.6866 | 0.5006 | 0.8523 | 0.9866 | 0.1007 | 0.9866 | 0.6866 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 4 | 149 | 0 | 0.3501 | 0.2621 | 0.4516 | 1 | 0.9732 | 1 | 0.3501 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 6 | 149 | 0 | 0.09227 | 0.07075 | 0.1204 | 1 | 1 | 1 | 0.09227 |

### FREEZE and BLUR pass fractions and validity of each threshold

| traj | run | floor | n_used | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 149 | 0 | 0 | 0 | 0 | 0 | 0 | True | True | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 149 | 0 | 0 | 0 | 0 | 0 | 0 | True | True | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 149 | 0.09396 | 0.8523 | 0.9933 | 0 | 0 | 0 | True | False | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 149 | 0.04027 | 0.9128 | 1 | 0 | 0 | 0 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 148 | 0.08784 | 0.4189 | 0.9797 | 0 | 0 | 0.03378 | True | False | False |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 149 | 0 | 0.4497 | 0.9799 | 0 | 0 | 0.01342 | True | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 144 | 0.1597 | 0.6736 | 0.9653 | 0 | 0 | 0.02083 | False | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 147 | 0.05442 | 0.6735 | 0.9592 | 0 | 0 | 0.01361 | True | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 149 | 0 | 0.006711 | 0.08054 | 0 | 0.02685 | 0.1141 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 149 | 0 | 0 | 0.05369 | 0.006711 | 0.01342 | 0.1007 | True | True | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 139 | 0 | 0.05036 | 0.5324 | 0 | 0.07914 | 0.223 | True | True | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 136 | 0 | 0.01471 | 0.4926 | 0 | 0.08088 | 0.2206 | True | True | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 149 | 0 | 0 | 0.1007 | 0 | 0 | 0.01342 | True | True | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 149 | 0 | 0 | 0.08725 | 0 | 0 | 0 | True | True | True |

### Fraction of frames with R_3 below 1 and below 0.5

| traj | run | floor | n_used | frac_R3_below_1 | frac_R3_below_0p5 | D3_three_steps_within_floor |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 149 | 1 | 0.08725 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 149 | 1 | 0.04027 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 149 | 1 | 0.1342 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 149 | 1 | 0.08054 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | single_s1 | 149 | 0.9396 | 0.2148 | True |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | median10 | 149 | 0.9933 | 0.1074 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | single_s1 | 148 | 0.9797 | 0.3919 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | median10 | 149 | 0.9866 | 0.3691 | True |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 144 | 0.9722 | 0.3889 | True |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 147 | 0.9728 | 0.381 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 149 | 0.9933 | 0.2483 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 149 | 0.9933 | 0.2282 | True |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 139 | 0.9281 | 0.4101 | True |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 136 | 0.9485 | 0.4191 | True |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 149 | 0.9732 | 0.1275 | True |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 149 | 0.9866 | 0.1007 | True |

### Oracle k histograms (frames per k)

| traj | run | floor | threshold | hist | mode_share | constant |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 0.5x | {"3": 13, "4": 136} | 0.9128 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 1.0x | {"2": 7, "3": 142} | 0.953 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | single_s1 | 2.0x | {"2": 148, "3": 1} | 0.9933 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 0.5x | {"3": 6, "4": 143} | 0.9597 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 1.0x | {"2": 3, "3": 146} | 0.9799 | True |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | median10 | 2.0x | {"2": 149} | 1 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 0.5x | {"3": 20, "4": 129} | 0.8658 | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 1.0x | {"2": 4, "3": 145} | 0.9732 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | single_s1 | 2.0x | {"2": 149} | 1 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 0.5x | {"3": 12, "4": 137} | 0.9195 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 1.0x | {"2": 2, "3": 147} | 0.9866 | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | median10 | 2.0x | {"2": 149} | 1 | True |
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
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 0.5x | {"2": 9, "3": 47, "4": 87, "6": 1} | 0.6042 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 1.0x | {"2": 26, "3": 114, "4": 4} | 0.7917 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | single_s1 | 2.0x | {"1": 8, "2": 78, "3": 58} | 0.5417 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 0.5x | {"2": 7, "3": 49, "4": 91} | 0.619 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 1.0x | {"2": 16, "3": 127, "4": 4} | 0.8639 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | median10 | 2.0x | {"1": 4, "2": 83, "3": 60} | 0.5646 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 0.5x | {"2": 3, "3": 34, "4": 107, "6": 5} | 0.7181 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 1.0x | {"1": 3, "2": 21, "3": 124, "4": 1} | 0.8322 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | 2.0x | {"1": 17, "2": 128, "3": 4} | 0.8591 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 0.5x | {"2": 2, "3": 32, "4": 113, "6": 2} | 0.7584 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 1.0x | {"2": 25, "3": 123, "4": 1} | 0.8255 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | 2.0x | {"1": 16, "2": 131, "3": 2} | 0.8792 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 0.5x | {"2": 8, "3": 49, "4": 73, "6": 9} | 0.5252 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 1.0x | {"1": 5, "2": 50, "3": 74, "4": 10} | 0.5324 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | 2.0x | {"1": 42, "2": 66, "3": 31} | 0.4748 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 0.5x | {"2": 6, "3": 51, "4": 72, "6": 7} | 0.5294 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 1.0x | {"1": 3, "2": 51, "3": 75, "4": 7} | 0.5515 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | 2.0x | {"1": 42, "2": 64, "3": 30} | 0.4706 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 0.5x | {"3": 19, "4": 120, "6": 10} | 0.8054 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 1.0x | {"2": 16, "3": 129, "4": 4} | 0.8658 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | 2.0x | {"1": 7, "2": 134, "3": 8} | 0.8993 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 0.5x | {"3": 15, "4": 130, "6": 4} | 0.8725 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 1.0x | {"2": 5, "3": 142, "4": 2} | 0.953 | True |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | 2.0x | {"1": 4, "2": 142, "3": 3} | 0.953 | True |

### Outdoor replication rule (turns A, B, C), oracle 0.5x

| traj | run | floor | feature | expected_sign | rho | ci_lo_block20 | ci_hi_block20 | passes_point_rule |
|---|---|---|---|---|---|---|---|---|
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | frac_disoccluded | 1 | 0.5641 | 0.2712 | 0.6522 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | depth_edge_density | 1 | 0.5306 | 0.2113 | 0.6375 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | single_s1 | frac_valid | -1 | -0.5414 | -0.6566 | -0.2738 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | frac_disoccluded | 1 | 0.6646 | 0.3544 | 0.7536 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | depth_edge_density | 1 | 0.6363 | 0.2756 | 0.7394 | True |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | median10 | frac_valid | -1 | -0.6626 | -0.7461 | -0.4229 | True |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | frac_disoccluded | 1 | -0.03101 | -0.3272 | 0.2467 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | depth_edge_density | 1 | 0.0497 | -0.2511 | 0.3267 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | single_s1 | frac_valid | -1 | -0.06137 | -0.41 | 0.2703 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | frac_disoccluded | 1 | -0.07697 | -0.4168 | 0.2905 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | depth_edge_density | 1 | 0.03691 | -0.299 | 0.4218 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | median10 | frac_valid | -1 | -0.1838 | -0.4764 | 0.2237 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | frac_disoccluded | 1 | 0.2073 | -0.04537 | 0.4665 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | depth_edge_density | 1 | 0.1556 | -0.1563 | 0.4555 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | single_s1 | frac_valid | -1 | -0.3309 | -0.4642 | -0.01633 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | frac_disoccluded | 1 | 0.2571 | 0.03078 | 0.4496 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | depth_edge_density | 1 | 0.1378 | -0.1076 | 0.3803 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | median10 | frac_valid | -1 | -0.3452 | -0.5275 | -0.005462 | False |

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
| int_fast_turn | D1 validity 0.5x | True | True | False |
| int_fast_turn | D2 oracle constant 0.5x | False | True | True |
| int_fast_turn | D1 validity 1.0x | True | True | False |
| int_fast_turn | D2 oracle constant 1.0x | True | True | False |
| int_fast_turn | D1 validity 2.0x | True | True | False |
| int_fast_turn | D2 oracle constant 2.0x | True | True | False |
| int_fast_turn | D3 R_3<1 on >=90% of frames | True | True | False |
| int_fast_turn | frac R_3<1 moved by >5 pp | 1.0 | 1.0 | False |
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
| ext_static | D1 validity 0.5x | False | True | True |
| ext_static | D2 oracle constant 0.5x | False | False | False |
| ext_static | D1 validity 1.0x | False | False | False |
| ext_static | D2 oracle constant 1.0x | False | False | False |
| ext_static | D1 validity 2.0x | False | False | False |
| ext_static | D2 oracle constant 2.0x | False | False | False |
| ext_static | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_static | frac R_3<1 moved by >5 pp | 0.9722222222222222 | 0.9727891156462585 | False |
| ext_turn_A | D1 validity 0.5x | True | True | False |
| ext_turn_A | D2 oracle constant 0.5x | False | False | False |
| ext_turn_A | D1 validity 1.0x | True | True | False |
| ext_turn_A | D2 oracle constant 1.0x | False | False | False |
| ext_turn_A | D1 validity 2.0x | False | False | False |
| ext_turn_A | D2 oracle constant 2.0x | False | False | False |
| ext_turn_A | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_turn_A | frac R_3<1 moved by >5 pp | 0.9932885906040269 | 0.9932885906040269 | False |
| ext_turn_B | D1 validity 0.5x | True | True | False |
| ext_turn_B | D2 oracle constant 0.5x | False | False | False |
| ext_turn_B | D1 validity 1.0x | True | True | False |
| ext_turn_B | D2 oracle constant 1.0x | False | False | False |
| ext_turn_B | D1 validity 2.0x | False | False | False |
| ext_turn_B | D2 oracle constant 2.0x | False | False | False |
| ext_turn_B | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_turn_B | frac R_3<1 moved by >5 pp | 0.9280575539568345 | 0.9485294117647058 | False |
| ext_turn_C | D1 validity 0.5x | True | True | False |
| ext_turn_C | D2 oracle constant 0.5x | False | False | False |
| ext_turn_C | D1 validity 1.0x | True | True | False |
| ext_turn_C | D2 oracle constant 1.0x | False | True | True |
| ext_turn_C | D1 validity 2.0x | False | True | True |
| ext_turn_C | D2 oracle constant 2.0x | False | True | True |
| ext_turn_C | D3 R_3<1 on >=90% of frames | True | True | False |
| ext_turn_C | frac R_3<1 moved by >5 pp | 0.9731543624161074 | 0.9865771812080537 | False |
| ext_turn_A | D4 replication rule (3 features |rho|>=0.4, expected signs) | True | True | False |
| ext_turn_B | D4 replication rule (3 features |rho|>=0.4, expected signs) | False | False | False |
| ext_turn_C | D4 replication rule (3 features |rho|>=0.4, expected signs) | False | False | False |

**Decisions that change: 7 of 67.**

| traj | decision | single_s1 | median10 | changed |
|---|---|---|---|---|
| int_fast_turn | D2 oracle constant 0.5x | False | True | True |
| int_static | D2 oracle constant 1.0x | False | True | True |
| int_static | frac R_3<1 moved by >5 pp | 0.9395973154362416 | 0.9932885906040269 | True |
| ext_static | D1 validity 0.5x | False | True | True |
| ext_turn_C | D2 oracle constant 1.0x | False | True | True |
| ext_turn_C | D1 validity 2.0x | False | True | True |
| ext_turn_C | D2 oracle constant 2.0x | False | True | True |

## E2. Second metrics (DISTS, linear space RMSE) with the same protocol

| traj | run | metric | floor | n_used | R3_median | R3_p10 | R3_p90 | frac_R3_below_1 | D3_three_steps_within_floor | freeze_pass_0.5x | freeze_pass_1.0x | freeze_pass_2.0x | blur_pass_0.5x | blur_pass_1.0x | blur_pass_2.0x | valid_0.5x | valid_1.0x | valid_2.0x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | single_s1 | 149 | 0.5957 | 0.5077 | 0.6741 | 1 | True | 0 | 0.04027 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | lpips | median10 | 149 | 0.5999 | 0.5337 | 0.6572 | 1 | True | 0 | 0.02685 | 1 | 0 | 0 | 0 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | single_s1 | 149 | 0.6718 | 0.5224 | 0.8142 | 1 | True | 0 | 0.2148 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | dists | median10 | 149 | 0.66 | 0.5659 | 0.7692 | 1 | True | 0 | 0.1342 | 1 | 0 | 0 | 0 | True | False | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | single_s1 | 149 | 0.5712 | 0.4908 | 0.6269 | 1 | True | 0 | 0.04027 | 1 | 0 | 0.0604 | 1 | True | True | False |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | rmse | median10 | 149 | 0.5718 | 0.5165 | 0.6135 | 1 | True | 0 | 0.01342 | 1 | 0 | 0.02685 | 1 | True | True | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | lpips | single_s1 | 149 | 0.6182 | 0.477 | 0.7069 | 1 | True | 0 | 0 | 0 | 0 | 0 | 0 | True | True | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | lpips | median10 | 149 | 0.6286 | 0.5085 | 0.709 | 1 | True | 0 | 0 | 0 | 0 | 0 | 0 | True | True | True |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | dists | single_s1 | 149 | 0.7167 | 0.5592 | 0.8667 | 0.9933 | True | 0 | 0 | 0.5369 | 0 | 0 | 0 | True | True | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | dists | median10 | 149 | 0.7232 | 0.6032 | 0.8672 | 0.9866 | True | 0 | 0 | 0.5101 | 0 | 0 | 0 | True | True | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | rmse | single_s1 | 149 | 0.4795 | 0.31 | 0.564 | 1 | True | 0 | 0.006711 | 0.1074 | 0.1477 | 0.8523 | 1 | False | False | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | rmse | median10 | 149 | 0.4724 | 0.3498 | 0.5516 | 1 | True | 0 | 0 | 0.07383 | 0.1074 | 0.8859 | 1 | False | False | False |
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
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | lpips | single_s1 | 144 | 0.5659 | 0.1495 | 0.9156 | 0.9396 | True | 0.1597 | 0.6736 | 0.9653 | 0 | 0 | 0.02083 | False | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | lpips | median10 | 147 | 0.5587 | 0.208 | 0.8639 | 0.9597 | True | 0.05442 | 0.6735 | 0.9592 | 0 | 0 | 0.01361 | True | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | dists | single_s1 | 149 | 0.6337 | 0.21 | 0.9403 | 0.9463 | True | 0.1208 | 0.5772 | 0.9329 | 0 | 0 | 0.02685 | False | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | dists | median10 | 149 | 0.6251 | 0.2747 | 0.8823 | 0.9664 | True | 0.04027 | 0.6711 | 0.953 | 0 | 0 | 0.02013 | True | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | rmse | single_s1 | 149 | 0.5725 | 0.3145 | 0.7294 | 0.9866 | True | 0.05369 | 0.5973 | 0.9732 | 0.02013 | 0.2349 | 0.7919 | True | False | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | rmse | median10 | 149 | 0.5583 | 0.3725 | 0.6843 | 1 | True | 0 | 0.5906 | 0.9866 | 0.02685 | 0.1745 | 0.8054 | True | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | lpips | single_s1 | 149 | 0.6338 | 0.3914 | 0.8265 | 0.9933 | True | 0 | 0.006711 | 0.08054 | 0 | 0.02685 | 0.1141 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | lpips | median10 | 149 | 0.6498 | 0.4047 | 0.8164 | 0.9933 | True | 0 | 0 | 0.05369 | 0.006711 | 0.01342 | 0.1007 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | dists | single_s1 | 149 | 0.8064 | 0.4932 | 1.007 | 0.8859 | False | 0 | 0.05369 | 0.8993 | 0 | 0.006711 | 0.1007 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | dists | median10 | 149 | 0.8122 | 0.5356 | 0.9811 | 0.9195 | True | 0 | 0.02013 | 0.9262 | 0 | 0.006711 | 0.09396 | True | True | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | rmse | single_s1 | 149 | 0.4967 | 0.3035 | 0.5911 | 1 | True | 0 | 0.03356 | 0.2483 | 0.3221 | 0.9933 | 1 | False | False | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | rmse | median10 | 149 | 0.5026 | 0.3117 | 0.5767 | 1 | True | 0 | 0.006711 | 0.2148 | 0.3289 | 1 | 1 | False | False | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | lpips | single_s1 | 139 | 0.5856 | 0.2571 | 0.9549 | 0.8658 | False | 0 | 0.05036 | 0.5324 | 0 | 0.07914 | 0.223 | True | True | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | lpips | median10 | 136 | 0.6108 | 0.2854 | 0.9197 | 0.8658 | False | 0 | 0.01471 | 0.4926 | 0 | 0.08088 | 0.2206 | True | True | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | dists | single_s1 | 149 | 0.7189 | 0.3988 | 1.137 | 0.8255 | False | 0 | 0.1611 | 0.8523 | 0 | 0.02013 | 0.1812 | True | False | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | dists | median10 | 149 | 0.7013 | 0.4415 | 1.113 | 0.8188 | False | 0 | 0.1141 | 0.8926 | 0 | 0.006711 | 0.1946 | True | False | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | rmse | single_s1 | 149 | 0.5252 | 0.2836 | 0.9036 | 0.9463 | True | 0.01342 | 0.1477 | 0.9329 | 0.302 | 0.3893 | 0.6309 | False | False | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | rmse | median10 | 149 | 0.5327 | 0.3063 | 0.9001 | 0.953 | True | 0 | 0.09396 | 0.9597 | 0.2886 | 0.3826 | 0.6174 | False | False | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | lpips | single_s1 | 149 | 0.6593 | 0.4621 | 0.9086 | 0.9732 | True | 0 | 0 | 0.1007 | 0 | 0 | 0.01342 | True | True | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | lpips | median10 | 149 | 0.6866 | 0.5006 | 0.8523 | 0.9866 | True | 0 | 0 | 0.08725 | 0 | 0 | 0 | True | True | True |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | dists | single_s1 | 149 | 0.7907 | 0.6095 | 1.084 | 0.8322 | False | 0 | 0.006711 | 0.8591 | 0 | 0 | 0.02685 | True | True | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | dists | median10 | 149 | 0.8147 | 0.6198 | 1.039 | 0.8456 | False | 0 | 0 | 0.8993 | 0 | 0 | 0.01342 | True | True | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | rmse | single_s1 | 149 | 0.47 | 0.3087 | 0.6056 | 1 | True | 0 | 0.04027 | 0.3758 | 0.255 | 0.8725 | 1 | False | False | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | rmse | median10 | 149 | 0.4679 | 0.3684 | 0.5906 | 1 | True | 0 | 0 | 0.3758 | 0.1544 | 0.8859 | 1 | False | False | False |

## E3. Closed loop of the fast configuration

### Per trajectory

| traj | run | n_used | n_near_zero_cl | spearman_t_q | lpips_fast_median | floor_cl_median | q_median_1_30 | q_median_31_60 | q_median_61_90 | q_median_91_120 | q_median_121_149 | q_median_first_1_30 | q_median_last_91_149 | rel_increase | drift_flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 0 | -0.1567 | 0.2409 | 0.07209 | 2.9 | 3.633 | 3.643 | 3.315 | 2.905 | 2.9 | 3.208 | 0.1064 | False |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 149 | 0 | 0.1105 | 0.141 | 0.07466 | 1.818 | 1.777 | 1.692 | 1.846 | 2.055 | 1.818 | 1.907 | 0.04876 | False |
| int_static | 2026-11-22_164741_rev_bistro_interior_static | 149 | 0 | 0.6738 | 0.3479 | 0.1772 | 1.432 | 1.898 | 2.035 | 2.096 | 2.072 | 1.432 | 2.072 | 0.4467 | True |
| ext_slow_forward | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 149 | 0 | 0.1485 | 0.4375 | 0.2532 | 1.721 | 1.899 | 1.661 | 1.794 | 1.822 | 1.721 | 1.806 | 0.04947 | False |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 149 | 0 | -0.1082 | 0.4827 | 0.2672 | 1.801 | 1.864 | 1.801 | 1.851 | 1.731 | 1.801 | 1.782 | -0.0109 | False |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 0 | -0.04287 | 0.2718 | 0.1661 | 1.528 | 1.88 | 2.377 | 1.755 | 1.531 | 1.528 | 1.589 | 0.03987 | False |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 149 | 0 | 0.05592 | 0.5577 | 0.2955 | 1.554 | 1.549 | 1.546 | 2.519 | 1.606 | 1.554 | 1.856 | 0.194 | False |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 149 | 0 | -0.1118 | 0.2512 | 0.1518 | 1.755 | 1.746 | 1.411 | 1.9 | 1.696 | 1.755 | 1.736 | -0.01063 | False |

### Per window

| traj | run | window | n | q_median | lpips_fast_median | floor_cl_median |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 1-30 | 30 | 2.9 | 0.2657 | 0.09069 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 31-60 | 30 | 3.633 | 0.2767 | 0.07259 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 61-90 | 30 | 3.643 | 0.2444 | 0.06642 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 91-120 | 30 | 3.315 | 0.233 | 0.07074 |
| int_slow_forward | 2026-11-22_152439_rev_bistro_interior_slow_forward | 121-149 | 29 | 2.905 | 0.2113 | 0.07257 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 1-30 | 30 | 1.818 | 0.1506 | 0.08336 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 31-60 | 30 | 1.777 | 0.1069 | 0.0595 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 61-90 | 30 | 1.692 | 0.1162 | 0.06984 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 91-120 | 30 | 1.846 | 0.1502 | 0.08417 |
| int_fast_turn | 2026-11-22_201925_rev_bistro_interior_fast_turn | 121-149 | 29 | 2.055 | 0.1478 | 0.07307 |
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
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 1-30 | 30 | 1.801 | 0.4305 | 0.2589 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 31-60 | 30 | 1.864 | 0.4914 | 0.2618 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 61-90 | 30 | 1.801 | 0.4901 | 0.2701 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 91-120 | 30 | 1.851 | 0.4881 | 0.2645 |
| ext_static | 2026-11-22_201726_rev_bistro_exterior_static | 121-149 | 29 | 1.731 | 0.478 | 0.2753 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 1-30 | 30 | 1.528 | 0.2669 | 0.174 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 31-60 | 30 | 1.88 | 0.2393 | 0.1171 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 61-90 | 30 | 2.377 | 0.4249 | 0.189 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 91-120 | 30 | 1.755 | 0.3231 | 0.1853 |
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 121-149 | 29 | 1.531 | 0.258 | 0.1727 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 1-30 | 30 | 1.554 | 0.6605 | 0.4167 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 31-60 | 30 | 1.549 | 0.4318 | 0.2854 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 61-90 | 30 | 1.546 | 0.3954 | 0.2774 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 91-120 | 30 | 2.519 | 0.5484 | 0.2275 |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 121-149 | 29 | 1.606 | 0.7008 | 0.4388 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 1-30 | 30 | 1.755 | 0.1969 | 0.113 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 31-60 | 30 | 1.746 | 0.353 | 0.1988 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 61-90 | 30 | 1.411 | 0.3289 | 0.2354 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 91-120 | 30 | 1.9 | 0.2092 | 0.1133 |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 121-149 | 29 | 1.696 | 0.2305 | 0.1416 |

## E4. Exterior decoder

| traj | run | n_frames | n_near_zero | lpips_vae_median_taesd_stock | q_median_taesd_stock | lpips_b0_median_taesd_stock | lpips_vae_median_int_ft | q_median_int_ft | lpips_b0_median_int_ft | lpips_vae_median_ext_ft | q_median_ext_ft | lpips_b0_median_ext_ft | improves_q | improves_vae |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ext_turn_A | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 0 | 0.07566 | 1.208 | 0.1153 | 0.08406 | 1.462 | 0.1521 | 0.06643 | 1.101 | 0.1142 | True | True |
| ext_turn_B | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 149 | 13 | 0.0882 | 1.644 | 0.1206 | 0.1507 | 3.037 | 0.1821 | 0.1056 | 2.045 | 0.1327 | True | True |
| ext_turn_C | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 149 | 0 | 0.06305 | 1.249 | 0.08865 | 0.08032 | 1.657 | 0.1199 | 0.05694 | 1.142 | 0.08299 | True | True |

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

Run directory `runs/kaggle/rev-e6-t4/runs/2026-11-22_230312_rev_e6_t4_latency` (Tesla T4, labelled T4; never compared with 3070 numbers). Interior fast_turn, 129 timed frames per pass, passes alternate B0, fast, B0, fast. Fast stack = 3 steps, TAESD encode, gdec_nog decode, plain accumulation a = 0.4, eager.

| kind | n | p50 | p99 |
|---|---|---|---|
| B0 | 129 | 2178 | 2221 |
| fast | 129 | 618.7 | 665.6 |
| B0 | 129 | 2184 | 2234 |
| fast | 129 | 617.3 | 652.3 |

B0 / fast p50 ratio per pair: 3.52, 3.54; median 3.53.


## 7. Deviations and decisions (logged, none changes a preregistered criterion)

- Attempt 1 of the Kaggle jobs (`rev-*` kernels) failed on every trajectory because DISTS_pytorch could not find `weights.pt` on Kaggle (no result produced). Attempt 2 (`rev2-*`, `scripts/revision_job.py` with `ensure_dists_weights`) succeeded. Both attempts count as the two attempts of that step.
- Kaggle GPU queue waits were long (hours). Account 3's two session slots were held by two of my own obsolete attempt 1 kernels (`rev-ext-fta`, `rev-ext-ftc`), which I deleted. Exterior slow_forward was moved to account 2 (its dataset exists on every account).
- A local 3070 run of the exterior turns was started and then stopped by the harness for low host memory before producing any output; it was not restarted. All E1 to E3 numbers come from Kaggle T4 runs. E4 evaluation (decoders only) and E5 ran locally.
- Validation: in all 8 jobs the recomputed seed 1 floor, step_k3, FREEZE and BLUR LPIPS equal the stored values of the existing oracle runs with max abs difference 0.0 (`docs/revision_csv/e_valid.csv`), so the step numerators of the old runs and the new floors are directly comparable.
- E3 uses the interior trained decoder `gdec_nog` on all paths (preregistered). The E4 exterior decoder `runs/kaggle/rev-e4-train/runs/gdec/gdec_ext_nog.gdec` was trained on exterior slow_forward + static only (validation printed on its training path: LPIPS 0.0521 vs stock TAESD 0.0926; logging only).
- E4 evaluation uses B0_t as the 8 bit B0 frame; frames with median floor < 0.01 are excluded from q (13 on turn B).
- E6 was launched last (kernel `rev-e6-t4`, account 2); see the E6 section for its result or its absence.

## 8. Answers to the questions of the brief

**E1.** The median of 10 seed floors is close to the single seed floor on the smooth interior moving paths (ratio single/median, p10 to p90: slow_forward 0.93 to 1.09, fast_turn 0.93 to 1.13) and noisy on static and on several exterior paths (interior static 0.76 to 1.36, exterior slow_forward 0.73 to 1.64, exterior static 0.71 to 1.80). Fraction of frames with the ratio outside [0.7, 1.4]: interior slow 1.3%, fast 2.0%, static 15.4%; exterior slow 20.8%, static 29.5%; turns A, B, C 4.0%, 12.1%, 6.0%. Near zero floors (median floor < 0.01): exterior static 2 frames, exterior turn B 13 frames (single seed floor: 5 and 10 frames, exterior slow_forward 1). Acceptance decisions that change when the single seed floor is replaced by the median floor (`e_dec.csv`, 7 of 67 decisions): D2 oracle constant at 0.5x on interior fast_turn (not constant to constant); D2 at 1x on interior static and on turn C; D2 at 2x on turn C; D1 validity of 0.5x on exterior static (invalid to valid); D1 validity of 2x on turn C (invalid to valid, FREEZE pass fraction 10.1% to 8.7%); the fraction of frames with R_3 < 1 on interior static moves from 0.940 to 0.993 (more than 5 pp). D3 (R_3 < 1 on at least 90% of frames) does not change anywhere, and the outdoor replication rule (D4) gives the same answer under both floors: turn A passes, turns B and C fail. R_3 median stays between 0.55 and 0.69 under every floor (`e_rk.csv`).

**E2.** With DISTS and with linear RMSE, R_3 < 1 on the large majority of frames on all 8 paths (median floor: DISTS 0.82 to 1.00, RMSE 0.95 to 1.00; LPIPS 0.95 to 1.00), R_3 median 0.47 to 0.82 across the two metrics. The statement "3 steps are within the floor" is therefore not an LPIPS artefact, but D3 is more fragile under DISTS (turns A, B, C: 0.919, 0.819, 0.846). Validity of thresholds differs by metric: linear RMSE cannot reject BLUR at 0.5x on interior fast_turn and on the three outdoor turns (0.5x invalid there); DISTS keeps 0.5x valid on all 8 paths but invalidates 1x on more paths than LPIPS (interior slow_forward and exterior turn B in addition).

**E3.** The fast configuration in closed loop sits 1.4 to 2.9 closed-loop floors away from B0 in the first 30 frames (median q: interior slow 2.90, fast 1.82, static 1.43; exterior slow 1.72, static 1.80; turns A, B, C 1.53, 1.55, 1.76), i.e. it is not within the closed-loop floor on any path. Drift (median q in frames 91 to 149 more than 25% above frames 1 to 30) is flagged only on interior static (+44.7%, Spearman(t, q) = 0.674); exterior turn B +19.4% and all others at most +10.6% (exterior static -1.1%).

**E4.** The exterior decoder lowers the distance to the full VAE decode of the same latent and the distance to B0 (in floors) on all three held out turns, relative to the interior trained decoder (control): LPIPS vs full VAE 0.0664, 0.1056, 0.0569 against 0.0841, 0.1507, 0.0803 (turns A, B, C); q 1.10, 2.05, 1.14 against 1.46, 3.04, 1.66. The preregistered rule (lower on at least 2 of 3 turns on both measures) is met (3 of 3 on both). Against stock TAESD (not part of the rule): the exterior decoder is better on turns A and C (q 1.10 vs 1.21 and 1.14 vs 1.25) and worse on turn B (2.05 vs 1.64); the interior trained decoder is worse than stock TAESD on all three outdoor turns in q (1.46, 3.04, 1.66 vs 1.21, 1.64, 1.25). Even with the exterior decoder q stays above 1 (1.10 to 2.05 floors).

**E5.** The explained share M1 stays 0.945 to 1.007 over all 27 cells and the ordering fine scale > smooth (median flicker share of S_high above S_low) holds on slow_forward and on static at all 9 radius x epsilon configurations (slow_forward S_high 0.607 to 0.712 vs S_low 0.090 to 0.198; static S_high 0.606 to 0.739 vs S_low 0.077 to 0.210). On fast_turn S_low is above S_high at every configuration (not part of the question).

## 9. Which paper claims each result supports, weakens or leaves unchanged

| Claim (docs/CLAIMS.md) | Result | Effect |
|---|---|---|
| C3: few steps from noise are indistinguishable from 10 (R_3 < 1 on at least 94% of indoor frames) | E1: with the median floor R_3 < 1 on 99.3% to 100% of indoor frames (static 94.0% to 99.3%), 94.9% to 99.3% outdoors; E2: also holds for DISTS and RMSE | **Supports** |
| A3: only the 0.5x threshold is valid on every indoor trajectory | E1: unchanged indoors (0.5x valid everywhere; interior fast_turn valid at all thresholds, interior static 1x and 2x invalid, slow_forward 2x invalid) | **Unchanged** |
| A2/A3: the ruler must reject FREEZE on static cameras | E1: FREEZE still passes 1x on 91% (interior static) and 67% (exterior static) under the median floor | **Supports** |
| Exterior static ruler is invalid at every threshold | E1: 0.5x becomes valid under the median floor (FREEZE 5.4%, BLUR 0%); 1x and 2x remain invalid | **Weakens slightly** |
| C2: no geometry feature predicts the step count; the variation is a one step flip (indoors) | E1: interior fast_turn oracle becomes constant at 0.5x under the median floor (87% under the single seed floor) and interior static constant at 1x | **Weakens the "flip" wording on those cells, supports "nothing to predict"** |
| C2o: the outdoor fast_turn geometry result is NOT replicated | E1: turn A strengthens with the median floor (disoccluded +0.564 to +0.665, depth edges +0.531 to +0.636, valid -0.541 to -0.663); turns B and C still fail the preregistered rule under both floors | **Leaves the non-replication unchanged; the single turn effect is not a floor artefact** |
| One seed pair is an adequate seed floor | E1 floor distribution | **Supports on the smooth interior moving paths; weakens on static and exterior slow and static paths** (ratio outside [0.7, 1.4] on 15% to 30% of frames; near zero floors on exterior turn B) |
| D1: fine tuned TAESD is closer to the full VAE than stock TAESD | E4: true for an exterior trained decoder on exterior turns (vs the full VAE on all three; in distance to B0 on turns A and C), false for the interior only decoder outdoors (worse than stock TAESD in q on all three turns) | **Weakens as a general statement; supports "train in domain"** |
| The fast configuration stays close to B0 | E3: 1.4 to 2.9 closed-loop floors in closed loop on all paths; drift only on interior static | **Weakens** any closed loop closeness statement; the same-history result (per frame, B0's history) is untouched |
| Gate A: flicker is fine scale shading (S_high above S_low on slow and static) | E5: holds at all 9 configurations | **Supports** (robust to radius and epsilon) |
| Gate A explained share M1 >= 0.9 | E5: 0.945 to 1.007 everywhere | **Supports** |
| LPIPS-based validity conclusions are metric independent | E2 | **Weakens** (RMSE cannot reject BLUR at 0.5x, DISTS invalidates 1x more often); **supports** R_3 < 1 |
| Latency of the fast stack relative to B0 | E6 (T4, interior fast_turn, 129 frames, alternating passes): B0 p50 2177.9 and 2184.3 ms, fast stack (eager, no TensorRT) 618.7 and 617.3 ms, ratio 3.52 and 3.54 (median 3.53), T4 only | **Supports** the relative speedup (eager 3.6x on the 3070: 3.63x in MOVE1_RESULTS; the two GPUs agree to about 3%, not a like-for-like comparison) |
