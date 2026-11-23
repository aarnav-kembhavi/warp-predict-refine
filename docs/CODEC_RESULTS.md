# CODEC_RESULTS.md: E7 codec floor, E8 autoregression control, E9 closed loop ablation (branch exp/codec-control)

Criteria: `docs/PREREG_CODEC.md` (commit 4db2f87, amendment 1 appended before any job was submitted). All tables are generated from run directories by `scripts/codec_report.py`; CSVs are in `docs/codec_csv/`. The paper is not edited. No push.

## E7. Codec floor on Bistro

Input = base colour x Lambert shading (`l = normalize(0.3, 0.8, 0.5)`, gain so the median covered luminance of frame 0 is 0.18); a Cycles sequence does not exist (only frame 0 of each pack has a render), skipped. Each frame goes independently through the codec. Flicker = paper Eq. 3 (display space, exact reprojection, valid pixels), mean and median over frames 1 to 149. `R_codec = (flicker_codec - flicker_input) / (flicker_B0 - flicker_input)`; B0 = the closed loop B0 recomputed in the same job (bit identical to `runs/kaggle/rev2-int-*`, checked below).

| traj | run | seq | flicker_mean | flicker_median | excess_vs_input | R_codec |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | input | 0.01729 | 0.01734 | 0 | nan |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_sdvae | 0.02585 | 0.02594 | 0.008565 | 1.764 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_taesd | 0.0237 | 0.02394 | 0.006417 | 1.321 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | 0.01635 | 0.0165 | -0.0009401 | -0.1936 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | 0.0154 | 0.01549 | -0.001882 | -0.3875 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | b0 | 0.02214 | 0.02161 | 0.004856 | nan |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen10 | 0.06966 | 0.06886 | 0.05238 | nan |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | ar3 | 0.01904 | 0.01811 | 0.001753 | nan |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen3 | 0.05856 | 0.05833 | 0.04127 | nan |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | input | 0 | 0 | 0 | nan |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_sdvae | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_taesd | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_sdenc | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_taesdenc | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | 0.02143 | 0.02021 | 0.02143 | nan |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | 0.02465 | 0.02403 | 0.02465 | nan |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | 0.0176 | 0.01545 | 0.0176 | nan |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | 0.02309 | 0.022 | 0.02309 | nan |

### Preregistered reading (SD VAE): explains if R_codec >= 0.5, negligible if <= 0.15, otherwise partial

| path | R_codec_sdvae | reading |
|---|---|---|
| int_slow_forward | 1.764 | explains |
| int_static | 0 | negligible |

### Static check: max abs difference between consecutive outputs (identical input frames should give identical outputs; expectation confirmed if <= 1e-6 for every codec on the static path)

| traj | run | codec_sdvae | codec_taesd | codec_ft_sdenc | codec_ft_taesdenc | input |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | 1 | 1 | 0.9717 | 0.9688 | 1 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | 0 | 0 | 0 | 0 | 0 |

### Decomposition (paper Section VII code, radius 8, eps 1e-3, all 149 frame pairs): shares with their per frame range, F_lin (linear L1 of the frame difference), absolute share magnitude (share x F_lin) and direct L1 of the component's difference

RGB<->X rows (`rgbx_c1` = config (i) / run 1 renders, `rgbx_c2` = config (ii)) are the stored outputs, not rerun.

| traj | run | seq | component | F_lin_median | flicker_disp_mean | share_median | share_p10 | share_p90 | share_min | share_max | frac_share_lt0 | frac_share_gt1 | abs_share_median | direct_median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c1 | R | 0.1309 | 0.1182 | 0.5755 | 0.4189 | 0.6756 | 0.3128 | 0.7866 | 0 | 0 | 0.07365 | 0.05703 |
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c1 | high | 0.1309 | 0.1182 | 0.1011 | 0.06452 | 0.158 | 0.04528 | 0.2345 | 0 | 0 | 0.0132 | 0.03119 |
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c1 | low | 0.1309 | 0.1182 | 0.3186 | 0.2303 | 0.4754 | 0.1376 | 0.5998 | 0 | 0 | 0.04095 | 0.06323 |
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c2 | R | 0.09709 | 0.09192 | 0.685 | 0.5822 | 0.7571 | 0.4461 | 0.8264 | 0 | 0 | 0.06451 | 0.0532 |
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c2 | high | 0.09709 | 0.09192 | 0.1287 | 0.0716 | 0.1841 | 0.03839 | 0.2626 | 0 | 0 | 0.01157 | 0.02629 |
| fast_turn | 2026-11-23_122137_codec_rgbx | rgbx_c2 | low | 0.09709 | 0.09192 | 0.1801 | 0.1062 | 0.3035 | 0.07927 | 0.4831 | 0 | 0 | 0.01679 | 0.0408 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | input | R | 0.01129 | 0.01729 | -6.76e-09 | -3.586e-08 | 5.098e-09 | -1.136e-07 | 2.498e-08 | 0.7181 | 0 | -7.231e-11 | 3.631e-09 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | input | high | 0.01129 | 0.01729 | 0.1749 | 0.1277 | 0.2095 | 0.1241 | 0.2206 | 0 | 0 | 0.001811 | 0.002303 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | input | low | 0.01129 | 0.01729 | 0.8251 | 0.7905 | 0.8723 | 0.7794 | 0.8759 | 0 | 0 | 0.009334 | 0.01031 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_sdvae | R | 0.01677 | 0.02585 | 0.06039 | 0.05454 | 0.06912 | 0.04356 | 0.07786 | 0 | 0 | 0.001 | 0.0006645 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_sdvae | high | 0.01677 | 0.02585 | 0.8936 | 0.8826 | 0.8999 | 0.8631 | 0.9058 | 0 | 0 | 0.01491 | 0.01695 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_sdvae | low | 0.01677 | 0.02585 | 0.0458 | 0.04163 | 0.05266 | 0.03863 | 0.07922 | 0 | 0 | 0.0007334 | 0.006309 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_taesd | R | 0.01403 | 0.0237 | 0.04469 | 0.03119 | 0.05644 | 0.02662 | 0.07105 | 0 | 0 | 0.000612 | 0.0004347 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_taesd | high | 0.01403 | 0.0237 | 0.8923 | 0.8728 | 0.9076 | 0.8536 | 0.9138 | 0 | 0 | 0.01261 | 0.01483 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_taesd | low | 0.01403 | 0.0237 | 0.06335 | 0.05768 | 0.073 | 0.0525 | 0.08749 | 0 | 0 | 0.0008818 | 0.006266 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | R | 0.01001 | 0.01635 | 0.0298 | 0.02623 | 0.0365 | 0.02156 | 0.05213 | 0 | 0 | 0.0002956 | 0.0002191 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | high | 0.01001 | 0.01635 | 0.8846 | 0.8709 | 0.8924 | 0.8417 | 0.9002 | 0 | 0 | 0.008848 | 0.01082 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | low | 0.01001 | 0.01635 | 0.08447 | 0.07728 | 0.09713 | 0.07184 | 0.1264 | 0 | 0 | 0.0008216 | 0.005704 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | R | 0.00887 | 0.0154 | 0.03379 | 0.03017 | 0.04 | 0.0258 | 0.05037 | 0 | 0 | 0.0002908 | 0.0002435 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | high | 0.00887 | 0.0154 | 0.8643 | 0.8421 | 0.8752 | 0.8044 | 0.8853 | 0 | 0 | 0.007665 | 0.009829 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | low | 0.00887 | 0.0154 | 0.1021 | 0.09059 | 0.122 | 0.08095 | 0.16 | 0 | 0 | 0.0008815 | 0.005691 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | b0 | R | 0.01288 | 0.02214 | 0.2004 | 0.1451 | 0.3313 | 0.1035 | 0.6649 | 0 | 0 | 0.002624 | 0.001623 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | b0 | high | 0.01288 | 0.02214 | 0.6778 | 0.531 | 0.7471 | 0.1169 | 0.7983 | 0 | 0 | 0.008784 | 0.01339 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | b0 | low | 0.01288 | 0.02214 | 0.1114 | 0.0838 | 0.1796 | 0.06558 | 0.5213 | 0 | 0 | 0.001421 | 0.009426 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen10 | R | 0.05474 | 0.06966 | 0.3047 | 0.2211 | 0.4644 | 0.1407 | 0.5744 | 0 | 0 | 0.01553 | 0.01102 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen10 | high | 0.05474 | 0.06966 | 0.1594 | 0.0829 | 0.309 | 0.04416 | 0.4988 | 0 | 0 | 0.008347 | 0.01881 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen10 | low | 0.05474 | 0.06966 | 0.5087 | 0.3492 | 0.6397 | 0.06289 | 0.764 | 0 | 0 | 0.02754 | 0.04013 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | ar3 | R | 0.009563 | 0.01904 | 0.1725 | 0.1014 | 0.3284 | 0.06733 | 0.6041 | 0 | 0 | 0.001753 | 0.0009436 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | ar3 | high | 0.009563 | 0.01904 | 0.6461 | 0.5053 | 0.7476 | 0.07874 | 0.7854 | 0 | 0 | 0.006457 | 0.01024 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | ar3 | low | 0.009563 | 0.01904 | 0.1558 | 0.108 | 0.2758 | 0.08475 | 0.5316 | 0 | 0 | 0.001508 | 0.008114 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen3 | R | 0.0439 | 0.05856 | 0.286 | 0.1953 | 0.4589 | 0.1206 | 0.5726 | 0 | 0 | 0.01199 | 0.009093 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen3 | high | 0.0439 | 0.05856 | 0.1345 | 0.06943 | 0.2825 | 0.03417 | 0.5203 | 0 | 0 | 0.006188 | 0.01592 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen3 | low | 0.0439 | 0.05856 | 0.5508 | 0.3913 | 0.6771 | 0.06489 | 0.7998 | 0 | 0 | 0.02451 | 0.03475 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | input | R | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | input | high | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | input | low | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_sdvae | R | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_sdvae | high | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_sdvae | low | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_taesd | R | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_taesd | high | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_taesd | low | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_sdenc | R | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_sdenc | high | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_sdenc | low | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_taesdenc | R | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_taesdenc | high | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | codec_ft_taesdenc | low | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | R | 0.01267 | 0.02143 | 0.2118 | 0.1537 | 0.352 | 0.1135 | 0.8416 | 0 | 0 | 0.00265 | 0.001444 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | high | 0.01267 | 0.02143 | 0.6768 | 0.5537 | 0.7467 | 0.05511 | 0.8118 | 0 | 0 | 0.008303 | 0.009626 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | low | 0.01267 | 0.02143 | 0.09633 | 0.06655 | 0.171 | 0.05241 | 0.3028 | 0 | 0 | 0.001262 | 0.004691 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | R | 0.01937 | 0.02465 | 0.4972 | 0.4692 | 0.5384 | 0.4016 | 0.7425 | 0 | 0 | 0.009614 | 0.006511 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | high | 0.01937 | 0.02465 | 0.4277 | 0.2618 | 0.4641 | 0.08776 | 0.4794 | 0 | 0 | 0.008125 | 0.01135 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | low | 0.01937 | 0.02465 | 0.07283 | 0.04835 | 0.1505 | 0.03917 | 0.3108 | 0 | 0 | 0.001308 | 0.005227 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | R | 0.009058 | 0.0176 | 0.1517 | 0.1053 | 0.3694 | 0.06481 | 0.779 | 0 | 0 | 0.001371 | 0.000709 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | high | 0.009058 | 0.0176 | 0.6811 | 0.4471 | 0.7526 | 0.03925 | 0.8132 | 0 | 0 | 0.00591 | 0.006894 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | low | 0.009058 | 0.0176 | 0.1522 | 0.102 | 0.258 | 0.08172 | 0.544 | 0 | 0 | 0.001366 | 0.00422 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | R | 0.01771 | 0.02309 | 0.4868 | 0.4582 | 0.5335 | 0.3948 | 0.7568 | 0 | 0 | 0.008637 | 0.00585 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | high | 0.01771 | 0.02309 | 0.4225 | 0.2371 | 0.4639 | 0.07133 | 0.4801 | 0 | 0 | 0.007213 | 0.01009 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | low | 0.01771 | 0.02309 | 0.0829 | 0.06206 | 0.1828 | 0.05065 | 0.4172 | 0 | 0 | 0.001475 | 0.005511 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c1 | R | 0.1478 | 0.1358 | 0.5639 | 0.4327 | 0.676 | 0.3426 | 0.7933 | 0 | 0 | 0.08478 | 0.06955 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c1 | high | 0.1478 | 0.1358 | 0.09693 | 0.06999 | 0.1571 | 0.04509 | 0.2082 | 0 | 0 | 0.01445 | 0.03565 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c1 | low | 0.1478 | 0.1358 | 0.3354 | 0.2391 | 0.4379 | 0.1616 | 0.5307 | 0 | 0 | 0.04909 | 0.07233 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c2 | R | 0.09199 | 0.09188 | 0.714 | 0.6631 | 0.791 | 0.5833 | 0.8297 | 0 | 0 | 0.06638 | 0.05544 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c2 | high | 0.09199 | 0.09188 | 0.1443 | 0.0978 | 0.1885 | 0.05521 | 0.2429 | 0 | 0 | 0.0132 | 0.02907 |
| slow_forward | 2026-11-23_122137_codec_rgbx | rgbx_c2 | low | 0.09199 | 0.09188 | 0.1297 | 0.08829 | 0.2019 | 0.07328 | 0.2758 | 0 | 0 | 0.01173 | 0.03621 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c1 | R | 0.1674 | 0.1514 | 0.5774 | 0.4998 | 0.6347 | 0.4047 | 0.7041 | 0 | 0 | 0.09639 | 0.07525 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c1 | high | 0.1674 | 0.1514 | 0.1445 | 0.1211 | 0.171 | 0.09675 | 0.1912 | 0 | 0 | 0.02439 | 0.04711 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c1 | low | 0.1674 | 0.1514 | 0.273 | 0.2187 | 0.3496 | 0.1531 | 0.4867 | 0 | 0 | 0.04714 | 0.07248 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c2 | R | 0.1133 | 0.1064 | 0.681 | 0.6363 | 0.7222 | 0.5593 | 0.7597 | 0 | 0 | 0.07779 | 0.06209 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c2 | high | 0.1133 | 0.1064 | 0.1861 | 0.1612 | 0.2099 | 0.1385 | 0.2216 | 0 | 0 | 0.02109 | 0.03741 |
| static | 2026-11-23_122137_codec_rgbx | rgbx_c2 | low | 0.1133 | 0.1064 | 0.1278 | 0.1042 | 0.177 | 0.08934 | 0.2963 | 0 | 0 | 0.01427 | 0.03169 |

### Radius x epsilon grid (every third frame pair, median over frames; sequences input, SD VAE codec, B0, frozen 10 step)

| traj | seq | radius | eps | n_pairs | F_lin_median | share_low | share_high | share_R | direct_low | direct_high | direct_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | b0 | 4 | 0.0001 | 49 | 0.01275 | 0.174 | 0.604 | 0.2029 | 0.007923 | 0.0113 | 0.001623 |
| int_slow_forward | b0 | 4 | 0.001 | 49 | 0.01275 | 0.1588 | 0.6197 | 0.2029 | 0.009486 | 0.01253 | 0.001623 |
| int_slow_forward | b0 | 4 | 0.01 | 49 | 0.01275 | 0.1386 | 0.6402 | 0.2029 | 0.01154 | 0.01451 | 0.001623 |
| int_slow_forward | b0 | 8 | 0.0001 | 49 | 0.01275 | 0.1211 | 0.6662 | 0.2029 | 0.007898 | 0.01228 | 0.001623 |
| int_slow_forward | b0 | 8 | 0.001 | 49 | 0.01275 | 0.1128 | 0.671 | 0.2029 | 0.009376 | 0.01324 | 0.001623 |
| int_slow_forward | b0 | 8 | 0.01 | 49 | 0.01275 | 0.1013 | 0.6847 | 0.2029 | 0.01145 | 0.01493 | 0.001623 |
| int_slow_forward | b0 | 16 | 0.0001 | 49 | 0.01275 | 0.08255 | 0.6975 | 0.2029 | 0.008431 | 0.01315 | 0.001623 |
| int_slow_forward | b0 | 16 | 0.001 | 49 | 0.01275 | 0.08048 | 0.7001 | 0.2029 | 0.009469 | 0.01381 | 0.001623 |
| int_slow_forward | b0 | 16 | 0.01 | 49 | 0.01275 | 0.07681 | 0.7056 | 0.2029 | 0.01142 | 0.01522 | 0.001623 |
| int_slow_forward | codec_sdvae | 4 | 0.0001 | 49 | 0.0167 | 0.09831 | 0.8408 | 0.05939 | 0.005778 | 0.01564 | 0.0006512 |
| int_slow_forward | codec_sdvae | 4 | 0.001 | 49 | 0.0167 | 0.08132 | 0.8583 | 0.05939 | 0.006534 | 0.01625 | 0.0006512 |
| int_slow_forward | codec_sdvae | 4 | 0.01 | 49 | 0.0167 | 0.06259 | 0.878 | 0.05939 | 0.007663 | 0.01721 | 0.0006512 |
| int_slow_forward | codec_sdvae | 8 | 0.0001 | 49 | 0.0167 | 0.05172 | 0.8889 | 0.05939 | 0.005471 | 0.01649 | 0.0006512 |
| int_slow_forward | codec_sdvae | 8 | 0.001 | 49 | 0.0167 | 0.04567 | 0.8947 | 0.05939 | 0.006326 | 0.01692 | 0.0006512 |
| int_slow_forward | codec_sdvae | 8 | 0.01 | 49 | 0.0167 | 0.03793 | 0.9022 | 0.05939 | 0.007476 | 0.01768 | 0.0006512 |
| int_slow_forward | codec_sdvae | 16 | 0.0001 | 49 | 0.0167 | 0.03267 | 0.9066 | 0.05939 | 0.005833 | 0.01711 | 0.0006512 |
| int_slow_forward | codec_sdvae | 16 | 0.001 | 49 | 0.0167 | 0.03159 | 0.9083 | 0.05939 | 0.006588 | 0.01738 | 0.0006512 |
| int_slow_forward | codec_sdvae | 16 | 0.01 | 49 | 0.0167 | 0.02847 | 0.9108 | 0.05939 | 0.00752 | 0.01798 | 0.0006512 |
| int_slow_forward | frozen10 | 4 | 0.0001 | 49 | 0.05607 | 0.5632 | 0.1219 | 0.3069 | 0.03978 | 0.01554 | 0.01132 |
| int_slow_forward | frozen10 | 4 | 0.001 | 49 | 0.05607 | 0.5554 | 0.1289 | 0.3069 | 0.04007 | 0.01725 | 0.01132 |
| int_slow_forward | frozen10 | 4 | 0.01 | 49 | 0.05607 | 0.5422 | 0.1379 | 0.3069 | 0.04109 | 0.01999 | 0.01132 |
| int_slow_forward | frozen10 | 8 | 0.0001 | 49 | 0.05607 | 0.5209 | 0.157 | 0.3069 | 0.03857 | 0.01795 | 0.01132 |
| int_slow_forward | frozen10 | 8 | 0.001 | 49 | 0.05607 | 0.5155 | 0.164 | 0.3069 | 0.03899 | 0.01945 | 0.01132 |
| int_slow_forward | frozen10 | 8 | 0.01 | 49 | 0.05607 | 0.5114 | 0.1754 | 0.3069 | 0.04007 | 0.02158 | 0.01132 |
| int_slow_forward | frozen10 | 16 | 0.0001 | 49 | 0.05607 | 0.4885 | 0.1896 | 0.3069 | 0.0372 | 0.02073 | 0.01132 |
| int_slow_forward | frozen10 | 16 | 0.001 | 49 | 0.05607 | 0.48 | 0.1996 | 0.3069 | 0.03745 | 0.02172 | 0.01132 |
| int_slow_forward | frozen10 | 16 | 0.01 | 49 | 0.05607 | 0.4724 | 0.2153 | 0.3069 | 0.03869 | 0.02362 | 0.01132 |
| int_slow_forward | input | 4 | 0.0001 | 49 | 0.01131 | 0.9358 | 0.06416 | -4.332e-09 | 0.01107 | 0.001234 | 3.594e-09 |
| int_slow_forward | input | 4 | 0.001 | 49 | 0.01131 | 0.8492 | 0.1508 | -4.332e-09 | 0.0103 | 0.001966 | 3.594e-09 |
| int_slow_forward | input | 4 | 0.01 | 49 | 0.01131 | 0.5985 | 0.4015 | -4.332e-09 | 0.008399 | 0.003838 | 3.594e-09 |
| int_slow_forward | input | 8 | 0.0001 | 49 | 0.01131 | 0.9093 | 0.09069 | -4.332e-09 | 0.01108 | 0.001656 | 3.594e-09 |
| int_slow_forward | input | 8 | 0.001 | 49 | 0.01131 | 0.8251 | 0.1749 | -4.332e-09 | 0.01031 | 0.002319 | 3.594e-09 |
| int_slow_forward | input | 8 | 0.01 | 49 | 0.01131 | 0.5838 | 0.4162 | -4.332e-09 | 0.008409 | 0.004056 | 3.594e-09 |
| int_slow_forward | input | 16 | 0.0001 | 49 | 0.01131 | 0.879 | 0.121 | -4.332e-09 | 0.01114 | 0.002149 | 3.594e-09 |
| int_slow_forward | input | 16 | 0.001 | 49 | 0.01131 | 0.8019 | 0.1981 | -4.332e-09 | 0.01038 | 0.002686 | 3.594e-09 |
| int_slow_forward | input | 16 | 0.01 | 49 | 0.01131 | 0.5754 | 0.4246 | -4.332e-09 | 0.008509 | 0.00427 | 3.594e-09 |
| int_static | b0 | 4 | 0.0001 | 49 | 0.01267 | 0.1767 | 0.5984 | 0.2124 | 0.005576 | 0.008799 | 0.001486 |
| int_static | b0 | 4 | 0.001 | 49 | 0.01267 | 0.1552 | 0.6183 | 0.2124 | 0.005342 | 0.008975 | 0.001486 |
| int_static | b0 | 4 | 0.01 | 49 | 0.01267 | 0.129 | 0.647 | 0.2124 | 0.005158 | 0.009207 | 0.001486 |
| int_static | b0 | 8 | 0.0001 | 49 | 0.01267 | 0.1032 | 0.6717 | 0.2124 | 0.004936 | 0.009532 | 0.001486 |
| int_static | b0 | 8 | 0.001 | 49 | 0.01267 | 0.09425 | 0.6814 | 0.2124 | 0.004745 | 0.009602 | 0.001486 |
| int_static | b0 | 8 | 0.01 | 49 | 0.01267 | 0.07884 | 0.6964 | 0.2124 | 0.004422 | 0.009696 | 0.001486 |
| int_static | b0 | 16 | 0.0001 | 49 | 0.01267 | 0.06367 | 0.7101 | 0.2124 | 0.004138 | 0.009877 | 0.001486 |
| int_static | b0 | 16 | 0.001 | 49 | 0.01267 | 0.05879 | 0.7152 | 0.2124 | 0.004072 | 0.009903 | 0.001486 |
| int_static | b0 | 16 | 0.01 | 49 | 0.01267 | 0.05154 | 0.7218 | 0.2124 | 0.003847 | 0.009936 | 0.001486 |
| int_static | codec_sdvae | 4 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 4 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 4 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 8 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 8 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 8 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 16 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 16 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | codec_sdvae | 16 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | frozen10 | 4 | 0.0001 | 49 | 0.01925 | 0.1258 | 0.3675 | 0.499 | 0.006225 | 0.0103 | 0.006582 |
| int_static | frozen10 | 4 | 0.001 | 49 | 0.01925 | 0.1108 | 0.3823 | 0.499 | 0.005897 | 0.01054 | 0.006582 |
| int_static | frozen10 | 4 | 0.01 | 49 | 0.01925 | 0.09073 | 0.4041 | 0.499 | 0.005438 | 0.01086 | 0.006582 |
| int_static | frozen10 | 8 | 0.0001 | 49 | 0.01925 | 0.07616 | 0.4189 | 0.499 | 0.005141 | 0.01124 | 0.006582 |
| int_static | frozen10 | 8 | 0.001 | 49 | 0.01925 | 0.06809 | 0.4261 | 0.499 | 0.004967 | 0.01135 | 0.006582 |
| int_static | frozen10 | 8 | 0.01 | 49 | 0.01925 | 0.05838 | 0.4358 | 0.499 | 0.004666 | 0.01156 | 0.006582 |
| int_static | frozen10 | 16 | 0.0001 | 49 | 0.01925 | 0.05097 | 0.4466 | 0.499 | 0.004545 | 0.01182 | 0.006582 |
| int_static | frozen10 | 16 | 0.001 | 49 | 0.01925 | 0.04762 | 0.4487 | 0.499 | 0.004396 | 0.0119 | 0.006582 |
| int_static | frozen10 | 16 | 0.01 | 49 | 0.01925 | 0.04327 | 0.4529 | 0.499 | 0.004155 | 0.01201 | 0.006582 |
| int_static | input | 4 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 4 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 4 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 8 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 8 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 8 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 16 | 0.0001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 16 | 0.001 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| int_static | input | 16 | 0.01 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Spectrum: fraction of the total power of the reprojected luminance difference in the band 1/8 cycles/px +- 10% (per frame, then mean and median over frames; NaN = zero difference energy). The radially averaged profiles are in `docs/codec_csv/spectrum_radial.csv`.

| traj | seq | band_frac_mean | band_frac_median | n_frames_defined |
|---|---|---|---|---|
| int_slow_forward | ar3 | 0.04663 | 0.04645 | 149 |
| int_slow_forward | b0 | 0.05274 | 0.05318 | 149 |
| int_slow_forward | codec_ft_sdenc | 0.05177 | 0.05187 | 149 |
| int_slow_forward | codec_ft_taesdenc | 0.04933 | 0.04901 | 149 |
| int_slow_forward | codec_sdvae | 0.0297 | 0.02955 | 149 |
| int_slow_forward | codec_taesd | 0.04531 | 0.04524 | 149 |
| int_slow_forward | frozen10 | 0.03166 | 0.02913 | 149 |
| int_slow_forward | frozen3 | 0.02608 | 0.02405 | 149 |
| int_slow_forward | input | 0.02711 | 0.02699 | 149 |
| int_static | ar3 | 0.04364 | 0.04397 | 149 |
| int_static | b0 | 0.05156 | 0.05292 | 149 |
| int_static | codec_ft_sdenc | nan | nan | 0 |
| int_static | codec_ft_taesdenc | nan | nan | 0 |
| int_static | codec_sdvae | nan | nan | 0 |
| int_static | codec_taesd | nan | nan | 0 |
| int_static | frozen10 | 0.05763 | 0.06036 | 149 |
| int_static | frozen3 | 0.05161 | 0.0544 | 149 |
| int_static | input | nan | nan | 0 |

## E8. Within-model autoregression control

`b0` autoregressive 10 steps; `frozen10` / `frozen3` previous-frame input (condition image and irradiance source) frozen to frame 0's B0 output with frame 0's base colour; `ar3` autoregressive 3 step full VAE (same generation as E9 arm A1). Medians over frames of the shares, of F_lin, of the absolute share magnitudes and of the direct component magnitudes.

| traj | run | seq | flicker_disp_mean | F_lin_median | direct_low | abs_share_low | share_low | direct_high | abs_share_high | share_high | direct_R | abs_share_R | share_R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | b0 | 0.02214 | 0.01288 | 0.009426 | 0.001421 | 0.1114 | 0.01339 | 0.008784 | 0.6778 | 0.001623 | 0.002624 | 0.2004 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen10 | 0.06966 | 0.05474 | 0.04013 | 0.02754 | 0.5087 | 0.01881 | 0.008347 | 0.1594 | 0.01102 | 0.01553 | 0.3047 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | ar3 | 0.01904 | 0.009563 | 0.008114 | 0.001508 | 0.1558 | 0.01024 | 0.006457 | 0.6461 | 0.0009436 | 0.001753 | 0.1725 |
| int_slow_forward | 2026-11-23_145637_codec_e78_bistro_interior_slow_forward | frozen3 | 0.05856 | 0.0439 | 0.03475 | 0.02451 | 0.5508 | 0.01592 | 0.006188 | 0.1345 | 0.009093 | 0.01199 | 0.286 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | 0.02143 | 0.01267 | 0.004691 | 0.001262 | 0.09633 | 0.009626 | 0.008303 | 0.6768 | 0.001444 | 0.00265 | 0.2118 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | 0.02465 | 0.01937 | 0.005227 | 0.001308 | 0.07283 | 0.01135 | 0.008125 | 0.4277 | 0.006511 | 0.009614 | 0.4972 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | 0.0176 | 0.009058 | 0.00422 | 0.001366 | 0.1522 | 0.006894 | 0.00591 | 0.6811 | 0.000709 | 0.001371 | 0.1517 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | 0.02309 | 0.01771 | 0.005511 | 0.001475 | 0.0829 | 0.01009 | 0.007213 | 0.4225 | 0.00585 | 0.008637 | 0.4868 |

### Ratios frozen / autoregressive (preregistered rule on `ratio_direct_X`: suppresses X if >= 1.3 on at least 2 of 3 paths, no effect if in [0.85, 1.15] on at least 2 of 3 paths)

| traj | comparison | ratio_direct_low | ratio_abs_share_low | ratio_direct_high | ratio_abs_share_high | ratio_direct_R | ratio_abs_share_R | ratio_flicker |
|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 10 steps vs B0 | 4.258 | 19.37 | 1.405 | 0.9503 | 6.791 | 5.918 | 3.146 |
| int_slow_forward | 3 steps vs ar3 | 4.283 | 16.25 | 1.554 | 0.9584 | 9.637 | 6.844 | 3.076 |
| int_static | 10 steps vs B0 | 1.114 | 1.037 | 1.179 | 0.9786 | 4.509 | 3.627 | 1.15 |
| int_static | 3 steps vs ar3 | 1.306 | 1.08 | 1.463 | 1.22 | 8.251 | 6.299 | 1.311 |

### Preregistered E8 reading

(needs all three interior paths)

## E9. Closed loop ablation of the fast configuration

Feeding back: in the fast configuration the model receives the ACCUMULATED frame (SESSION_LOG.md, code quoted). Arms: A1 steps only (3 steps, SD VAE, no accumulation), A2 decoder only (10 steps, gdec_nog), A3 accumulation only (10 steps, SD VAE, a = 0.4, accumulated frame fed back), A5 conditioning encoder only (10 steps, TAESD encode of the history; not requested, the fast configuration also changes it), A4 fast configuration with the raw frame fed back. `q = LPIPS(displayed frame, B0 loop a) / F_t`, `F_t` = E3 closed loop floor (two independent B0 loops, `e3.csv` of the path's revision run); frames with F_t < 0.02 are excluded. FAST = the E3 run (`rev2-*` run directory named in the row).

| traj | arm | run | n_used | q_median | spearman_t_q | q_1_30 | q_31_60 | q_61_90 | q_91_120 | q_121_149 | first_window | last_window | rel_change | drift_flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | FAST (E3) | 2026-11-22_152439_rev_bistro_interior_slow_forward | 149 | 3.349 | -0.1567 | 2.9 | 3.633 | 3.643 | 3.315 | 2.905 | 2.9 | 3.208 | 0.1064 | False |
| int_slow_forward | A1_steps | 2026-11-23_072727_codec_e9_bistro_interior_slow_forward | 149 | 1.102 | 0.4342 | 0.8021 | 1.081 | 1.166 | 1.126 | 1.072 | 0.8021 | 1.118 | 0.3934 | True |
| int_slow_forward | A2_decoder | 2026-11-23_072727_codec_e9_bistro_interior_slow_forward | 149 | 1.335 | 0.1134 | 1.249 | 1.347 | 1.378 | 1.35 | 1.261 | 1.249 | 1.333 | 0.06772 | False |
| int_slow_forward | A3_accum | 2026-11-23_072727_codec_e9_bistro_interior_slow_forward | 149 | 2.419 | -0.00673 | 2.019 | 2.591 | 2.608 | 2.453 | 2.141 | 2.019 | 2.361 | 0.1694 | False |
| int_slow_forward | A5_encoder | 2026-11-23_072727_codec_e9_bistro_interior_slow_forward | 149 | 1.432 | -0.1025 | 1.325 | 1.602 | 1.743 | 1.364 | 1.234 | 1.325 | 1.305 | -0.01465 | False |
| int_slow_forward | A4_fast_rawfeedback | 2026-11-23_072727_codec_e9_bistro_interior_slow_forward | 149 | 2.962 | -0.2504 | 2.761 | 3.138 | 3.089 | 2.881 | 2.555 | 2.761 | 2.776 | 0.005729 | False |
| ext_slow_forward | FAST (E3) | 2026-11-22_185033_rev_bistro_exterior_slow_forward | 149 | 1.788 | 0.1485 | 1.721 | 1.899 | 1.661 | 1.794 | 1.822 | 1.721 | 1.806 | 0.04947 | False |
| ext_slow_forward | A1_steps | 2026-11-23_065151_codec_e9_bistro_exterior_slow_forward | 149 | 0.9513 | 0.7638 | 0.7877 | 0.9521 | 0.8801 | 1.03 | 1.064 | 0.7877 | 1.053 | 0.3363 | True |
| ext_slow_forward | A2_decoder | 2026-11-23_065151_codec_e9_bistro_exterior_slow_forward | 149 | 1.766 | -0.006338 | 1.683 | 1.941 | 1.707 | 1.806 | 1.719 | 1.683 | 1.776 | 0.0553 | False |
| ext_slow_forward | A3_accum | 2026-11-23_065151_codec_e9_bistro_exterior_slow_forward | 149 | 1.186 | 0.3071 | 1.053 | 1.299 | 1.108 | 1.158 | 1.268 | 1.053 | 1.221 | 0.159 | False |
| ext_slow_forward | A5_encoder | 2026-11-23_065151_codec_e9_bistro_exterior_slow_forward | 149 | 1.632 | 0.08818 | 1.643 | 1.76 | 1.541 | 1.627 | 1.684 | 1.643 | 1.646 | 0.001892 | False |
| ext_slow_forward | A4_fast_rawfeedback | 2026-11-23_065151_codec_e9_bistro_exterior_slow_forward | 149 | 1.743 | 0.115 | 1.721 | 1.856 | 1.653 | 1.761 | 1.781 | 1.721 | 1.766 | 0.02626 | False |
| ext_static | FAST (E3) | 2026-11-22_201726_rev_bistro_exterior_static | 149 | 1.808 | -0.1082 | 1.801 | 1.864 | 1.801 | 1.851 | 1.731 | 1.801 | 1.782 | -0.0109 | False |
| ext_static | A1_steps | 2026-11-23_065135_codec_e9_bistro_exterior_static | 149 | 0.9588 | 0.1726 | 0.8986 | 0.9831 | 0.9715 | 0.9983 | 0.9136 | 0.8986 | 0.9681 | 0.07736 | False |
| ext_static | A2_decoder | 2026-11-23_065135_codec_e9_bistro_exterior_static | 149 | 1.763 | 0.08801 | 1.674 | 1.839 | 1.784 | 1.858 | 1.68 | 1.674 | 1.754 | 0.04777 | False |
| ext_static | A3_accum | 2026-11-23_065135_codec_e9_bistro_exterior_static | 149 | 1.107 | 0.1633 | 1.068 | 1.157 | 1.065 | 1.171 | 1.111 | 1.068 | 1.137 | 0.06514 | False |
| ext_static | A5_encoder | 2026-11-23_065135_codec_e9_bistro_exterior_static | 149 | 1.759 | 0.02431 | 1.512 | 1.835 | 1.74 | 1.805 | 1.676 | 1.512 | 1.717 | 0.1356 | False |
| ext_static | A4_fast_rawfeedback | 2026-11-23_065135_codec_e9_bistro_exterior_static | 149 | 1.774 | -0.04853 | 1.776 | 1.758 | 1.78 | 1.816 | 1.698 | 1.776 | 1.771 | -0.002313 | False |
| ext_turn_A | FAST (E3) | 2026-11-22_183142_rev_bistro_exterior_fast_turn | 149 | 1.676 | -0.04287 | 1.528 | 1.88 | 2.377 | 1.755 | 1.531 | 1.528 | 1.589 | 0.03987 | False |
| ext_turn_A | A1_steps | 2026-11-23_065218_codec_e9_bistro_exterior_fast_turn | 149 | 0.7714 | -0.06548 | 0.7877 | 0.8809 | 0.5511 | 0.7438 | 0.7929 | 0.7877 | 0.766 | -0.02754 | False |
| ext_turn_A | A2_decoder | 2026-11-23_065218_codec_e9_bistro_exterior_fast_turn | 149 | 1.158 | -0.02538 | 0.9922 | 1.345 | 2.198 | 1.048 | 1.096 | 0.9922 | 1.093 | 0.1014 | False |
| ext_turn_A | A3_accum | 2026-11-23_065218_codec_e9_bistro_exterior_fast_turn | 149 | 0.7883 | 0.095 | 0.6982 | 0.6949 | 1.142 | 0.9793 | 0.6926 | 0.6982 | 0.8272 | 0.1847 | False |
| ext_turn_A | A5_encoder | 2026-11-23_065218_codec_e9_bistro_exterior_fast_turn | 149 | 0.6591 | 0.2001 | 0.5508 | 0.8195 | 0.6425 | 0.6538 | 0.7107 | 0.5508 | 0.6638 | 0.2052 | False |
| ext_turn_A | A4_fast_rawfeedback | 2026-11-23_065218_codec_e9_bistro_exterior_fast_turn | 149 | 1.688 | -0.05525 | 1.524 | 1.914 | 2.422 | 1.72 | 1.494 | 1.524 | 1.57 | 0.03066 | False |
| ext_turn_B | FAST (E3) | 2026-11-22_211749_rev_bistro_exterior_fast_turn_b | 149 | 1.732 | 0.05592 | 1.554 | 1.549 | 1.546 | 2.519 | 1.606 | 1.554 | 1.856 | 0.194 | False |
| ext_turn_B | A1_steps | 2026-11-23_072644_codec_e9_bistro_exterior_fast_turn_b | 149 | 1.008 | 0.4763 | 0.895 | 0.9827 | 0.7361 | 1.249 | 1.159 | 0.895 | 1.175 | 0.3125 | True |
| ext_turn_B | A2_decoder | 2026-11-23_072644_codec_e9_bistro_exterior_fast_turn_b | 149 | 1.533 | 0.03598 | 1.452 | 1.339 | 1.428 | 2.227 | 1.486 | 1.452 | 1.648 | 0.1347 | False |
| ext_turn_B | A3_accum | 2026-11-23_072644_codec_e9_bistro_exterior_fast_turn_b | 149 | 1.155 | 0.5278 | 0.5896 | 1.176 | 1.122 | 1.585 | 1.176 | 0.5896 | 1.242 | 1.106 | True |
| ext_turn_B | A5_encoder | 2026-11-23_072644_codec_e9_bistro_exterior_fast_turn_b | 149 | 1.506 | 0.3183 | 1.519 | 1.423 | 0.853 | 1.664 | 1.585 | 1.519 | 1.611 | 0.0603 | False |
| ext_turn_B | A4_fast_rawfeedback | 2026-11-23_072644_codec_e9_bistro_exterior_fast_turn_b | 149 | 1.722 | 0.04835 | 1.546 | 1.631 | 1.662 | 2.597 | 1.599 | 1.546 | 1.846 | 0.1937 | False |

### Preregistered reading: a component is the main cause of the E3 gap on a path if `(median q_arm - 1) >= 0.6 x (median q_FAST - 1)`; the feedback of the accumulated frame is a main cause if `(q_FAST - q_A4) >= 0.6 x (q_FAST - 1)`

| traj | q_FAST | excess_FAST | excess_A1_steps | main_cause_A1_steps | excess_A2_decoder | main_cause_A2_decoder | excess_A3_accum | main_cause_A3_accum | excess_A5_encoder | main_cause_A5_encoder | q_A4 | feedback_main_cause |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 3.349 | 2.349 | 0.1022 | False | 0.3349 | False | 1.419 | True | 0.4319 | False | 2.962 | False |
| ext_slow_forward | 1.788 | 0.7875 | -0.04865 | False | 0.7658 | True | 0.1855 | False | 0.6321 | True | 1.743 | False |
| ext_static | 1.808 | 0.8084 | -0.04122 | False | 0.7631 | True | 0.107 | False | 0.7588 | True | 1.774 | False |
| ext_turn_A | 1.676 | 0.6763 | -0.2286 | False | 0.1582 | False | -0.2117 | False | -0.3409 | False | 1.688 | False |
| ext_turn_B | 1.732 | 0.7322 | 0.007547 | False | 0.5329 | True | 0.1555 | False | 0.5055 | True | 1.722 | False |

## Codec share of flicker, one line per path (SD VAE round trip; codec flicker minus input flicker over B0 flicker minus input flicker)

- **int_slow_forward** (run `2026-11-23_145637_codec_e78_bistro_interior_slow_forward`): sdvae R_codec = 1.764; taesd R_codec = 1.321; ft_sdenc R_codec = -0.1936; ft_taesdenc R_codec = -0.3875; input flicker 0.01729, B0 flicker 0.02214.
- **int_static** (run `2026-11-23_065149_codec_e78_bistro_interior_static`): sdvae R_codec = 0; taesd R_codec = 0; ft_sdenc R_codec = 0; ft_taesdenc R_codec = 0; input flicker 0, B0 flicker 0.02143.

