# CODEC_RESULTS.md: E7 codec floor, E8 autoregression control, E9 closed loop ablation (branch exp/codec-control)

Criteria: `docs/PREREG_CODEC.md` (commit 4db2f87, amendment 1 appended before any job was submitted). All tables are generated from run directories by `scripts/codec_report.py`; CSVs are in `docs/codec_csv/`. The paper is not edited. No push.

## E7. Codec floor on Bistro

Input = base colour x Lambert shading (`l = normalize(0.3, 0.8, 0.5)`, gain so the median covered luminance of frame 0 is 0.18); a Cycles sequence does not exist (only frame 0 of each pack has a render), skipped. Each frame goes independently through the codec. Flicker = paper Eq. 3 (display space, exact reprojection, valid pixels), mean and median over frames 1 to 149. `R_codec = (flicker_codec - flicker_input) / (flicker_B0 - flicker_input)`; B0 = the closed loop B0 recomputed in the same job (bit identical to `runs/kaggle/rev2-int-*`, checked below).

| traj | run | seq | flicker_mean | flicker_median | excess_vs_input | R_codec |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | input | 0.01729 | 0.01734 | 0 | nan |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_sdvae | 0.02585 | 0.02594 | 0.008565 | 1.705 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_taesd | 0.0237 | 0.02394 | 0.006418 | 1.278 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | 0.01635 | 0.0165 | -0.0009401 | -0.1872 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | 0.0154 | 0.01549 | -0.001882 | -0.3747 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | b0 | 0.02231 | 0.0216 | 0.005022 | nan |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen10 | 0.06966 | 0.06889 | 0.05237 | nan |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | ar3 | 0.01903 | 0.01784 | 0.001749 | nan |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen3 | 0.05855 | 0.05839 | 0.04126 | nan |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | input | 0.02087 | 0.02092 | 0 | nan |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_sdvae | 0.03061 | 0.03148 | 0.009739 | 1.124 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_taesd | 0.0274 | 0.02858 | 0.006527 | 0.7535 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_sdenc | 0.01994 | 0.02043 | -0.0009337 | -0.1078 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_taesdenc | 0.01912 | 0.01992 | -0.001756 | -0.2027 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | b0 | 0.02953 | 0.02818 | 0.008662 | nan |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen10 | 0.0773 | 0.07427 | 0.05642 | nan |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | ar3 | 0.0274 | 0.0257 | 0.006527 | nan |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen3 | 0.06656 | 0.06372 | 0.04569 | nan |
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
| int_slow_forward | 1.705 | explains |
| int_fast_turn | 1.124 | explains |
| int_static | 0 | negligible |

### Static check: max abs difference between consecutive outputs (identical input frames should give identical outputs; expectation confirmed if <= 1e-6 for every codec on the static path)

| traj | run | codec_sdvae | codec_taesd | codec_ft_sdenc | codec_ft_taesdenc | input |
|---|---|---|---|---|---|---|
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | 1 | 1 | 0.9736 | 0.9688 | 1 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | 1 | 1 | 1 | 0.9966 | 1 |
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
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | input | R | 0.01182 | 0.02087 | -6.103e-10 | -4.066e-08 | 1.059e-09 | -8.592e-08 | 1.358e-07 | 0.7383 | 0 | -5.983e-12 | 1.504e-09 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | input | high | 0.01182 | 0.02087 | 0.1704 | 0.05802 | 0.2122 | 0.03661 | 0.3022 | 0 | 0 | 0.002263 | 0.002717 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | input | low | 0.01182 | 0.02087 | 0.8296 | 0.7878 | 0.942 | 0.6978 | 0.9634 | 0 | 0 | 0.01014 | 0.01109 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_sdvae | R | 0.01803 | 0.03061 | 0.04057 | 0.0161 | 0.08712 | 0.009386 | 0.1094 | 0 | 0 | 0.0008325 | 0.000556 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_sdvae | high | 0.01803 | 0.03061 | 0.9055 | 0.8546 | 0.9265 | 0.7997 | 0.9345 | 0 | 0 | 0.01618 | 0.01799 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_sdvae | low | 0.01803 | 0.03061 | 0.05253 | 0.04347 | 0.07815 | 0.03911 | 0.151 | 0 | 0 | 0.001029 | 0.007035 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_taesd | R | 0.01484 | 0.0274 | 0.02678 | 0.01714 | 0.07639 | 0.009468 | 0.1315 | 0 | 0 | 0.0004307 | 0.000329 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_taesd | high | 0.01484 | 0.0274 | 0.8797 | 0.8202 | 0.9093 | 0.7174 | 0.919 | 0 | 0 | 0.01298 | 0.01532 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_taesd | low | 0.01484 | 0.0274 | 0.0814 | 0.06665 | 0.125 | 0.05249 | 0.2511 | 0 | 0 | 0.001269 | 0.007044 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_sdenc | R | 0.01131 | 0.01994 | 0.02333 | 0.008877 | 0.03302 | 0.005934 | 0.04691 | 0 | 0 | 0.0002707 | 0.0002294 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_sdenc | high | 0.01131 | 0.01994 | 0.8637 | 0.8354 | 0.877 | 0.6948 | 0.887 | 0 | 0 | 0.009865 | 0.01209 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_sdenc | low | 0.01131 | 0.01994 | 0.113 | 0.09336 | 0.1535 | 0.08421 | 0.294 | 0 | 0 | 0.001332 | 0.00658 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_taesdenc | R | 0.01041 | 0.01912 | 0.02298 | 0.009601 | 0.03351 | 0.005718 | 0.04061 | 0 | 0 | 0.0002409 | 0.0002568 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_taesdenc | high | 0.01041 | 0.01912 | 0.8434 | 0.8044 | 0.8629 | 0.6155 | 0.8724 | 0 | 0 | 0.008409 | 0.01078 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | codec_ft_taesdenc | low | 0.01041 | 0.01912 | 0.1298 | 0.1123 | 0.1817 | 0.1029 | 0.3723 | 0 | 0 | 0.001393 | 0.006536 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | b0 | R | 0.01579 | 0.02953 | 0.04305 | 0.008724 | 0.1049 | 0.002015 | 0.3882 | 0 | 0 | 0.0006538 | 0.0003096 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | b0 | high | 0.01579 | 0.02953 | 0.3986 | 0.2116 | 0.5692 | 0.07186 | 0.6886 | 0 | 0 | 0.006169 | 0.01053 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | b0 | low | 0.01579 | 0.02953 | 0.5355 | 0.3715 | 0.7609 | 0.2485 | 0.9233 | 0 | 0 | 0.007942 | 0.01312 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen10 | R | 0.05609 | 0.0773 | 0.1549 | 0.06105 | 0.2953 | 0.005282 | 0.4378 | 0 | 0 | 0.008972 | 0.007181 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen10 | high | 0.05609 | 0.0773 | 0.1115 | 0.06257 | 0.213 | 0.0336 | 0.3965 | 0 | 0 | 0.00637 | 0.01713 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen10 | low | 0.05609 | 0.0773 | 0.7093 | 0.5321 | 0.8593 | 0.2799 | 0.9229 | 0 | 0 | 0.03874 | 0.04582 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | ar3 | R | 0.01471 | 0.0274 | 0.03554 | 0.006857 | 0.08425 | 0.00149 | 0.3662 | 0 | 0 | 0.0005263 | 0.0002524 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | ar3 | high | 0.01471 | 0.0274 | 0.3207 | 0.1286 | 0.4739 | 0.04255 | 0.6142 | 0 | 0 | 0.004144 | 0.008775 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | ar3 | low | 0.01471 | 0.0274 | 0.6411 | 0.4628 | 0.8449 | 0.325 | 0.9458 | 0 | 0 | 0.009062 | 0.01327 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen3 | R | 0.04887 | 0.06656 | 0.1301 | 0.04212 | 0.2746 | 0.003935 | 0.4795 | 0 | 0 | 0.006458 | 0.005712 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen3 | high | 0.04887 | 0.06656 | 0.0905 | 0.04588 | 0.1691 | 0.02061 | 0.3182 | 0 | 0 | 0.00417 | 0.01378 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen3 | low | 0.04887 | 0.06656 | 0.7661 | 0.5716 | 0.8839 | 0.3863 | 0.9548 | 0 | 0 | 0.03465 | 0.0405 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | input | R | 0.01129 | 0.01729 | -6.908e-09 | -3.615e-08 | 4.15e-09 | -1.146e-07 | 2.451e-08 | 0.745 | 0 | -7.464e-11 | 3.531e-09 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | input | high | 0.01129 | 0.01729 | 0.1749 | 0.1277 | 0.2095 | 0.124 | 0.2206 | 0 | 0 | 0.001811 | 0.002303 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | input | low | 0.01129 | 0.01729 | 0.8251 | 0.7905 | 0.8723 | 0.7794 | 0.876 | 0 | 0 | 0.009335 | 0.01031 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_sdvae | R | 0.01677 | 0.02585 | 0.06043 | 0.05449 | 0.06913 | 0.04365 | 0.07769 | 0 | 0 | 0.0009997 | 0.0006659 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_sdvae | high | 0.01677 | 0.02585 | 0.8936 | 0.8826 | 0.8999 | 0.863 | 0.9059 | 0 | 0 | 0.01492 | 0.01696 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_sdvae | low | 0.01677 | 0.02585 | 0.04585 | 0.04164 | 0.05267 | 0.03863 | 0.0793 | 0 | 0 | 0.0007298 | 0.006307 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_taesd | R | 0.01403 | 0.0237 | 0.04473 | 0.03117 | 0.05639 | 0.02667 | 0.07103 | 0 | 0 | 0.0006126 | 0.0004342 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_taesd | high | 0.01403 | 0.0237 | 0.8922 | 0.8728 | 0.9075 | 0.8536 | 0.9138 | 0 | 0 | 0.01261 | 0.01483 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_taesd | low | 0.01403 | 0.0237 | 0.06329 | 0.05769 | 0.07283 | 0.0524 | 0.08766 | 0 | 0 | 0.0008817 | 0.006268 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | R | 0.01001 | 0.01635 | 0.02984 | 0.02622 | 0.03651 | 0.02158 | 0.05218 | 0 | 0 | 0.0002956 | 0.0002194 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | high | 0.01001 | 0.01635 | 0.8845 | 0.8709 | 0.8925 | 0.8419 | 0.9002 | 0 | 0 | 0.008847 | 0.01082 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_sdenc | low | 0.01001 | 0.01635 | 0.08451 | 0.0773 | 0.09718 | 0.07191 | 0.1263 | 0 | 0 | 0.0008212 | 0.005705 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | R | 0.00887 | 0.0154 | 0.03379 | 0.03023 | 0.04004 | 0.0258 | 0.05025 | 0 | 0 | 0.0002907 | 0.0002436 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | high | 0.00887 | 0.0154 | 0.8644 | 0.842 | 0.8752 | 0.8042 | 0.8852 | 0 | 0 | 0.007665 | 0.009831 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | codec_ft_taesdenc | low | 0.00887 | 0.0154 | 0.102 | 0.09067 | 0.122 | 0.08101 | 0.1601 | 0 | 0 | 0.0008818 | 0.00569 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | b0 | R | 0.01282 | 0.02231 | 0.2043 | 0.1532 | 0.34 | 0.1193 | 0.6624 | 0 | 0 | 0.002715 | 0.001677 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | b0 | high | 0.01282 | 0.02231 | 0.6728 | 0.5231 | 0.7427 | 0.119 | 0.7894 | 0 | 0 | 0.008772 | 0.01338 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | b0 | low | 0.01282 | 0.02231 | 0.1127 | 0.08276 | 0.1795 | 0.06556 | 0.5213 | 0 | 0 | 0.001409 | 0.009392 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen10 | R | 0.05478 | 0.06966 | 0.3047 | 0.221 | 0.4642 | 0.1409 | 0.5744 | 0 | 0 | 0.01555 | 0.01104 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen10 | high | 0.05478 | 0.06966 | 0.1594 | 0.08291 | 0.3097 | 0.04417 | 0.499 | 0 | 0 | 0.008349 | 0.01881 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen10 | low | 0.05478 | 0.06966 | 0.5084 | 0.3477 | 0.6398 | 0.06303 | 0.7635 | 0 | 0 | 0.02751 | 0.04014 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | ar3 | R | 0.00954 | 0.01903 | 0.1732 | 0.1032 | 0.3264 | 0.07887 | 0.6121 | 0 | 0 | 0.001693 | 0.0009578 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | ar3 | high | 0.00954 | 0.01903 | 0.6536 | 0.5088 | 0.7553 | 0.07439 | 0.7975 | 0 | 0 | 0.006495 | 0.01028 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | ar3 | low | 0.00954 | 0.01903 | 0.155 | 0.109 | 0.2721 | 0.08272 | 0.5456 | 0 | 0 | 0.001523 | 0.008029 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen3 | R | 0.04391 | 0.05855 | 0.2852 | 0.1953 | 0.4592 | 0.1207 | 0.5732 | 0 | 0 | 0.01198 | 0.009047 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen3 | high | 0.04391 | 0.05855 | 0.1344 | 0.06933 | 0.283 | 0.03418 | 0.5206 | 0 | 0 | 0.006185 | 0.01592 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen3 | low | 0.04391 | 0.05855 | 0.5503 | 0.3918 | 0.6772 | 0.06481 | 0.7999 | 0 | 0 | 0.02441 | 0.03473 |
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
| int_fast_turn | b0 | 4 | 0.0001 | 49 | 0.01601 | 0.6086 | 0.3507 | 0.0473 | 0.01264 | 0.008233 | 0.0002974 |
| int_fast_turn | b0 | 4 | 0.001 | 49 | 0.01601 | 0.593 | 0.3651 | 0.0473 | 0.01377 | 0.009773 | 0.0002974 |
| int_fast_turn | b0 | 4 | 0.01 | 49 | 0.01601 | 0.5753 | 0.3916 | 0.0473 | 0.01448 | 0.01115 | 0.0002974 |
| int_fast_turn | b0 | 8 | 0.0001 | 49 | 0.01601 | 0.5395 | 0.4287 | 0.0473 | 0.01249 | 0.009213 | 0.0002974 |
| int_fast_turn | b0 | 8 | 0.001 | 49 | 0.01601 | 0.5284 | 0.4374 | 0.0473 | 0.01321 | 0.01055 | 0.0002974 |
| int_fast_turn | b0 | 8 | 0.01 | 49 | 0.01601 | 0.5095 | 0.4537 | 0.0473 | 0.01414 | 0.01181 | 0.0002974 |
| int_fast_turn | b0 | 16 | 0.0001 | 49 | 0.01601 | 0.4652 | 0.4873 | 0.0473 | 0.01256 | 0.0104 | 0.0002974 |
| int_fast_turn | b0 | 16 | 0.001 | 49 | 0.01601 | 0.4514 | 0.4935 | 0.0473 | 0.01271 | 0.01135 | 0.0002974 |
| int_fast_turn | b0 | 16 | 0.01 | 49 | 0.01601 | 0.4255 | 0.5182 | 0.0473 | 0.01372 | 0.0125 | 0.0002974 |
| int_fast_turn | codec_sdvae | 4 | 0.0001 | 49 | 0.01762 | 0.1152 | 0.8418 | 0.04209 | 0.006347 | 0.01656 | 0.0005725 |
| int_fast_turn | codec_sdvae | 4 | 0.001 | 49 | 0.01762 | 0.0966 | 0.861 | 0.04209 | 0.007287 | 0.01729 | 0.0005725 |
| int_fast_turn | codec_sdvae | 4 | 0.01 | 49 | 0.01762 | 0.07409 | 0.8838 | 0.04209 | 0.008385 | 0.01863 | 0.0005725 |
| int_fast_turn | codec_sdvae | 8 | 0.0001 | 49 | 0.01762 | 0.05947 | 0.8998 | 0.04209 | 0.005943 | 0.01748 | 0.0005725 |
| int_fast_turn | codec_sdvae | 8 | 0.001 | 49 | 0.01762 | 0.05251 | 0.9065 | 0.04209 | 0.007078 | 0.01799 | 0.0005725 |
| int_fast_turn | codec_sdvae | 8 | 0.01 | 49 | 0.01762 | 0.04123 | 0.9163 | 0.04209 | 0.008159 | 0.0191 | 0.0005725 |
| int_fast_turn | codec_sdvae | 16 | 0.0001 | 49 | 0.01762 | 0.03461 | 0.9238 | 0.04209 | 0.006018 | 0.01809 | 0.0005725 |
| int_fast_turn | codec_sdvae | 16 | 0.001 | 49 | 0.01762 | 0.03226 | 0.9253 | 0.04209 | 0.007159 | 0.01847 | 0.0005725 |
| int_fast_turn | codec_sdvae | 16 | 0.01 | 49 | 0.01762 | 0.02914 | 0.9305 | 0.04209 | 0.008189 | 0.01937 | 0.0005725 |
| int_fast_turn | frozen10 | 4 | 0.0001 | 49 | 0.05425 | 0.7493 | 0.07649 | 0.1549 | 0.04522 | 0.01312 | 0.00744 |
| int_fast_turn | frozen10 | 4 | 0.001 | 49 | 0.05425 | 0.7433 | 0.08207 | 0.1549 | 0.0455 | 0.0152 | 0.00744 |
| int_fast_turn | frozen10 | 4 | 0.01 | 49 | 0.05425 | 0.7302 | 0.09299 | 0.1549 | 0.04604 | 0.01759 | 0.00744 |
| int_fast_turn | frozen10 | 8 | 0.0001 | 49 | 0.05425 | 0.7138 | 0.1152 | 0.1549 | 0.04483 | 0.01531 | 0.00744 |
| int_fast_turn | frozen10 | 8 | 0.001 | 49 | 0.05425 | 0.7093 | 0.1221 | 0.1549 | 0.0448 | 0.01743 | 0.00744 |
| int_fast_turn | frozen10 | 8 | 0.01 | 49 | 0.05425 | 0.7034 | 0.1271 | 0.1549 | 0.04489 | 0.01975 | 0.00744 |
| int_fast_turn | frozen10 | 16 | 0.0001 | 49 | 0.05425 | 0.6881 | 0.147 | 0.1549 | 0.04422 | 0.01832 | 0.00744 |
| int_fast_turn | frozen10 | 16 | 0.001 | 49 | 0.05425 | 0.6791 | 0.1548 | 0.1549 | 0.04388 | 0.01971 | 0.00744 |
| int_fast_turn | frozen10 | 16 | 0.01 | 49 | 0.05425 | 0.6628 | 0.1663 | 0.1549 | 0.04347 | 0.02225 | 0.00744 |
| int_fast_turn | input | 4 | 0.0001 | 49 | 0.01186 | 0.9381 | 0.06191 | -6.333e-10 | 0.01154 | 0.001484 | 1.489e-09 |
| int_fast_turn | input | 4 | 0.001 | 49 | 0.01186 | 0.8432 | 0.1568 | -6.333e-10 | 0.01104 | 0.002587 | 1.489e-09 |
| int_fast_turn | input | 4 | 0.01 | 49 | 0.01186 | 0.5399 | 0.4601 | -6.333e-10 | 0.008818 | 0.005823 | 1.489e-09 |
| int_fast_turn | input | 8 | 0.0001 | 49 | 0.01186 | 0.9159 | 0.08414 | -6.333e-10 | 0.01158 | 0.00191 | 1.489e-09 |
| int_fast_turn | input | 8 | 0.001 | 49 | 0.01186 | 0.8289 | 0.1711 | -6.333e-10 | 0.01109 | 0.002821 | 1.489e-09 |
| int_fast_turn | input | 8 | 0.01 | 49 | 0.01186 | 0.5286 | 0.4714 | -6.333e-10 | 0.008837 | 0.005901 | 1.489e-09 |
| int_fast_turn | input | 16 | 0.0001 | 49 | 0.01186 | 0.8897 | 0.1103 | -6.333e-10 | 0.01166 | 0.00229 | 1.489e-09 |
| int_fast_turn | input | 16 | 0.001 | 49 | 0.01186 | 0.8081 | 0.1919 | -6.333e-10 | 0.01116 | 0.002972 | 1.489e-09 |
| int_fast_turn | input | 16 | 0.01 | 49 | 0.01186 | 0.5233 | 0.4767 | -6.333e-10 | 0.00889 | 0.005948 | 1.489e-09 |
| int_slow_forward | b0 | 4 | 0.0001 | 49 | 0.01253 | 0.1793 | 0.6029 | 0.2049 | 0.007972 | 0.01139 | 0.001632 |
| int_slow_forward | b0 | 4 | 0.001 | 49 | 0.01253 | 0.1664 | 0.6162 | 0.2049 | 0.009512 | 0.01265 | 0.001632 |
| int_slow_forward | b0 | 4 | 0.01 | 49 | 0.01253 | 0.1472 | 0.6344 | 0.2049 | 0.01144 | 0.01459 | 0.001632 |
| int_slow_forward | b0 | 8 | 0.0001 | 49 | 0.01253 | 0.1191 | 0.6594 | 0.2049 | 0.007934 | 0.01239 | 0.001632 |
| int_slow_forward | b0 | 8 | 0.001 | 49 | 0.01253 | 0.1145 | 0.6648 | 0.2049 | 0.009404 | 0.01337 | 0.001632 |
| int_slow_forward | b0 | 8 | 0.01 | 49 | 0.01253 | 0.1056 | 0.6748 | 0.2049 | 0.0113 | 0.01502 | 0.001632 |
| int_slow_forward | b0 | 16 | 0.0001 | 49 | 0.01253 | 0.08329 | 0.6931 | 0.2049 | 0.008299 | 0.01326 | 0.001632 |
| int_slow_forward | b0 | 16 | 0.001 | 49 | 0.01253 | 0.08289 | 0.6948 | 0.2049 | 0.009508 | 0.01394 | 0.001632 |
| int_slow_forward | b0 | 16 | 0.01 | 49 | 0.01253 | 0.07774 | 0.6989 | 0.2049 | 0.01121 | 0.01529 | 0.001632 |
| int_slow_forward | codec_sdvae | 4 | 0.0001 | 49 | 0.01671 | 0.09834 | 0.8407 | 0.05942 | 0.00578 | 0.01564 | 0.0006499 |
| int_slow_forward | codec_sdvae | 4 | 0.001 | 49 | 0.01671 | 0.08128 | 0.8582 | 0.05942 | 0.006534 | 0.01625 | 0.0006499 |
| int_slow_forward | codec_sdvae | 4 | 0.01 | 49 | 0.01671 | 0.06271 | 0.8779 | 0.05942 | 0.007664 | 0.01722 | 0.0006499 |
| int_slow_forward | codec_sdvae | 8 | 0.0001 | 49 | 0.01671 | 0.05171 | 0.8888 | 0.05942 | 0.005472 | 0.0165 | 0.0006499 |
| int_slow_forward | codec_sdvae | 8 | 0.001 | 49 | 0.01671 | 0.04569 | 0.8946 | 0.05942 | 0.006327 | 0.01692 | 0.0006499 |
| int_slow_forward | codec_sdvae | 8 | 0.01 | 49 | 0.01671 | 0.03803 | 0.9022 | 0.05942 | 0.007477 | 0.01769 | 0.0006499 |
| int_slow_forward | codec_sdvae | 16 | 0.0001 | 49 | 0.01671 | 0.03262 | 0.9068 | 0.05942 | 0.005833 | 0.01711 | 0.0006499 |
| int_slow_forward | codec_sdvae | 16 | 0.001 | 49 | 0.01671 | 0.03155 | 0.9081 | 0.05942 | 0.006589 | 0.01738 | 0.0006499 |
| int_slow_forward | codec_sdvae | 16 | 0.01 | 49 | 0.01671 | 0.02852 | 0.9108 | 0.05942 | 0.007521 | 0.01798 | 0.0006499 |
| int_slow_forward | frozen10 | 4 | 0.0001 | 49 | 0.05599 | 0.563 | 0.1221 | 0.3072 | 0.03978 | 0.01556 | 0.0113 |
| int_slow_forward | frozen10 | 4 | 0.001 | 49 | 0.05599 | 0.5551 | 0.1291 | 0.3072 | 0.04007 | 0.01725 | 0.0113 |
| int_slow_forward | frozen10 | 4 | 0.01 | 49 | 0.05599 | 0.5424 | 0.1379 | 0.3072 | 0.04106 | 0.02 | 0.0113 |
| int_slow_forward | frozen10 | 8 | 0.0001 | 49 | 0.05599 | 0.5209 | 0.1569 | 0.3072 | 0.03863 | 0.01795 | 0.0113 |
| int_slow_forward | frozen10 | 8 | 0.001 | 49 | 0.05599 | 0.5156 | 0.1642 | 0.3072 | 0.03911 | 0.01946 | 0.0113 |
| int_slow_forward | frozen10 | 8 | 0.01 | 49 | 0.05599 | 0.5114 | 0.1757 | 0.3072 | 0.04004 | 0.02158 | 0.0113 |
| int_slow_forward | frozen10 | 16 | 0.0001 | 49 | 0.05599 | 0.4886 | 0.1896 | 0.3072 | 0.03723 | 0.02075 | 0.0113 |
| int_slow_forward | frozen10 | 16 | 0.001 | 49 | 0.05599 | 0.4796 | 0.1995 | 0.3072 | 0.03748 | 0.02173 | 0.0113 |
| int_slow_forward | frozen10 | 16 | 0.01 | 49 | 0.05599 | 0.472 | 0.2157 | 0.3072 | 0.03866 | 0.02361 | 0.0113 |
| int_slow_forward | input | 4 | 0.0001 | 49 | 0.01131 | 0.9359 | 0.0641 | -5.194e-09 | 0.01107 | 0.001234 | 3.465e-09 |
| int_slow_forward | input | 4 | 0.001 | 49 | 0.01131 | 0.8492 | 0.1508 | -5.194e-09 | 0.0103 | 0.001967 | 3.465e-09 |
| int_slow_forward | input | 4 | 0.01 | 49 | 0.01131 | 0.5986 | 0.4014 | -5.194e-09 | 0.0084 | 0.003839 | 3.465e-09 |
| int_slow_forward | input | 8 | 0.0001 | 49 | 0.01131 | 0.9092 | 0.09078 | -5.194e-09 | 0.01108 | 0.001655 | 3.465e-09 |
| int_slow_forward | input | 8 | 0.001 | 49 | 0.01131 | 0.8251 | 0.1749 | -5.194e-09 | 0.01032 | 0.002319 | 3.465e-09 |
| int_slow_forward | input | 8 | 0.01 | 49 | 0.01131 | 0.5839 | 0.4161 | -5.194e-09 | 0.008409 | 0.004057 | 3.465e-09 |
| int_slow_forward | input | 16 | 0.0001 | 49 | 0.01131 | 0.879 | 0.121 | -5.194e-09 | 0.01114 | 0.002153 | 3.465e-09 |
| int_slow_forward | input | 16 | 0.001 | 49 | 0.01131 | 0.802 | 0.198 | -5.194e-09 | 0.01038 | 0.002687 | 3.465e-09 |
| int_slow_forward | input | 16 | 0.01 | 49 | 0.01131 | 0.5755 | 0.4245 | -5.194e-09 | 0.008509 | 0.004271 | 3.465e-09 |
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
| int_fast_turn | ar3 | 0.03648 | 0.03688 | 149 |
| int_fast_turn | b0 | 0.04743 | 0.04879 | 149 |
| int_fast_turn | codec_ft_sdenc | 0.05565 | 0.05518 | 149 |
| int_fast_turn | codec_ft_taesdenc | 0.05465 | 0.05373 | 149 |
| int_fast_turn | codec_sdvae | 0.03201 | 0.03128 | 149 |
| int_fast_turn | codec_taesd | 0.04838 | 0.04922 | 149 |
| int_fast_turn | frozen10 | 0.02415 | 0.02297 | 149 |
| int_fast_turn | frozen3 | 0.01953 | 0.01889 | 149 |
| int_fast_turn | input | 0.02704 | 0.02697 | 149 |
| int_slow_forward | ar3 | 0.04676 | 0.04669 | 149 |
| int_slow_forward | b0 | 0.05269 | 0.05273 | 149 |
| int_slow_forward | codec_ft_sdenc | 0.05178 | 0.05188 | 149 |
| int_slow_forward | codec_ft_taesdenc | 0.04933 | 0.04906 | 149 |
| int_slow_forward | codec_sdvae | 0.02971 | 0.02956 | 149 |
| int_slow_forward | codec_taesd | 0.04531 | 0.04523 | 149 |
| int_slow_forward | frozen10 | 0.03167 | 0.02917 | 149 |
| int_slow_forward | frozen3 | 0.02609 | 0.02405 | 149 |
| int_slow_forward | input | 0.0271 | 0.02702 | 149 |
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
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | b0 | 0.02231 | 0.01282 | 0.009392 | 0.001409 | 0.1127 | 0.01338 | 0.008772 | 0.6728 | 0.001677 | 0.002715 | 0.2043 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen10 | 0.06966 | 0.05478 | 0.04014 | 0.02751 | 0.5084 | 0.01881 | 0.008349 | 0.1594 | 0.01104 | 0.01555 | 0.3047 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | ar3 | 0.01903 | 0.00954 | 0.008029 | 0.001523 | 0.155 | 0.01028 | 0.006495 | 0.6536 | 0.0009578 | 0.001693 | 0.1732 |
| int_slow_forward | 2026-11-23_092515_codec_e78_bistro_interior_slow_forward | frozen3 | 0.05855 | 0.04391 | 0.03473 | 0.02441 | 0.5503 | 0.01592 | 0.006185 | 0.1344 | 0.009047 | 0.01198 | 0.2852 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | b0 | 0.02953 | 0.01579 | 0.01312 | 0.007942 | 0.5355 | 0.01053 | 0.006169 | 0.3986 | 0.0003096 | 0.0006538 | 0.04305 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen10 | 0.0773 | 0.05609 | 0.04582 | 0.03874 | 0.7093 | 0.01713 | 0.00637 | 0.1115 | 0.007181 | 0.008972 | 0.1549 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | ar3 | 0.0274 | 0.01471 | 0.01327 | 0.009062 | 0.6411 | 0.008775 | 0.004144 | 0.3207 | 0.0002524 | 0.0005263 | 0.03554 |
| int_fast_turn | 2026-11-23_185121_codec_e78_bistro_interior_fast_turn | frozen3 | 0.06656 | 0.04887 | 0.0405 | 0.03465 | 0.7661 | 0.01378 | 0.00417 | 0.0905 | 0.005712 | 0.006458 | 0.1301 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | b0 | 0.02143 | 0.01267 | 0.004691 | 0.001262 | 0.09633 | 0.009626 | 0.008303 | 0.6768 | 0.001444 | 0.00265 | 0.2118 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen10 | 0.02465 | 0.01937 | 0.005227 | 0.001308 | 0.07283 | 0.01135 | 0.008125 | 0.4277 | 0.006511 | 0.009614 | 0.4972 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | ar3 | 0.0176 | 0.009058 | 0.00422 | 0.001366 | 0.1522 | 0.006894 | 0.00591 | 0.6811 | 0.000709 | 0.001371 | 0.1517 |
| int_static | 2026-11-23_065149_codec_e78_bistro_interior_static | frozen3 | 0.02309 | 0.01771 | 0.005511 | 0.001475 | 0.0829 | 0.01009 | 0.007213 | 0.4225 | 0.00585 | 0.008637 | 0.4868 |

### Ratios frozen / autoregressive (preregistered rule on `ratio_direct_X`: suppresses X if >= 1.3 on at least 2 of 3 paths, no effect if in [0.85, 1.15] on at least 2 of 3 paths)

| traj | comparison | ratio_direct_low | ratio_abs_share_low | ratio_direct_high | ratio_abs_share_high | ratio_direct_R | ratio_abs_share_R | ratio_flicker |
|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 10 steps vs B0 | 4.274 | 19.52 | 1.406 | 0.9519 | 6.583 | 5.725 | 3.123 |
| int_slow_forward | 3 steps vs ar3 | 4.325 | 16.03 | 1.549 | 0.9524 | 9.445 | 7.08 | 3.076 |
| int_fast_turn | 10 steps vs B0 | 3.492 | 4.878 | 1.627 | 1.033 | 23.19 | 13.72 | 2.617 |
| int_fast_turn | 3 steps vs ar3 | 3.051 | 3.824 | 1.57 | 1.006 | 22.63 | 12.27 | 2.429 |
| int_static | 10 steps vs B0 | 1.114 | 1.037 | 1.179 | 0.9786 | 4.509 | 3.627 | 1.15 |
| int_static | 3 steps vs ar3 | 1.306 | 1.08 | 1.463 | 1.22 | 8.251 | 6.299 | 1.311 |

### Preregistered E8 reading

| comparison | component | paths_ge_1.3 | paths_in_0.85_1.15 | reading |
|---|---|---|---|---|
| 10 steps vs B0 | low | 2 | 1 | suppressed by autoregression |
| 10 steps vs B0 | high | 2 | 0 | suppressed by autoregression |
| 10 steps vs B0 | R | 3 | 0 | suppressed by autoregression |
| 3 steps vs ar3 | low | 3 | 0 | suppressed by autoregression |
| 3 steps vs ar3 | high | 3 | 0 | suppressed by autoregression |
| 3 steps vs ar3 | R | 3 | 0 | suppressed by autoregression |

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
| int_fast_turn | FAST (E3) | 2026-11-22_201925_rev_bistro_interior_fast_turn | 149 | 1.805 | 0.1105 | 1.818 | 1.777 | 1.692 | 1.846 | 2.055 | 1.818 | 1.907 | 0.04876 | False |
| int_fast_turn | A1_steps | 2026-11-23_181132_codec_e9_bistro_interior_fast_turn | 149 | 0.7216 | 0.2358 | 0.7421 | 0.6584 | 0.6905 | 0.7665 | 0.7491 | 0.7421 | 0.7624 | 0.02738 | False |
| int_fast_turn | A2_decoder | 2026-11-23_181132_codec_e9_bistro_interior_fast_turn | 149 | 0.734 | 0.05581 | 0.7132 | 0.7811 | 0.708 | 0.7306 | 0.7983 | 0.7132 | 0.7519 | 0.05416 | False |
| int_fast_turn | A3_accum | 2026-11-23_181132_codec_e9_bistro_interior_fast_turn | 149 | 1.037 | -0.2086 | 1.087 | 1.129 | 0.9539 | 0.8642 | 1.136 | 1.087 | 0.9408 | -0.1348 | False |
| int_fast_turn | A5_encoder | 2026-11-23_181132_codec_e9_bistro_interior_fast_turn | 149 | 0.1717 | 0.118 | 0.1901 | 0.1681 | 0.1084 | 0.2468 | 0.1728 | 0.1901 | 0.1985 | 0.04376 | False |
| int_fast_turn | A4_fast_rawfeedback | 2026-11-23_181132_codec_e9_bistro_interior_fast_turn | 149 | 1.718 | 0.1594 | 1.698 | 1.67 | 1.613 | 1.765 | 1.916 | 1.698 | 1.832 | 0.07899 | False |
| int_static | FAST (E3) | 2026-11-22_164741_rev_bistro_interior_static | 149 | 2.016 | 0.6738 | 1.432 | 1.898 | 2.035 | 2.096 | 2.072 | 1.432 | 2.072 | 0.4467 | True |
| int_static | A1_steps | 2026-11-23_124002_codec_e9_bistro_interior_static | 149 | 1.093 | 0.6977 | 0.7416 | 1.019 | 1.121 | 1.095 | 1.142 | 0.7416 | 1.139 | 0.5361 | True |
| int_static | A2_decoder | 2026-11-23_124002_codec_e9_bistro_interior_static | 149 | 1.242 | 0.7246 | 0.9848 | 1.183 | 1.256 | 1.33 | 1.329 | 0.9848 | 1.329 | 0.3497 | True |
| int_static | A3_accum | 2026-11-23_124002_codec_e9_bistro_interior_static | 149 | 1.203 | 0.6197 | 0.8123 | 1.129 | 1.258 | 1.238 | 1.233 | 0.8123 | 1.233 | 0.5176 | True |
| int_static | A5_encoder | 2026-11-23_124002_codec_e9_bistro_interior_static | 149 | 1.542 | 0.5686 | 1.244 | 1.479 | 1.592 | 1.592 | 1.592 | 1.244 | 1.592 | 0.2799 | True |
| int_static | A4_fast_rawfeedback | 2026-11-23_124002_codec_e9_bistro_interior_static | 149 | 1.895 | 0.6672 | 1.508 | 1.808 | 1.927 | 1.981 | 1.971 | 1.508 | 1.973 | 0.3084 | True |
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
| ext_turn_C | FAST (E3) | 2026-11-22_195313_rev_bistro_exterior_fast_turn_c1 | 149 | 1.689 | -0.1118 | 1.755 | 1.746 | 1.411 | 1.9 | 1.696 | 1.755 | 1.736 | -0.01063 | False |
| ext_turn_C | A1_steps | 2026-11-23_191421_codec_e9_bistro_exterior_fast_turn_c1 | 149 | 0.8543 | 0.1356 | 0.6976 | 0.9656 | 0.9476 | 0.8179 | 0.7384 | 0.6976 | 0.811 | 0.1626 | False |
| ext_turn_C | A2_decoder | 2026-11-23_191421_codec_e9_bistro_exterior_fast_turn_c1 | 149 | 1.272 | 0.0004571 | 1.34 | 1.323 | 1.083 | 1.332 | 1.364 | 1.34 | 1.341 | 0.001039 | False |
| ext_turn_C | A3_accum | 2026-11-23_191421_codec_e9_bistro_exterior_fast_turn_c1 | 149 | 0.9164 | -0.1989 | 0.7963 | 0.9181 | 1.048 | 0.9625 | 0.6941 | 0.7963 | 0.844 | 0.05995 | False |
| ext_turn_C | A5_encoder | 2026-11-23_191421_codec_e9_bistro_exterior_fast_turn_c1 | 149 | 0.7757 | 0.192 | 0.402 | 0.9589 | 0.8448 | 0.9275 | 0.6073 | 0.402 | 0.7242 | 0.8014 | True |
| ext_turn_C | A4_fast_rawfeedback | 2026-11-23_191421_codec_e9_bistro_exterior_fast_turn_c1 | 149 | 1.746 | -0.06788 | 1.823 | 1.766 | 1.383 | 1.991 | 1.723 | 1.823 | 1.84 | 0.009556 | False |

### Preregistered reading: a component is the main cause of the E3 gap on a path if `(median q_arm - 1) >= 0.6 x (median q_FAST - 1)`; the feedback of the accumulated frame is a main cause if `(q_FAST - q_A4) >= 0.6 x (q_FAST - 1)`

| traj | q_FAST | excess_FAST | excess_A1_steps | main_cause_A1_steps | excess_A2_decoder | main_cause_A2_decoder | excess_A3_accum | main_cause_A3_accum | excess_A5_encoder | main_cause_A5_encoder | q_A4 | feedback_main_cause |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int_slow_forward | 3.349 | 2.349 | 0.1022 | False | 0.3349 | False | 1.419 | True | 0.4319 | False | 2.962 | False |
| int_fast_turn | 1.805 | 0.8053 | -0.2784 | False | -0.266 | False | 0.03687 | False | -0.8283 | False | 1.718 | False |
| int_static | 2.016 | 1.016 | 0.0925 | False | 0.2418 | False | 0.2026 | False | 0.5421 | False | 1.895 | False |
| ext_slow_forward | 1.788 | 0.7875 | -0.04865 | False | 0.7658 | True | 0.1855 | False | 0.6321 | True | 1.743 | False |
| ext_static | 1.808 | 0.8084 | -0.04122 | False | 0.7631 | True | 0.107 | False | 0.7588 | True | 1.774 | False |
| ext_turn_A | 1.676 | 0.6763 | -0.2286 | False | 0.1582 | False | -0.2117 | False | -0.3409 | False | 1.688 | False |
| ext_turn_B | 1.732 | 0.7322 | 0.007547 | False | 0.5329 | True | 0.1555 | False | 0.5055 | True | 1.722 | False |
| ext_turn_C | 1.689 | 0.6888 | -0.1457 | False | 0.2721 | False | -0.08362 | False | -0.2243 | False | 1.746 | False |

## Codec share of flicker, one line per path (SD VAE round trip; codec flicker minus input flicker over B0 flicker minus input flicker)

- **int_slow_forward** (run `2026-11-23_092515_codec_e78_bistro_interior_slow_forward`): sdvae R_codec = 1.705; taesd R_codec = 1.278; ft_sdenc R_codec = -0.1872; ft_taesdenc R_codec = -0.3747; input flicker 0.01729, B0 flicker 0.02231.
- **int_fast_turn** (run `2026-11-23_185121_codec_e78_bistro_interior_fast_turn`): sdvae R_codec = 1.124; taesd R_codec = 0.7535; ft_sdenc R_codec = -0.1078; ft_taesdenc R_codec = -0.2027; input flicker 0.02087, B0 flicker 0.02953.
- **int_static** (run `2026-11-23_065149_codec_e78_bistro_interior_static`): sdvae R_codec = 0; taesd R_codec = 0; ft_sdenc R_codec = 0; ft_taesdenc R_codec = 0; input flicker 0, B0 flicker 0.02143.


## Readings against the preregistered criteria (docs/PREREG_CODEC.md)

**E7 (SD VAE round trip, `R_codec = (codec - input) / (B0 - input)` of Eq. 3 flicker).**
interior slow_forward 1.705 and interior fast_turn 1.124: both >= 0.5, so the codec **explains** the flicker excess of those paths (it reproduces or exceeds it);
interior static 0: **negligible**, as expected (every codec output is identical frame to frame, max abs difference 0.0 for all four codecs, so the preregistered expectation is confirmed).
Stock TAESD: 1.278, 0.754, 0. The interior fine tuned decoder gives R_codec below 0 (-0.187 and -0.108 with the SD VAE latent, -0.375 and -0.203 with the TAESD latent): it flickers less than its input. Caveats stated before use: the input is a Lambert render, not FrameDiffuser's own image distribution, so R_codec above 1 means the codec adds more flicker to that input than B0 has in total, not that the codec explains more than 100% of B0's flicker; the fixed light leaves 53% of the covered pixels unlit on slow_forward and fast_turn (Amendment 2 of the gain rule); the Cycles sequence input was skipped (no sequence exists). Spectrum: the fraction of power in the 1/8 cycles per pixel band is 0.0297 (SD VAE codec), 0.0271 (input) and 0.0527 (B0) on slow_forward, 0.0320, 0.0270 and 0.0474 on fast_turn; the tiny decoder codec has 0.0518 on slow_forward, about B0's value, so the 8 px band does not identify the SD VAE codec as the source.

**E8 (frozen history, 10 steps, direct component magnitude `mean |d_c|`, frozen / autoregressive B0).**
slow_forward, fast_turn, static: S_low 4.27, 3.49, 1.11; S_high 1.41, 1.63, 1.18; residual R 6.58, 23.19, 4.51; total flicker (Eq. 3) 3.12, 2.62, 1.15.
Preregistered reading: autoregression **suppresses** S_low (2 of 3 paths >= 1.3), S_high (2 of 3) and R (3 of 3); no component meets the "no effect" rule on 2 of 3 paths. Frozen history raises fine scale flicker only by 1.2 to 1.6x, but the low frequency and residual parts by 3.5x to 23x on the moving paths. 3 steps frozen vs the autoregressive 3 step run (`ar3`): S_low 4.33, 3.05, 1.31; S_high 1.55, 1.57, 1.46; R 9.45, 22.63, 8.25 (all components suppressed on 3 of 3 paths).
RGB<->X (stored outputs, recomputed with the same code; table above): see the `rgbx_c1` and `rgbx_c2` rows.

**E9 (median q = LPIPS(displayed, B0) / closed loop floor).** The full fast configuration (E3 runs named in the table) has median q 3.35, 1.81, 2.02 (interior slow, fast, static) and 1.79, 1.81, 1.68, 1.73, 1.69 (exterior slow, static, A, B, C). Single change arms (A1 steps, A2 decoder, A3 accumulation, A5 conditioning encoder) against the 60% rule:
- accumulation (A3) is the main cause on interior slow_forward only (excess 1.42 of 2.35);
- the decoder (A2) and the TAESD conditioning encoder (A5) are main causes on exterior slow_forward, exterior static and exterior turn B (decoder excess 0.77, 0.76, 0.53 of 0.79, 0.81, 0.73);
- no single change reaches 60% on interior fast_turn, interior static, exterior turn A and turn C (the gap there is distributed or an interaction: the full configuration is above every single change);
- the 3 step run alone (A1) stays within the closed loop floor (q 0.72 to 1.10 on all 8 paths), so the step reduction is never the main cause;
- feeding back the accumulated frame instead of the raw frame (A4) is not a main cause on any path (`feedback_main_cause` false on 8 of 8); it lowers q by 0.39 on interior slow_forward (2.96 vs 3.35) and by 0.12 or less on the other seven paths.
Drift (last window vs first window, > 25%): interior static drifts in the full configuration (+44.7%) and in every single change arm (A1 +53.6%, A2 +35.0%, A3 +51.8%, A5 +28.0%, A4 +30.8%); exterior turn B drifts under A1 (+31.3%) and A3 (+110.6%) but not in the full configuration (+19.4%); interior slow_forward drifts under A1 (+39.3%) and exterior slow_forward under A1 (+33.6%) only; turn C under A5 (+80.1%) only.

## Claims in docs/CLAIMS.md touched by E7 to E9

| claim | effect | evidence (run directories) |
|---|---|---|
| Fine scale flicker is regenerated shading (Gate A, CLAIMS F; S_high holds 60 to 70% of the flicker of slow_forward and static) | **supports on static, weakens the attribution on moving paths.** On static the codec adds exactly 0 flicker and B0 still has S_high share 0.677 (the model regenerates the shading itself). On the moving paths an independent per frame SD VAE round trip of a temporally consistent input already produces flicker (R_codec 1.705 and 1.124), 89 to 91% of it fine scale shading (S_high share 0.894 and 0.906), so part of the fine scale flicker there is codec resampling rather than regeneration by the diffusion model; B0's S_high share is 0.673 and 0.399 on those paths | `runs/kaggle/cdc-e78-sf/runs/2026-11-23_092515_codec_e78_bistro_interior_slow_forward`, `runs/2026-11-23_185121_codec_e78_bistro_interior_fast_turn`, `runs/kaggle/cdc-e78-st/runs/2026-11-23_065149_codec_e78_bistro_interior_static` (the 3070 copy of slow_forward `runs/2026-11-23_145637_codec_e78_bistro_interior_slow_forward` gives R_codec 1.764, same reading) |
| Autoregression shapes the flicker structure | **supports.** Freezing the history leaves fine scale flicker at 1.2 to 1.6x but multiplies the low frequency and residual parts by 3.5x to 23x on moving paths; autoregression suppresses all three components under the preregistered rule | the same three E7/E8 run directories (sequences `frozen10`, `frozen3`, `ar3`, `b0`) |
| The fast configuration stays close to B0 | **contradicts in closed loop** (median q 1.68 to 3.35 closed loop floors on all 8 paths); the same history protocol (per frame, B0 history) result is untouched. The decoder and the TAESD encoder drive the gap on exterior paths, accumulation on interior slow_forward; the step reduction never does | E3 runs `runs/kaggle/rev2-*/runs/*rev_*` (named per row in the E9 table) and the E9 run directories listed there |
| Few steps are within the seed floor | **supports in closed loop too**: 3 steps with everything else as B0 has median q 0.72 to 1.10 on all 8 paths (A1) | the E9 run directories of arm A1 (table above) |
| Static drift (E3: only interior static drifts, +44.7%) | **supports that it exists; contradicts a single cause**: all four single change arms drift on interior static (+28.0% to +53.6%) | `runs/kaggle/cdc-e9-int-st/runs/2026-11-23_124002_codec_e9_bistro_interior_static`, E3 `runs/kaggle/rev2-int-st/runs/2026-11-22_164741_rev_bistro_interior_static` |
| Feeding back the accumulated frame hurts the closed loop | **not supported as a main cause**: A4 (raw feedback) lowers q by at most 0.39 (interior slow_forward) and 0.12 elsewhere, far below the 60% rule on every path | the E9 A4 rows |
| An 8 px (latent grid) period identifies codec flicker | **not supported**: the 1/8 cycles per pixel band holds 5% of B0's difference power and 3% of the SD VAE codec's | `spectrum_band.csv` in `docs/codec_csv/` |

## Deviations and notes

- Amendment 1 (generate `ar3` inside the E7/E8 job) and Amendment 2 (input gain when the covered median luminance is 0) of the preregistration were made before any result for the affected paths existed.
- Kaggle jobs: first versions of `cdc-e78-ft*` failed on the Amendment 2 problem and were resubmitted; local 3070 runs were killed repeatedly by low host memory until the WSL memory cap was lowered (logged in SESSION_LOG.md). Whenever a path exists on both Kaggle T4 and the 3070 the report uses the Kaggle one and names its run directory (interior slow_forward: R_codec 1.705 on T4, 1.764 on the 3070).
- Exterior turn A for E7 was not run (optional, not done); the E9 time remained for all 8 paths.
- Every E9 arm and path above uses the same seeds per frame as B0 (`frame_seed(0, t)`); q is normalised by the E3 closed loop floor of the path (two independent B0 closed loops).
