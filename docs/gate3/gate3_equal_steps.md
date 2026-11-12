# PROVISIONAL: warp start (B2) vs from noise (B1) at equal steps

## slow_forward

| steps | B1 LPIPS mean | B2 LPIPS mean | B2 / B1 | B1 within 0.126 | B2 within 0.126 | B1 within 0.063 | B2 within 0.063 |
|---|---|---|---|---|---|---|---|
| 2 | 0.1322 | 0.4189 | 3.17 | 0.15 | 0.00 | 0.00 | 0.00 |
| 4 | 0.0525 | 0.2962 | 5.64 | 1.00 | 0.00 | 0.93 | 0.00 |
| 6 | 0.0271 | 0.2289 | 8.44 | 1.00 | 0.00 | 1.00 | 0.00 |
| 8 | 0.0180 | 0.1996 | 11.09 | 1.00 | 0.00 | 1.00 | 0.00 |

Gate 3 pass criterion 1 (PLAN.md), N = 4: median LPIPS B2 0.2956 vs B1 0.0518, ratio 5.71 (pass needs <= 0.5).
Flicker (criterion 3, no worse than B0): B2 N=4 0.0192 vs B0 0.0222.

## fast_turn

| steps | B1 LPIPS mean | B2 LPIPS mean | B2 / B1 | B1 within 0.126 | B2 within 0.126 | B1 within 0.063 | B2 within 0.063 |
|---|---|---|---|---|---|---|---|
| 2 | 0.1170 | 0.4019 | 3.44 | 0.72 | 0.00 | 0.00 | 0.00 |
| 4 | 0.0291 | 0.2959 | 10.18 | 1.00 | 0.00 | 1.00 | 0.00 |
| 6 | 0.0090 | 0.2418 | 26.87 | 1.00 | 0.00 | 1.00 | 0.00 |
| 8 | 0.0021 | 0.2153 | 101.68 | 1.00 | 0.00 | 1.00 | 0.00 |

Gate 3 pass criterion 1 (PLAN.md), N = 4: median LPIPS B2 0.2885 vs B1 0.0311, ratio 9.28 (pass needs <= 0.5).
Flicker (criterion 3, no worse than B0): B2 N=4 0.0132 vs B0 0.0295.

## static

| steps | B1 LPIPS mean | B2 LPIPS mean | B2 / B1 | B1 within 0.126 | B2 within 0.126 | B1 within 0.063 | B2 within 0.063 |
|---|---|---|---|---|---|---|---|
| 2 | 0.2267 | 0.5998 | 2.65 | 0.02 | 0.03 | 0.01 | 0.01 |
| 4 | 0.1488 | 0.5531 | 3.72 | 0.16 | 0.03 | 0.05 | 0.01 |
| 6 | 0.1186 | 0.5102 | 4.30 | 0.46 | 0.03 | 0.07 | 0.01 |
| 8 | 0.1079 | 0.4261 | 3.95 | 0.67 | 0.03 | 0.12 | 0.01 |

Gate 3 pass criterion 1 (PLAN.md), N = 4: median LPIPS B2 0.6124 vs B1 0.1575, ratio 3.89 (pass needs <= 0.5).
Flicker (criterion 3, no worse than B0): B2 N=4 0.0185 vs B0 0.0215.

