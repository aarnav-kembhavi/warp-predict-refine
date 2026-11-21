# kernels/NSIGHT.md: Nsight Compute attempt and the fallback (Closeout step 4)

## ncu: BLOCKED (performance counters not accessible in WSL2)

Nsight Compute 2023.1.0 was installed (`conda install -c nvidia/label/cuda-12.1.0 nsight-compute` into env `gs`, binary `~/miniforge3/envs/gs/nsight-compute/2023.1.0/ncu`).
`ncu --set full --target-processes all python scripts/ncu_target.py ncu` fails on the first kernel with
`==ERROR== Profiling failed because a driver resource was unavailable or the user does not have permission to access NVIDIA GPU Performance Counters` (ERR_NVGPUCTRPERM; log `runs/_ncu_stdout.txt`).
The fix is a Windows side setting (NVIDIA Control Panel > Developer > Manage GPU performance counters > allow all users, or the `RmProfilingAdminOnly` registry value, both need an administrator and a driver reload). I did not change system settings.
**So no ncu numbers exist: occupancy, DRAM throughput %, warp stall reasons and the fp64 instruction share were NOT measured.** Everything below is from the fallback.

## Fallback (all numbers: CUDA event timing, p50 of 200 calls after 20 warm-up, local RTX 3070 Laptop; correctness against the PyTorch reference on a real Bistro pair)

Run `runs/2026-11-21_141916_kernel_variants` (`scripts/ncu_target.py time`; the 512 size is the native eval size, 1080 = the interior frame resized with the intrinsics scaled, not a real 1080p render).
Peak bandwidth: measured device to device copy 420.8 GB/s (`runs/2026-11-21_141947_mem_peak_copy`; the 3070 Laptop spec is 448 GB/s, 7001 MHz memory clock x 256 bit, not measured by me).
"Effective bandwidth" = a lower bound of bytes the kernel must move if every global access missed the caches, divided by the p50 time (formula in `scripts/ncu_target.py`). It can exceed the copy peak because the bilinear history taps overlap and are served by L2/L1.

| variant | 512 p50 ms | 512 max abs err | 512 eff. GB/s | 1080 p50 ms | 1080 eff. GB/s |
|---|---|---|---|---|---|
| reproject, fp64 geometry, coalesced (the kernel of run 1) | 0.496 | 1.8e-7 | 73 | 3.362 | 85 |
| reproject, fp64, naive thread mapping | 0.476 | 1.8e-7 | 76 | 3.287 | 87 |
| reproject, **fp32 geometry**, coalesced | **0.100** | 3.9e-5 | 360 | **0.528** | 542 |
| reproject, fp32, naive thread mapping | 0.272 | 3.9e-5 | 133 | 2.106 | 136 |
| GTAA fused, shared tile, fp64 | 0.418 | 2.4e-7 | 92 | 2.955 | 102 |
| GTAA fused, no shared memory, fp64 | 0.433 | 2.4e-7 | 88 | 2.789 | 109 |
| GTAA fused, shared tile, fp32 | 0.099 | 0.093 | 385 | 0.536 | 565 |
| GTAA fused, no shared memory, fp32 | 0.095 | 0.093 | 404 | 0.503 | 602 |
| GTAA unfused (reproject + resolve, 2 kernels), fp64 | 0.502 | 2.4e-7 | 91 | 3.644 | 100 |

## What the fallback shows

1. **fp64 hypothesis: CONFIRMED by experiment, not by counters.** Replacing the float64 geometry by float32 makes the reproject kernel 4.9x faster at 512 (0.496 -> 0.100 ms) and 6.4x at 1080 (3.36 -> 0.53 ms). With fp64 the kernel moves only 73 to 109 GB/s (17 to 26% of the measured copy peak): compute (fp64 rate 1/64 on this chip) limited, not memory limited.
2. **Cost of fp32 geometry (accuracy):** reproject error 3.9e-5 and mask agreement 99.9992% at 512: this would still pass G-K1 (1e-4 and 99.9%). At the resized 1080 input the error is 1.5e-4. The fused GTAA with fp32 geometry has max abs error 0.09 (a few validity flips at thresholds), failing G-K2 (1e-3). So fp32 is acceptable for the warp, not for the bit-matching GTAA gate as defined.
3. **Coalescing matters only once the compute bound is removed:** with fp64 the naive thread mapping (consecutive threads step down a column, stride 512 floats) costs nothing (0.476 vs 0.496 ms); with fp32 it is 2.7x slower at 512 and 4.0x at 1080 (effective 133 vs 360 GB/s at 512).
4. **Shared memory tile:** no benefit (fp64 0.418 vs 0.433 ms, fp32 0.099 vs 0.095 ms at 512; 1080 the same within noise). The 3x3 neighbourhood is served by L1 at these sizes.
5. **Fusion:** fused GTAA 0.418 ms vs unfused 0.502 ms at 512 (1.20x), 2.96 vs 3.64 ms at 1080 (1.23x), fp64.
6. **Memory or compute bound:** fp64 variants compute bound (fp64 throughput); fp32 coalesced variants bandwidth bound at 360 to 600 GB/s effective, i.e. at or above the measured copy peak once cache reuse is counted.
Not measured (needs ncu): achieved occupancy, DRAM throughput percent of peak, warp stall reasons, instruction mix, register and shared memory pressure. The run 1 numbers in `kernels/BENCH.md` (reproject 0.877 ms) were taken on a cooler or differently loaded GPU state than this run (0.496 ms for the same kernel); compare variants inside one run only.
