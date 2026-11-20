source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
python scripts/move1_latency.py > runs/_move1_lat2_stdout.txt 2>&1
python scripts/move1_eval.py int --stage eval --accel --ref-run runs/2026-11-21_033521_move1_int_both > runs/_move1_int_acc2_stdout.txt 2>&1
python scripts/move1_eval.py ext --stage eval --accel --ref-run runs/2026-11-21_035003_move1_ext_both > runs/_move1_ext_acc2_stdout.txt 2>&1
