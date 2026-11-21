source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src
for t in fast_turn slow_forward static; do
  python scripts/rgbx_rgb2x.py albedo --src data/rgbx_c1/$t/seed0_img --out data/rgbx_c1_albedo/$t --steps 30 --frames 150 > runs/_alb_c1_${t}_stdout.txt 2>&1
  tail -2 runs/_alb_c1_${t}_stdout.txt | cut -c1-200
done
