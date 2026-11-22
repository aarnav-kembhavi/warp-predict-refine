source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src:$PWD/third_party/FrameDiffuser:$PWD/scripts
GATEA_ROOT=data/rgbx_c2 GATEA_NAME=gate_a_demod_rgbx_c2 python scripts/gate_a_demod.py configs/x_gdec.yaml > runs/_gatea_c2_stdout.txt 2>&1
tail -1 runs/_gatea_c2_stdout.txt | cut -c1-200
for t in fast_turn slow_forward static; do
  python scripts/rgbx_rgb2x.py albedo --src data/rgbx_c2/$t/seed0_img --out data/rgbx_c2_albedo/$t --steps 30 --frames 150 > runs/_alb_c2_${t}_stdout.txt 2>&1
done
GATEA_ROOT=data/rgbx_c2 ALBEDO_DIR=data/rgbx_c2_albedo GATEA_NAME=gate_a_demod_rgbx_c2_predalbedo python scripts/gate_a_albedo_pred.py configs/x_gdec.yaml > runs/_gatea_c2_pa_stdout.txt 2>&1
tail -1 runs/_gatea_c2_pa_stdout.txt | cut -c1-200
