source scripts/wsl_cuda_env.sh
export PYTHONPATH=$PWD/src
for t in fast_turn slow_forward static; do
  python scripts/irr_pack.py runs/kaggle/cl-irr-$t/raw/$t data/rgbx_irr/$t | tail -1
  python scripts/rgbx_render2.py --traj $t --frames 150 --steps 30 --sign 1,-1,-1 --irr-dir data/rgbx_irr/$t --out runs/rgbx_c2_local > runs/_c2_local_${t}_stdout.txt 2>&1
  tail -1 runs/_c2_local_${t}_stdout.txt | cut -c1-200
done
