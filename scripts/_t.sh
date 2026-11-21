cd /mnt/c/PROJECTS/PAGPCGVR
time ~/blender/blender --background --python scripts/blender_irradiance.py -- --gltf data/assets/bistro/extracted/Bistro_v5_2/BistroInterior.fbx --material-fixup bistro --poses data/trajectories/bistro_interior_fast_turn_150.json --out data/irr_test --spp 32 --start 0 --stop 2 > runs/_irr_test_stdout.txt 2>&1
ls -la data/irr_test
grep -E "^\[info\]|Error|Traceback" runs/_irr_test_stdout.txt | tail
