du -sh ~/miniforge3/pkgs 2>/dev/null; du -sh ~/.cache/pip 2>/dev/null; source ~/miniforge3/etc/profile.d/conda.sh; conda clean -a -y 2>&1 | tail -3; pip cache purge 2>&1 | tail -1; df -h / | tail -1
