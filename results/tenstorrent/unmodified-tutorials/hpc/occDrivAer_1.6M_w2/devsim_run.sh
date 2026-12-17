#!/bin/bash
export PYTHONPATH=/home/ttuser/flx/flx3-cover/repo TT_VISIBLE_DEVICES=
cd /home/ttuser/flx/flx3-cover/devsim_occ
echo "start $(date -u +%FT%TZ) sha=$(cat /home/ttuser/flx/flx3-cover/repo/.sha)"
/usr/bin/time -v timeout 7200 nice -n 10 /home/ttuser/bcx_e2e_venv/bin/python -m ttfluid.device.run_mesh case 3 --case /home/ttuser/flx/flx3-cover/hpc/occDrivAer_1.6M --arch bh --mesh 1,1 --runs 1 --layout rcb --wplace 3 --tabstream --lsched --sliced --fuse --cse 4 --gbatch 1 --hlate 1 --tsort 1 --l1 auto --lsplit 1 --span 3 --span-homes 1 --pseg 4 --dedup 2 --tdefer 1 --deadpass 1 --kfold 1 --gcache -1 --page 32 --nwin 2560 --order boxu --usolve auto --ucad 4 --uomega 1.0 --tsolve mr --reuse-gu 1 --amg --amg-kind matched --amg-stack --amg-shape auto --workers 8 --forces forceCoeffsAll --emuonly --devsim
echo "rc=$? end $(date -u +%FT%TZ)"
