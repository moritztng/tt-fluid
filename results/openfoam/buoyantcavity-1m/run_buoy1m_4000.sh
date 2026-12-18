#!/bin/bash
# OpenFOAM v2412 fp64 buoyantCavity 1M, stock fvSolution (residualControl kept), endTime raised 1000 -> 4000, 4 MPI ranks.
# Post-hoc check (after the 1000-it field grade failed its pre-registered bar): do device and OpenFOAM converge to the same state?
docker run --rm --cpus 4 --memory 10g --user "$(id -u):$(id -g)" -v /home/moritz/flx/flx3-cover/ref/buoy1m_ship4000:/work \
  --entrypoint /bin/bash opencfd/openfoam-default:2412 -c '
source /usr/lib/openfoam/openfoam2412/etc/bashrc; export HOME=/tmp OMPI_MCA_rmaps_base_oversubscribe=1; cd /work
decomposePar -force > log.decomposePar 2>&1 || exit 2
t0=$(date +%s); mpirun -np 4 buoyantSimpleFoam -parallel > log.buoyantSimpleFoam 2>&1; rc=$?; t1=$(date +%s)
reconstructPar > log.reconstructPar 2>&1; rm -rf processor*; echo "DONE rc=$rc wall=$((t1-t0))s" | tee -a log.done'
