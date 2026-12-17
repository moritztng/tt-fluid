#!/bin/bash
# OpenFOAM v2412 fp64 buoyantCavity 1M: continue OpenFOAM's own converged state (stock run, residualControl met at 2563)
# with residualControl 10x tighter (p_rgh/U/h 1e-5, k/omega 1e-4), stock linear tolerances, up to 2000 more it, 4 ranks.
# Distance(ref/buoy1m_ship4000/2563, this run's final field) = OpenFOAM's own convergence-criterion uncertainty, used as
# the pre-registered bar for grading tt-fluid's converged state (fixed 2026-12-17 14:45Z, before the device run).
docker run --rm --cpus 4 --memory 10g --user "$(id -u):$(id -g)" -v /home/moritz/flx/flx3-cover/ref/buoy1m_conv10x:/work \
  --entrypoint /bin/bash opencfd/openfoam-default:2412 -c '
source /usr/lib/openfoam/openfoam2412/etc/bashrc; export HOME=/tmp OMPI_MCA_rmaps_base_oversubscribe=1; cd /work
decomposePar -force -latestTime > log.decomposePar 2>&1 || exit 2
t0=$(date +%s); mpirun -np 4 buoyantSimpleFoam -parallel > log.buoyantSimpleFoam 2>&1; rc=$?; t1=$(date +%s)
reconstructPar > log.reconstructPar 2>&1; rm -rf processor*; echo "DONE rc=$rc wall=$((t1-t0))s" | tee -a log.done'
