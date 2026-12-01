/*  Cell 6 fallback: GAMG with twoStageSymGaussSeidel smoother (in case Richardson stalls on the anisotropy-93
    conicalDiffuser 3M mesh under pimpleFoam deltaT=1e-5). Same tolerances and PIMPLE loop as fvSolution.spuma.cd3m_les. */
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }

solvers
{
    p
    {
        solver                GAMG;
        smoother              twoStageSymGaussSeidel;
        tolerance             1e-05;
        relTol                0.05;
        maxIter               500;
        nCellsInCoarsestLevel 20000;
        interpolateCorrection no;
        nPreSweeps            0;
        nPostSweeps           1;
        coarsestLevelCorr { solver PCG; preconditioner aDIC; tolerance 0; relTol 0.01; maxIter 15; }
    }
    pFinal
    {
        $p;
        relTol                0;
    }
    U
    {
        solver                smoothSolver;
        smoother              twoStageSymGaussSeidel;
        tolerance             1e-05;
        relTol                0.1;
        maxIter               100;
    }
    UFinal
    {
        $U;
        relTol                0;
    }
}

PIMPLE
{
    nOuterCorrectors         1;
    nCorrectors              2;
    nNonOrthogonalCorrectors 0;
}
