"""Single-rank PETSc CSR benchmark for the manufactured Arda Poisson fixture."""
import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from petsc4py import PETSc


def matrix(n):
    size = n**3
    offsets = np.empty(size + 1, dtype=PETSc.IntType)
    indices = []
    data = []
    for row in range(size):
        x, remainder = divmod(row, n * n)
        y, z = divmod(remainder, n)
        offsets[row] = len(indices)
        entries = [(row, 6.0)]
        for index, stride in ((x, n * n), (y, n), (z, 1)):
            if index > 0:
                entries.append((row - stride, -1.0))
            if index + 1 < n:
                entries.append((row + stride, -1.0))
        for col, value in sorted(entries):
            indices.append(col)
            data.append(value)
    offsets[-1] = len(indices)
    return PETSc.Mat().createAIJ(
        size=(size, size), csr=(offsets, np.array(indices, dtype=PETSc.IntType),
                                np.array(data, dtype=PETSc.ScalarType)), comm=PETSc.COMM_SELF)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int)
    parser.add_argument("tolerance", type=float)
    args = parser.parse_args()
    if not 2 <= args.size <= 64 or not isfinite(args.tolerance) or not 0 < args.tolerance < 1:
        parser.error("size must be 2..64 and tolerance must be in (0, 1)")
    size = args.size**3
    path = Path("rhs.atn")
    if path.stat().st_size != 128 + 8 * size:
        raise ValueError("unexpected RHS tensor file size")
    with path.open("rb") as stream:
        if stream.read(11) != b"ARDATEN1\x08\x01\x01":
            raise ValueError("expected a rank-one Float64 Arda tensor")
    rhs = np.fromfile(path, dtype="<f8", offset=128)
    if PETSc.ScalarType != np.float64:
        raise RuntimeError("a real binary64 PETSc build is required")
    a = matrix(args.size)
    b = PETSc.Vec().createWithArray(rhs, comm=PETSc.COMM_SELF)
    x = a.createVecRight()
    solver = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    solver.setOperators(a)
    solver.setType("cg")
    solver.getPC().setType("none")
    solver.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
    solver.setTolerances(rtol=args.tolerance, atol=0.0, max_it=1000)
    solver.setUp()
    start = perf_counter()
    solver.solve(b, x)
    seconds = perf_counter() - start
    if solver.getConvergedReason() <= 0:
        raise RuntimeError(f"PETSc CG did not converge ({solver.getConvergedReason()})")
    x.getArray(readonly=True).astype("<f8", copy=False).tofile("petsc-solution.f64")
    print(PETSc.Sys.getVersion(), solver.getIterationNumber(), seconds)


if __name__ == "__main__":
    main()
