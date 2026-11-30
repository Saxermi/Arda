"""Full-precision numerical validation cases for the Mandos audit."""
from decimal import Decimal, localcontext
from math import exp, prod
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

import numpy as np

from benchmarks.cpu_baseline import save_tensor
from test_arda import BIN


def backward_error(matrix, solution, rhs):
    """Infinity-norm backward error using exact conversions of binary64 inputs."""
    with localcontext() as context:
        context.prec = 64
        rows = [[Decimal.from_float(float(value)) for value in row] for row in matrix]
        x = [Decimal.from_float(float(value)) for value in solution]
        b = [Decimal.from_float(float(value)) for value in rhs]
        residual = max(abs(sum(a * v for a, v in zip(row, x)) - target)
                       for row, target in zip(rows, b))
        scale = max(sum(map(abs, row)) for row in rows) * max(map(abs, x)) + max(map(abs, b))
        return float(residual / scale)


class MandosReferences(unittest.TestCase):
    def run_problem(self, imports, source, inputs=None, outputs=None):
        with tempfile.TemporaryDirectory(prefix="arda-numerical-") as folder:
            root = Path(folder)
            for name, data in (inputs or {}).items():
                save_tensor(root / f"{name}.atn", np.asarray(data, dtype=np.float64))
            program = root / "check.arda"
            program.write_text("import tensor as t\n" + imports + "\n" + textwrap.dedent(source),
                               encoding="utf-8")
            run = subprocess.run([BIN, "--gc-stress", program], cwd=root, capture_output=True,
                                 text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            arrays = {}
            for name, shape in (outputs or {}).items():
                path = root / f"{name}.atn"
                self.assertEqual(path.stat().st_size, 128 + 8*prod(shape))
                with path.open("rb") as stream:
                    self.assertEqual(stream.read(8), b"ARDATEN1")
                values = np.fromfile(path, dtype="<f8", offset=128).reshape(shape)
                self.assertTrue(np.all(np.isfinite(values)), name)
                arrays[name] = values
            return arrays, run.stdout.splitlines()

    def test_lu_binary_backward_error_and_condition_scaled_solution(self):
        rng = np.random.default_rng(28101)
        n = 8
        random_matrix = rng.integers(-4, 5, (n, n)).astype(np.float64) + 40 * np.eye(n)
        hilbert = 1 / (np.arange(n)[:, None] + np.arange(n) + 1.0)
        for name, matrix in (("seeded", random_matrix), ("Hilbert", hilbert)):
            with self.subTest(case=name):
                rhs = rng.uniform(-1, 1, n)
                arrays, _ = self.run_problem("import numc as n\nimport linalg as la", """
                    let a = t.to_numc(t.mmap("a.atn"))
                    let b = t.to_numc(t.mmap("b.atn"))
                    t.save("solution.atn", la.solve(la.lu(a), b))
                """, {"a": matrix, "b": rhs}, {"solution": (n,)})
                actual = arrays["solution"]
                expected = np.linalg.solve(matrix, rhs)
                condition = np.linalg.cond(matrix, p=np.inf)
                eps = np.finfo(np.float64).eps
                error = backward_error(matrix, actual, rhs)
                self.assertLess(error, 16 * n * eps)
                forward = np.linalg.norm(actual - expected, np.inf) / np.linalg.norm(expected, np.inf)
                self.assertLess(forward, 8 * condition * eps)
                print(f"\nMandos LU {name}: cond∞={condition:.4g}, backward={error:.4g}, "
                      f"relative solution difference={forward:.4g}")

    def test_singular_factor_rejection_and_runtime_recovery(self):
        _, lines = self.run_problem("import numc as n\nimport linalg as la", """
            try:
                la.lu(n.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]]))
            catch problem:
                print(problem["message"])
            print(n.tolist(la.solve(la.lu(n.array([[2, 0], [0, 4]])), n.array([6, 20]))))
        """)
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("singular", lines[0])
        self.assertEqual(lines[1], "[3, 5]")

    def test_sparse_cg_reports_convergence_and_small_binary_residual(self):
        size = 24
        matrix = 4 * np.eye(size) - np.eye(size, k=-1) - np.eye(size, k=1)
        x = np.random.default_rng(28102).integers(-9, 10, size).astype(np.float64) / 8
        rhs = matrix @ x
        out, lines = self.run_problem("import solver as s\nimport sparse as sp", """
            let a = sp.tridiag(24, -1, 4, -1)
            let b = t.mmap("b.atn")
            let early = s.solve("cg", a, b, {"maxiter": 1, "tol": 1e-12})
            let solved = s.solve("cg", a, b, {"maxiter": 48, "tol": 1e-12})
            print(early["reason"], solved["reason"], solved["iterations"])
            t.save("early.atn", early["solution"])
            t.save("solved.atn", solved["solution"])
        """, {"b": rhs}, {"early": (size,), "solved": (size,)})
        stop, converged, count = lines[0].split()
        self.assertEqual((stop, converged), ("max_iterations", "converged"))
        self.assertGreater(int(count), 1)
        start = np.linalg.norm(matrix @ out["early"] - rhs) / np.linalg.norm(rhs)
        residual = np.linalg.norm(matrix @ out["solved"] - rhs) / np.linalg.norm(rhs)
        self.assertGreater(start, 1e-2)
        self.assertLess(residual, 1.05e-12)
        np.testing.assert_allclose(out["solved"], x, rtol=0, atol=4e-12)
        print(f"\nMandos CG: {count} iterations, residual {start:.4g} → {residual:.4g}")

    def test_ode_and_heat_orders_from_binary_output(self):
        out, _ = self.run_problem("import ode", """
            def rhs(time, state):
                return -state
            let values = []
            for steps in [8, 16, 32]:
                let y = ode.rk4(rhs, 0, 1, 1/steps, steps)
                push(values, y[steps])
            t.save("ode.atn", t.array(values, "float64"))
        """, outputs={"ode": (3,)})
        error = abs(out["ode"] - exp(-1))
        rk_order = np.log2(error[:-1] / error[1:])
        self.assertTrue(np.all((3.9 < rk_order) & (rk_order < 4.2)), rk_order)

        errors = []
        for count in (15, 31, 63):
            h = 1/(count + 1)
            mode = np.sin(np.pi*np.arange(1, count+1)*h)
            out, _ = self.run_problem("import pde\nimport numc as n", f"""
                let g = pde.grid([{count}], {h})
                let result = pde.heat(g, t.to_numc(t.mmap("initial.atn")), 0.4, 0.02, {0.25*h*h})
                t.save("heat.atn", result["solution"])
            """, {"initial": mode}, {"heat": (count,)})
            exact = mode * np.exp(-0.4 * np.pi**2 * 0.02)
            errors.append(np.linalg.norm(out["heat"] - exact) / np.linalg.norm(exact))
        heat_order = np.log2(np.array(errors[:-1]) / errors[1:])
        self.assertTrue(np.all((1.8 < heat_order) & (heat_order < 2.2)), heat_order)
        print(f"\nMandos order: RK4 {rk_order}, heat {heat_order}")

    def test_tensor_gradient_against_analytic_and_centered_difference(self):
        rng = np.random.default_rng(28103)
        x = rng.uniform(0.25, 0.8, 4)
        matrix = rng.uniform(-0.9, 0.9, (3, 4))
        out, _ = self.run_problem("import ad", """
            let x = ad.variable(t.mmap("x.atn") + 0.0)
            let state = t.matmul(t.mmap("a.atn") + 0.0, x)
            let objective = t.sum(t.exp(state) + state*state)
            ad.backward(objective)
            t.save("grad.atn", ad.grad(x))
        """, {"a": matrix, "x": x[:, None]}, {"grad": (4, 1)})
        actual = out["grad"][:, 0]
        state = matrix @ x
        analytic = matrix.T @ (np.exp(state) + 2*state)

        def loss(p):
            y = matrix @ p
            return np.sum(np.exp(y) + y*y)

        h = np.cbrt(np.finfo(np.float64).eps)
        finite = np.array([(loss(x + d*h) - loss(x - d*h)) / (2*h) for d in np.eye(x.size)])
        np.testing.assert_allclose(actual, analytic, rtol=8e-14, atol=1e-14)
        np.testing.assert_allclose(actual, finite, rtol=2e-9, atol=2e-10)
        print(f"\nMandos gradient: max finite-difference discrepancy "
              f"{np.max(abs(actual - finite)):.4g}")

    def test_float32_factor_improves_backward_error_with_refinement(self):
        rng = np.random.default_rng(28104)
        q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        a = (q * np.geomspace(1, 1e-3, 12)) @ q.T
        rhs = rng.normal(size=12)
        out, lines = self.run_problem("import solver as s", """
            let result = s.refine(t.to_numc(t.mmap("a.atn")), t.mmap("b.atn"), {"tol": 1e-13})
            print(result["reason"], result["factor_dtype"])
            t.save("refined.atn", result["solution"])
        """, {"a": a, "b": rhs}, {"refined": (12,)})
        self.assertEqual(lines, ["converged float32"])
        single = np.linalg.solve(a.astype(np.float32), rhs.astype(np.float32))
        start = backward_error(a, single, rhs)
        refined = backward_error(a, out["refined"], rhs)
        self.assertLess(refined, min(2e-14, start / 16))
        np.testing.assert_allclose(out["refined"], np.linalg.solve(a, rhs), rtol=3e-10, atol=3e-11)
        print(f"\nMandos refinement: binary backward error {start:.4g} → {refined:.4g}")

    def test_quantization_quality_for_zero_outlier_and_ragged_blocks(self):
        rng = np.random.default_rng(28105)
        weight = rng.uniform(-0.5, 0.5, (3, 35))
        weight[0, :32] = 0
        weight[1, 7] = 4
        x = rng.uniform(-1, 1, 35)
        outputs = {f"{fmt}.{label}": shape for fmt in ("q4", "q8")
                   for label, shape in (("weight", (3, 35)), ("product", (3,)))}
        out, _ = self.run_problem("import quant as q", """
            let w = t.mmap("w.atn")
            let x = t.mmap("x.atn")
            for fmt in ["q4", "q8"]:
                let packed = q.quantize(w, fmt)
                t.save(fmt + ".weight.atn", q.dequantize(packed))
                t.save(fmt + ".product.atn", q.gemv(packed, x))
        """, {"w": weight, "x": x}, outputs)
        rms = []
        for fmt, integer_limit in (("q4", 7), ("q8", 127)):
            rebuilt = out[f"{fmt}.weight"]
            error = abs(rebuilt - weight)
            for block in (slice(0, 32), slice(32, None)):
                max_weight = np.max(abs(weight[:, block]), axis=1, keepdims=True)
                bound = max_weight/(2*integer_limit) * (1 + 4 * np.finfo(np.float32).eps)
                self.assertTrue(np.all(error[:, block] <= bound))
            got = out[f"{fmt}.product"]
            np.testing.assert_allclose(got, rebuilt @ x, rtol=2e-14, atol=1e-14)
            self.assertTrue(np.all(abs(got - weight @ x) <= error @ abs(x) + 1e-13))
            rms.append(np.sqrt(np.mean(error*error)))
        self.assertLess(rms[1], rms[0] / 5)
        print(f"\nMandos quantization: Q4 RMSE={rms[0]:.4g}, Q8 RMSE={rms[1]:.4g}")
