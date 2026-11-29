"""Independent LoRA, factored optimizer and Scientific ML references."""

import ast
import math
import unittest

from reference_nn import array, np
import test_arda


@unittest.skipIf(np is None, "NumPy required")
class SciMLReferences(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_lora_gradients_frozen_and_checkpointed(self):
        rng = np.random.default_rng(2603)
        x, w, a, b, bias, seed = [rng.normal(size=s) for s in
                                    [(4, 5), (5, 3), (5, 2), (2, 3), (3,), (4, 3)]]
        text = self.run_code(f"""
        import ad
        import nn
        import tensor as t
        let x = ad.variable({array(x)})
        let w = ad.variable({array(w)})
        let a = ad.variable({array(a)})
        let b = ad.variable({array(b)})
        let bias = ad.variable({array(bias)})
        let plan = ad.offload_plan(".",1024,3)
        let out = nn.lora_linear(x,w,a,b,3,bias,plan)
        ad.backward(t.sum(out*{array(seed)}))
        print(t.tolist(ad.value(out)))
        print(t.tolist(ad.grad(x)))
        print(t.tolist(ad.grad(a)))
        print(t.tolist(ad.grad(b)))
        print(ad.grad(w)==nil,ad.grad(bias)==nil)
        print(ad.offload_stats(plan)["files_written"])
        """, stress=True)
        result = text.splitlines()
        expected = [x @ (w + 1.5*a @ b) + bias, seed @ (w + 1.5*a @ b).T,
                    1.5 * x.T @ seed @ b.T, 1.5 * (x @ a).T @ seed]
        for got, want in zip(result[:4], expected):
            np.testing.assert_allclose(ast.literal_eval(got), want, rtol=1e-12, atol=5e-13)
        self.assertEqual(result[4:], ["nae nae", "1"])

    def test_quantized_adapter_input_vjp_and_jvp_with_partial_blocks(self):
        rng = np.random.default_rng(2604)
        w, x, a, b, direction, seed = [rng.uniform(-.3, .3, s) for s in
                                       [(3, 35), (35, 4), (35, 2), (2, 3), (4, 35), (4, 3)]]
        result = self.run_code(f"""
        import ad
        import nn
        import quant as q
        import tensor as t
        for precision in ["q4","q8"]:
            let packed = q.quantize({array(w)},precision)
            let x = ad.variable(t.permute({array(x)},[1,0]))
            let y = nn.qlora_linear(x,packed,{array(a)},{array(b)},3)
            print(t.tolist(q.dequantize(packed)))
            print(t.tolist(ad.value(y)))
            print(t.tolist(ad.vjp(y,x,{array(seed)})))
            print(t.tolist(ad.jvp(y,x,{array(direction)})))
            print(t.tolist(ad.hvp(t.sum(y*y)/2,x,{array(direction)})))
        """, stress=True)
        lines = list(map(ast.literal_eval, result.splitlines()))
        self.assertEqual(len(lines), 10)
        for i in (0, 5):
            matrix = np.asarray(lines[i]).T + 1.5*a @ b
            expected = [x.T @ matrix, seed @ matrix.T, direction @ matrix,
                        (direction @ matrix) @ matrix.T]
            for got, want in zip(lines[i+1:i+5], expected):
                np.testing.assert_allclose(got, want, rtol=2e-12, atol=5e-13)

    def test_adafactor_multiple_steps_against_numpy(self):
        rng = np.random.default_rng(33)
        initial = rng.normal(size=(3, 5))
        grads = [rng.normal(size=initial.shape) for _ in range(4)]
        grad_literal = ",".join(map(array, grads))
        text = self.run_code(f"""
        import nn
        import tensor as t
        let p = {array(initial)}
        let state = nil
        for g in [{grad_literal}]:
            let next = nn.adafactor(p,g,state,0.02)
            p = next["parameter"]
            state = next["state"]
            print(t.tolist(p))
        print(t.tolist(state["row"]))
        print(t.tolist(state["column"]))
        """, stress=True)
        values = list(map(ast.literal_eval, text.splitlines()))
        parameter = initial.copy()
        row, col = 0, 0
        for step, grad in enumerate(grads, 1):
            weight = step**-.8
            square = grad**2 + 1e-30
            row = (1-weight)*row + weight*square.mean(axis=1)
            col = (1-weight)*col + weight*square.mean(axis=0)
            update = grad / np.sqrt(row[:, None]*col[None, :]/row.mean())
            parameter -= .02 * update / max(1, np.sqrt(np.mean(update**2)))
            np.testing.assert_allclose(values[step-1], parameter, atol=2e-14, rtol=1e-13)
        np.testing.assert_allclose(values[-2], row, atol=2e-14, rtol=1e-13)
        np.testing.assert_allclose(values[-1], col, atol=2e-14, rtol=1e-13)

    def test_terminal_objective_against_scalar_solution_and_finite_difference(self):
        text = self.run_code("""
        import sim
        def rhs(t,y,k):
            return -k*y
        def terminal(y):
            let r = y-0.7
            return [r*r/2,r]
        let model = sim.rk4(rhs)
        let config = {"checkpoint_stride":7}
        let answer = sim.terminal_objective(model,0,1.3,0.8,0.6,0.005,terminal,config)
        def loss(k):
            return terminal(sim.solve(model,0,1.3,k,0.6,0.005)["solution"])[0]
        print(answer["value"],answer["initial_gradient"],answer["parameter_gradient"])
        print((loss(0.800001)-loss(0.799999))/0.000002)
        """, stress=True)
        loss, dx, dk, fd = map(float, text.split())
        ratio = math.exp(-.8*.6)
        terminal = 1.3*ratio
        residual = terminal-.7
        np.testing.assert_allclose([loss, dx, dk], [residual**2/2, ratio*residual,
                                                  -.6*terminal*residual], atol=2e-12, rtol=1e-10)
        self.assertAlmostEqual(dk, fd, delta=4e-10)

    def test_poisson_trial_against_spatial_and_parameter_differences(self):
        x = np.array([[.11], [.30], [.76], [.91]])
        w, b, out = np.array([[.8, -1.4]]), np.array([.2, .7]), np.array([[.45], [1.1]])
        text = self.run_code(f"""
        import ad
        import sciml
        import tensor as t
        let w = ad.variable({array(w)})
        let y = sciml.poisson_trial({array(x)},w,{array(b)},{array(out)})
        let f = y["forcing"]
        print(t.tolist(ad.value(y["value"])))
        print(t.tolist(ad.value(f)))
        print(t.tolist(ad.vjp(t.sum(f),w)))
        """, stress=True)
        value, forcing, gradient = map(ast.literal_eval, text.splitlines())

        def trial(coords, weights):
            return coords*(1-coords) * (np.tanh(coords @ weights + b) @ out)

        def analytic(weights):
            h = np.tanh(x @ weights + b)
            dx = (1-h*h)*weights
            dxx = -2*h*dx*weights
            return 2*h @ out - 2*(1-2*x)*(dx @ out) - x*(1-x)*(dxx @ out)

        dx = 1e-4
        central = (2*trial(x,w)-trial(x+dx,w)-trial(x-dx,w))/dx**2
        np.testing.assert_allclose(value, trial(x,w), atol=2e-14, rtol=1e-13)
        np.testing.assert_allclose(forcing, central, atol=1e-7, rtol=2e-7)
        expected_gradient = []
        for direction in np.eye(2):
            expected_gradient.append((analytic(w+1e-6*direction)-analytic(w-1e-6*direction)).sum()/2e-6)
        np.testing.assert_allclose(gradient, [expected_gradient], atol=1e-9, rtol=1e-9)

    def test_spectral_modes_against_discrete_heat_solver(self):
        points = 11
        eigenvalues = 4*(points+1)**2*np.sin(np.pi*np.arange(1, 4)/(2*(points+1)))**2
        damping = (1-.15/1024*eigenvalues)**16
        text = self.run_code(f"""
        import pde
        import numc as n
        import sciml
        import tensor as t
        let b = sciml.sine_basis({points},3)
        let coeff = t.array([1, 0.35, -0.7],"float64",[1,3])
        let input = t.matmul(coeff,t.permute(b,[1,0]))
        let direct = pde.heat(pde.grid([{points}],1.0/({points}+1),"dirichlet"),
                             t.to_numc(t.reshape(input,[{points}])),0.15,0.015625,0.0009765625)
        print(t.tolist(t.matmul(t.permute(b,[1,0]),b)))
        print(t.tolist(sciml.spectral_operator(input,b,{array(np.diag(damping))})))
        print(n.tolist(direct["solution"]))
        """, stress=True)
        gram, prediction, numerical = map(ast.literal_eval, text.splitlines())
        np.testing.assert_allclose(gram, np.eye(3), atol=2e-14, rtol=0)
        np.testing.assert_allclose(prediction[0], numerical, atol=2e-14, rtol=0)

    def test_fourier_convolution_against_numpy_fft_and_directional_derivatives(self):
        rng = np.random.default_rng(26045)
        for points in (9, 12):
            with self.subTest(points=points):
                x = rng.normal(size=(2, points, 2))
                w = rng.normal(size=(4, 2, 3))
                v = rng.normal(size=w.shape)
                seed = rng.normal(size=(2, points, 3))
                text = self.run_code(f"""
                import ad
                import sciml
                import tensor as t
                let x = ad.variable(t.permute({array(x.transpose(0,2,1))},[0,2,1]))
                let real = ad.variable({array(w)})
                let imag = ad.variable({array(v)})
                let basis = sciml.fourier_basis({points},4)
                let y = sciml.fourier_convolution(x,basis,real,imag)
                ad.backward(t.sum(y*{array(seed)}))
                print(t.tolist(ad.value(y)))
                print(t.tolist(ad.grad(x)))
                print(t.tolist(ad.grad(real)))
                print(t.tolist(ad.grad(imag)))
                """, stress=True)
                out, *grads = map(ast.literal_eval, text.splitlines())

                def fft_convolution(field, real, imag):
                    freq = np.fft.rfft(field, axis=1)
                    output = np.zeros((2, freq.shape[1], 3), dtype=complex)
                    output[:, :4] = np.einsum("bki,kio->bko", freq[:, :4], real + 1j*imag)
                    return np.fft.irfft(output, n=points, axis=1)

                np.testing.assert_allclose(out, fft_convolution(x, w, v), atol=1e-13, rtol=1e-13)
                args = [x, w, v]
                for i, grad in enumerate(grads):
                    dx = rng.normal(size=args[i].shape)
                    eps = 1e-5
                    upper, lower = args.copy(), args.copy()
                    upper[i], lower[i] = args[i] + eps*dx, args[i] - eps*dx
                    difference = (fft_convolution(*upper) - fft_convolution(*lower))/(2*eps)
                    self.assertAlmostEqual(np.sum(grad*dx), np.sum(seed*difference), delta=1e-8)
                np.testing.assert_array_equal(grads[2][0], np.zeros((2, 3)))
