"""Independent Float64 checks for Arda's neural-network operations."""

import ast
import unittest

import test_arda

try:
    import numpy as np
except ImportError:
    np = None


def array(values):
    values = np.asarray(values)
    kind = "int64" if values.dtype.kind == "i" else "float64"
    return f't.array({values.ravel().tolist()}, "{kind}", {list(values.shape)})'


@unittest.skipIf(np is None, "NumPy required")
class NeuralReferences(unittest.TestCase):
    run_code = test_arda.ArdaTests.run_code

    def test_cross_entropy_value_gradient_and_hessian_vector(self):
        x = np.array([[.2, -1., 3.], [10000., 9998., 9999.]])
        labels = np.array([0, 2])
        direction = np.array([[-.3, .4, .7], [1.8, -1.4, .9]])
        text = self.run_code(f"""
        import nn
        import ad
        import tensor as t
        let x = ad.variable({array(x)})
        let labels = {array(labels)}
        let loss = nn.cross_entropy(x,labels)
        print(ad.value(loss))
        print(t.tolist(ad.vjp(loss,x)))
        print(t.tolist(ad.hvp(loss,x,{array(direction)})))
        """, stress=True)
        loss, grad, hvp = map(ast.literal_eval, text.splitlines())
        shifted = x - x.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        p = e / e.sum(axis=1, keepdims=True)
        reference = -np.log(p[np.arange(2), labels]).mean()
        g = p - np.eye(3)[labels]
        expected_hvp = p * (direction - (p * direction).sum(axis=1, keepdims=True))
        np.testing.assert_allclose(loss, reference, atol=2e-14, rtol=0)
        np.testing.assert_allclose(grad, g / 2, atol=2e-14, rtol=0)
        np.testing.assert_allclose(hvp, expected_hvp / 2, atol=2e-14, rtol=0)

    def test_layer_norm_forward_and_gradient(self):
        x = np.array([[4.5, 4.51, 4.48], [-1.4, 2.01, -.3]])
        scale, bias = np.array([.4, 2.4, 1.1]), np.array([.1, -.2, .3])
        target = np.array([[.4, 1.1, 1.7], [-.1, 2., 1.5]])
        text = self.run_code(f"""
        import nn
        import ad
        import tensor as t
        let x = ad.variable({array(x)})
        let gamma = ad.variable({array(scale)})
        let beta = ad.variable({array(bias)})
        let result = nn.layer_norm(x,gamma,beta,0.0001)
        ad.backward(nn.mse(result,{array(target)}))
        print(t.tolist(ad.value(result)))
        print(t.tolist(ad.grad(x)))
        print(t.tolist(ad.grad(gamma)))
        print(t.tolist(ad.grad(beta)))
        """, stress=True)
        actual = list(map(ast.literal_eval, text.splitlines()))
        centered = x - x.mean(axis=1, keepdims=True)
        inv = 1/np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-4)
        normalized = centered * inv
        y = normalized*scale + bias
        g = 2*(y-target)/y.size
        w = g*scale
        dx = inv*(w - w.mean(axis=1, keepdims=True)
                  - normalized*(w*normalized).mean(axis=1, keepdims=True))
        for got, expected in zip(actual, (y, dx, (g*normalized).sum(axis=0), g.sum(axis=0))):
            np.testing.assert_allclose(got, expected, atol=3e-12, rtol=5e-13)

    def test_convolution_with_strided_view_against_direct_reference(self):
        rng = np.random.default_rng(2600)
        x = rng.uniform(-.5, .5, (1, 4, 3, 2))
        w = rng.uniform(-.5, .5, (2, 3, 2, 3))
        bias = rng.uniform(-.2, .2, 3)

        def run(operation):
            text = self.run_code(f"""
        import nn
        import ad
        import tensor as t
        let x = ad.variable({array(x)})
        let w = ad.variable({array(w)})
        let b = ad.variable({array(bias)})
        let y = {operation}
        ad.backward(nn.mse(y,ad.value(y)*0+0.7))
        print(t.tolist(ad.value(y)))
        print(t.tolist(ad.grad(x)))
        print(t.tolist(ad.grad(w)))
        print(t.tolist(ad.grad(b)))
        """, stress=True)
            return list(map(ast.literal_eval, text.splitlines()))

        def direct(a, b, c):
            padded = np.pad(a.transpose(0, 2, 1, 3), ((0, 0), (1, 1), (1, 1), (0, 0)))
            out = np.empty((1, 2, 2, 3))
            for row in range(2):
                for col in range(2):
                    patch = padded[:, row*2:row*2+2, col*2:col*2+3, :]
                    out[:, row, col, :] = np.sum(
                        patch[..., None]*b, axis=(1, 2, 3)) + c
            return out

        expected_output = direct(x, w, bias)
        params = [x, w, bias]
        expected_gradients = []
        for param in params:
            grad = np.empty_like(param)
            for index in np.ndindex(param.shape):
                original = param[index]
                h = 1e-5
                param[index] = original + h
                plus = np.mean((direct(*params)-.7)**2)
                param[index] = original - h
                minus = np.mean((direct(*params)-.7)**2)
                param[index] = original
                grad[index] = (plus-minus)/(2*h)
            expected_gradients.append(grad)
        for operation in ("nn.conv2d(t.permute(x,[0,2,1,3]),w,b,2,1)",
                          "nn.conv2d_tiled(t.permute(x,[0,2,1,3]),w,b,2,1,3)"):
            with self.subTest(operation=operation):
                results = run(operation)
                np.testing.assert_allclose(results[0], expected_output, atol=1e-14, rtol=0)
                for got, expected in zip(results[1:], expected_gradients):
                    np.testing.assert_allclose(got, expected, atol=1.5e-10, rtol=0)

    def test_adamw_against_numpy_three_steps(self):
        p = np.array([[.8, -1.5], [2.3, -.2]])
        g = np.array([[.2, -.3], [0., 1.1]])
        output = self.run_code(f"""
        import nn
        import tensor as t
        let p = [{array(p)}]
        let g = [{array(g)}]
        let s = nil
        for step in range(3):
            let result = nn.adamw(p,g,s,{{"lr":0.015,"beta1":0.6,"beta2":0.87,
                                           "epsilon":0.0001,"weight_decay":0.05}})
            p = result["parameters"]
            s = result["state"]
        print(t.tolist(p[0]))
        print(t.tolist(s["first_moment"][0]))
        print(t.tolist(s["second_moment"][0]))
        """, stress=True)
        actual = list(map(ast.literal_eval, output.splitlines()))
        m, v = np.zeros_like(p), np.zeros_like(p)
        for step in range(1, 4):
            m = .6*m + .4*g
            v = .87*v + .13*g*g
            p = p*(1-.015*.05) - .015*(m/(1-.6**step))/(np.sqrt(v/(1-.87**step)) + 1e-4)
        np.testing.assert_allclose(actual, [p, m, v], atol=2e-14, rtol=0)

    def test_scaled_dot_product_attention_and_vjp(self):
        rng = np.random.default_rng(2605)
        q, k, v, seed = [rng.normal(size=s) for s in ((3, 4), (5, 4), (5, 2), (3, 2))]
        text = self.run_code(f"""
        import ad
        import nn
        import tensor as t
        let q = ad.variable({array(q)})
        let k = ad.variable({array(k)})
        let v = ad.variable({array(v)})
        let y = nn.attention(q,k,v)
        ad.backward(t.sum(y*{array(seed)}))
        print(t.tolist(ad.value(y)))
        print(t.tolist(ad.grad(q)))
        print(t.tolist(ad.grad(k)))
        print(t.tolist(ad.grad(v)))
        """, stress=True)
        scores = q @ k.T / 2
        exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        p = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        dp = seed @ v.T
        ds = p * (dp - (p*dp).sum(axis=1, keepdims=True))
        expected = [p @ v, ds @ k / 2, ds.T @ q / 2, p.T @ seed]
        for got, want in zip(map(ast.literal_eval, text.splitlines()), expected):
            np.testing.assert_allclose(got, want, atol=2e-14, rtol=1e-13)
