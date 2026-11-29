"""Independent whole-prefix NumPy reference for an original Llama fixture."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from test_llm import FF, HEADS, KV_HEADS, LAYERS, fixture, run


def reference(tensors, tokens):
    weights = {k: np.array(v).reshape(shape) for k, (shape, v) in tensors.items()}
    x = weights["token_embd.weight"][tokens].copy()
    dim = x.shape[1]
    head = dim//HEADS
    theta = np.arange(len(x))[:, None, None] / 10000**(np.arange(0, head, 2)/head)

    def rope(q, n):
        q = q.reshape(len(x), n, head).copy()
        a, b = q[..., ::2].copy(), q[..., 1::2].copy()
        q[..., ::2] = a*np.cos(theta)-b*np.sin(theta)
        q[..., 1::2] = a*np.sin(theta)+b*np.cos(theta)
        return q

    def norm(a, w):
        return a * w / np.sqrt(np.mean(a*a, axis=-1, keepdims=True)+np.float32(1e-5))

    for layer in range(LAYERS):
        def w(key):
            return weights[f"blk.{layer}.{key}.weight"]

        normalized = norm(x, w("attn_norm"))
        q = rope(normalized@w("attn_q").T, HEADS)
        k = rope(normalized@w("attn_k").T, KV_HEADS).astype(np.float32)
        v = (normalized@w("attn_v").T).reshape(len(x), KV_HEADS, head).astype(np.float32)
        scores = np.einsum("thd,shd->hts", q, np.repeat(k, HEADS//KV_HEADS, axis=1))/np.sqrt(head)
        scores[:, np.triu_indices(len(x), 1)[0], np.triu_indices(len(x), 1)[1]] = -np.inf
        weights_at = np.exp(scores-scores.max(axis=-1, keepdims=True))
        weights_at /= weights_at.sum(axis=-1, keepdims=True)
        attended = np.einsum("hts,shd->thd", weights_at, np.repeat(v, HEADS//KV_HEADS, axis=1))
        x += attended.reshape(len(x), dim)@w("attn_output").T
        normalized = norm(x, w("ffn_norm"))
        gate = normalized@w("ffn_gate").T
        inter = gate/(1+np.exp(-gate)) * (normalized@w("ffn_up").T)
        assert inter.shape == (len(x), FF)
        x += inter@w("ffn_down").T
    return norm(x, weights["output_norm.weight"])@weights["token_embd.weight"].T


class LlmReferences(unittest.TestCase):
    def test_q6_k_group_scales_against_dequantized_reference(self):
        ids = [1, 7, 4, 3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = fixture(root/"model.gguf", q6=True)
            expected = reference(tensors, ids)
            result = run(root, f"""
                import llm
                import tensor as t
                let m = llm.open("model.gguf",{{"weights":"stream","context":8,"io_bytes":2048}})
                t.save("q6.atn",llm.prefill(m,{ids}))
                llm.close(m)
                """)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = np.fromfile(root/"q6.atn", dtype="<f8", offset=128)
            np.testing.assert_allclose(data, expected[-1], atol=5e-7, rtol=2e-7)

    def test_prefill_decode_and_weight_modes_across_a_causal_tile(self):
        ids = [1] + [4 + i % 5 for i in range(39)]
        for quant in (False, True):
            with self.subTest(quant=quant), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                tensors = fixture(root/"model.gguf", quant=quant)
                expected = reference(tensors, ids)
                script = f"""
                    import llm
                    import tensor as t
                    let tokens = {ids[:-2]}
                    for mode in ["resident","mapped","stream"]:
                        let ctx = llm.open("model.gguf",{{"weights":mode,"context":40,
                                                           "batch_tokens":7,"io_bytes":256,
                                                           "cache_bytes":512}})
                        t.save(mode+"-a.atn",llm.prefill(ctx,tokens))
                        t.save(mode+"-b.atn",llm.step(ctx,{ids[-2]}))
                        t.save(mode+"-c.atn",llm.step(ctx,{ids[-1]}))
                        llm.close(ctx)
                    let single = llm.open("model.gguf",{{"context":40,"batch_tokens":1}})
                    t.save("single.atn",llm.prefill(single,{ids}))
                    """
                result = run(root, script)
                self.assertEqual(result.returncode, 0, result.stderr)
                for mode in ("resident", "mapped", "stream"):
                    for suffix, expect in zip("abc", expected[-3:]):
                        data = np.fromfile(root/f"{mode}-{suffix}.atn", dtype="<f8", offset=128)
                        np.testing.assert_allclose(data, expect, atol=2e-7, rtol=2e-7)
                np.testing.assert_array_equal(
                    np.fromfile(root/"single.atn", dtype="<f8", offset=128),
                    np.fromfile(root/"mapped-c.atn", dtype="<f8", offset=128))
