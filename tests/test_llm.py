"""A tiny original GGUF fixture for the native CPU Llama path."""

from pathlib import Path
import random
import struct
import subprocess
import tempfile
import textwrap
import unittest

import test_arda


DIM = 32
HEADS = 2
KV_HEADS = 1
FF = 64
LAYERS = 2
CONTEXT = 64
VOCAB = ("<unk>", "<s>", "</s>", "▁", "a", "b", "ab", "▁a", "▁ab", "<0xCE>", "<0xBB>")
SCORES = (0, 0, 0, -2, -2, -2, 1, 0, 2, 0, 0)
KINDS = (2, 3, 3, 1, 1, 1, 1, 1, 1, 6, 6)


def gguf_string(text):
    value = text.encode("utf-8")
    return struct.pack("<Q", len(value)) + value


def align(data):
    return data + bytes(-len(data) % 32)


def fixture(path, *, quant=False, q6=False, architecture="llama"):
    rng = random.Random(262)
    tensors = {}
    dim = 256 if q6 else DIM

    def add(name, shape, norm=False):
        count = 1
        for d in shape:
            count *= d
        values = [rng.uniform(.85, 1.1) if norm else rng.uniform(-.25, .25) for _ in range(count)]
        if q6 and name == "token_embd.weight":
            encoding, data, decoded = 14, bytearray(), []
            for start in range(0, count, 256):
                low, high = bytearray(128), bytearray(64)
                scales = [i-8 if i != 8 else 1 for i in range(16)]
                for i, v in enumerate(values[start:start + 256]):
                    scale = scales[i//16] / 1024
                    quantized = max(-32, min(31, round(v / scale)))
                    part, sub = divmod(i, 128)
                    group, lane = divmod(sub, 32)
                    code = quantized+32
                    low[part*64 + (group % 2)*32 + lane] |= (code % 16) << (4*(group//2))
                    high[part*32 + lane] |= (code//16) << (2*group)
                    decoded.append(scale * quantized)
                data += low + high + struct.pack("<16be", *scales, 1/1024)
            values = decoded
        elif quant and len(shape) == 2:
            encoding = 2 if len(tensors) % 2 == 0 else 8
            data, decoded = bytearray(), []
            for start in range(0, count, 32):
                scale = .03125 if encoding == 2 else .00390625
                codes = [round(v / scale) for v in values[start:start + 32]]
                if encoding == 2:
                    codes = [max(-8, min(7, n)) for n in codes]
                    payload = bytes((a+8) | ((b+8) << 4) for a, b in zip(codes[:16], codes[16:]))
                else:
                    payload = struct.pack("<32b", *codes)
                data += struct.pack("<e", scale) + payload
                decoded.extend(scale * code for code in codes)
            values = decoded
        else:
            encoding = 0
            data = struct.pack(f"<{count}f", *values)
            values = struct.unpack(f"<{count}f", data)
        tensors[name] = (shape, encoding, data, values)

    add("token_embd.weight", (len(VOCAB), dim))
    add("output_norm.weight", (dim,), True)
    # Exercise tied output weights.
    for i in range(LAYERS):
        prefix = f"blk.{i}."
        for name, shape in (("attn_norm", (dim,)), ("attn_q", (dim, dim)),
                            ("attn_k", (dim//2, dim)), ("attn_v", (dim//2, dim)),
                            ("attn_output", (dim, dim)), ("ffn_norm", (dim,)),
                            ("ffn_gate", (FF, dim)), ("ffn_up", (FF, dim)),
                            ("ffn_down", (dim, FF))):
            add(prefix+name+".weight", shape, len(shape) == 1)

    def string(key, value):
        return gguf_string(key) + struct.pack("<I", 8) + gguf_string(value)

    def scalar(key, kind, value):
        return gguf_string(key) + struct.pack("<I", kind) + value

    def array(key, kind, values, pack):
        return scalar(key, 9, struct.pack("<IQ", kind, len(values))
                      + b"".join(pack(value) for value in values))

    keys = [string("general.architecture", architecture), string("tokenizer.ggml.model", "llama"),
            array("tokenizer.ggml.tokens", 8, VOCAB, gguf_string),
            array("tokenizer.ggml.scores", 6, SCORES, lambda x: struct.pack("<f", x)),
            array("tokenizer.ggml.token_type", 5, KINDS, lambda x: struct.pack("<i", x)),
            scalar("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5))]
    for name, value in (("context_length", CONTEXT), ("embedding_length", dim),
                        ("attention.head_count", HEADS), ("attention.head_count_kv", KV_HEADS),
                        ("feed_forward_length", FF), ("block_count", LAYERS),
                        ("rope.dimension_count", dim//HEADS)):
        keys.append(scalar("llama."+name, 4, struct.pack("<I", value)))

    index, payload = bytearray(), bytearray()
    for name, (shape, encoding, data, _) in tensors.items():
        index += gguf_string(name) + struct.pack("<I", len(shape))
        index += struct.pack(f"<{len(shape)}Q", *shape[::-1])
        index += struct.pack("<IQ", encoding, len(payload))
        payload += align(data)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(keys))
    path.write_bytes(align(header + b"".join(keys) + index) + payload)
    return {name: (shape, values) for name, (shape, _, _, values) in tensors.items()}


def run(root, source, flags=()):
    main = root/"run.arda"
    main.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
    return subprocess.run([test_arda.BIN, "--gc-stress", *flags, main], cwd=root,
                          capture_output=True, text=True, timeout=30)


class LlmTests(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        fixture(self.root/"model.gguf")

    def check(self, source, expected):
        output = run(self.root, source)
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(output.stdout.strip(), expected)

    def test_tokenizer_round_trip_and_sampling(self):
        self.check("""
            import llm
            import tensor as t
            let s = llm.open("model.gguf")
            let ids = llm.encode(s,"ab λ")
            print(ids,llm.decode(s,ids),llm.encode(s,"",false))
            print("["+llm.decode(s,llm.encode(s,"  ab"))+"]")
            let logits = t.array([0,1,1],"float64")
            print(llm.sample(logits),llm.sample(logits,1,17)==llm.sample(logits,1,17))
            llm.close(s)
            """, "[1, 8, 3, 9, 10] ab λ []\n[  ab]\n1 nae")

    def test_context_admission_release_and_rollback(self):
        self.check("""
            import llm
            import compute as c
            try:
                llm.open("model.gguf",{"context":6,"kv_bytes":1})
            catch err:
                print(err["code"])
            let s = llm.open("model.gguf",{"context":3})
            let one = llm.step(s,1)
            try:
                llm.prefill(s,[4,99])
            catch err:
                print(err["code"],llm.stats(s)["position"])
            try:
                llm.prefill(s,[4,4,4])
            catch err:
                print(err["code"],llm.stats(s)["position"])
            llm.reset(s)
            print(llm.stats(s)["position"])
            llm.close(s)
            print(c.memory_stats()["mapped_bytes"])
            try:
                llm.step(s,1)
            catch err:
                print(err["code"])
            """, "memory_budget\ntokenizer 1\ncontext 1\n0\n0\ntype")

    def test_streaming_budget_and_immutable_files(self):
        self.check("""
            import llm
            try:
                llm.open("model.gguf",{"weights":"stream","io_bytes":8})
            catch err:
                print(err["code"])
            let s = llm.open("model.gguf",{"weights":"stream","io_bytes":256,"cache_bytes":512})
            let y = llm.prefill(s,[1,8,4])
            let z = llm.step(s,5)
            let usage = llm.stats(s)
            print(usage["mapped_bytes"],usage["cache_used_bytes"] <= 512,
                  usage["pread_bytes"] > 0,usage["cache_hits"] > 0)
            write_text("model.gguf","changed")
            try:
                llm.step(s,1)
            catch err:
                print(err["code"])
            """, "memory_budget\n0 nae nae nae\nmutation")

    def test_reject_architecture_and_embedded_file_policy(self):
        fixture(self.root/"other.gguf", architecture="other")
        self.check("""
            import llm
            try:
                llm.open("other.gguf")
            catch err:
                print(err["code"])
            """, "encoding")
        result = run(self.root, 'import llm\nllm.open("model.gguf")\n', ("--no-file-io",))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("file access", result.stderr)
