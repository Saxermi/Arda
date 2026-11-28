"""Model imports validate lengths, encodings, offsets and metadata before loading."""
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path
import unittest

import test_arda


def safe(header, data=b""):
    if not isinstance(header, bytes):
        header = json.dumps(header, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + data


def spec(dtype, shape, start, end):
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def gg_string(text):
    if isinstance(text, str):
        text = text.encode()
    return struct.pack("<Q", len(text)) + text


def gg_value(key, type_code, payload):
    return gg_string(key) + struct.pack("<I", type_code) + payload


def gguf(tensors, payload=b"", metadata=(), *, alignment=32, version=3):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(metadata)))
    for value in metadata:
        header.extend(value)
    for name, shape, encoding, offset in tensors:
        header.extend(gg_string(name))
        header.extend(struct.pack("<I", len(shape)))
        for extent in shape:
            header.extend(struct.pack("<Q", extent))
        header.extend(struct.pack("<IQ", encoding, offset))
    header.extend(b"\0" * (-len(header) % alignment))
    return header + payload


class ModelHarness(unittest.TestCase):
    def invoke(self, root, program, flags=()):
        script = root / "model.arda"
        script.write_text(program, encoding="utf-8")
        result = subprocess.run([test_arda.BIN, "--gc-stress", *flags, script],
                                cwd=root, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def assert_rejections(self, fixtures):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = []
            for i, (blob, _) in enumerate(fixtures):
                name = f"{i}.data"
                (root / name).write_bytes(blob)
                names.append(name)
            out = self.invoke(root, f"""
import model
for file in {json.dumps(names)}:
    try:
        model.inspect(file)
        print("accepted")
    catch e:
        print(e["code"])
""")
            self.assertEqual(out.splitlines(), [result for _, result in fixtures])


class ModelFileTests(ModelHarness):
    def test_safetensors_formats_shapes_and_escaped_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = struct.pack("<6f2q", 1, 2, 3, -4, 5.5, 6, -2, 9007199254740993)
            path = root / "x.st"
            path.write_bytes(safe({
                "🧪": spec("F32", [2, 3], 0, 24),
                "int": spec("I64", [2], 24, 40),
                "empty": spec("U8", [0], 24, 24),
                "__metadata__": {"origin": "unit test"},
            }, payload))
            result = self.invoke(root, """
import model
import tensor as t
let f = model.inspect("x.st")
let w = f["tensors"]["🧪"]
print(f["format"],f["metadata_keys"],w["shape"],w["dtype"],w["bytes"])
print(t.tolist(model.load("x.st","🧪")),t.tolist(model.load("x.st","int")))
print(t.shape(model.load("x.st","empty")))
try:
    model.load("x.st","missing")
catch e:
    print(e["code"])
""")
            self.assertEqual(result, "safetensors 1 [2, 3] float32 24\n"
                             "[[1, 2, 3], [-4, 5.5, 6]] [-2, 9007199254740993]\n[0]\nnot_found")

    def test_gguf_metadata_arrays_alignment_and_row_major_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = (
                gg_value("general.alignment", 4, struct.pack("<I", 64)),
                gg_value("test.enabled", 7, b"\1"),
                gg_value("test.names", 9, struct.pack("<IQ", 8, 2) + gg_string("é") + gg_string("β")),
                gg_value("test.ids", 9, struct.pack("<IQqq", 11, 2, -(2**62), 4)),
            )
            data = struct.pack("<6f", 1, 2, 3, 4, 5, 6) + b"\0" * 40 + struct.pack("<2e", 1.5, -2)
            (root / "model.gguf").write_bytes(gguf(
                [("weights", [3, 2], 0, 0), ("half", [2], 1, 64)], data, metadata, alignment=64))
            result = self.invoke(root, """
import model
import tensor as t
let f = model.inspect("model.gguf")
print(f["format"],f["metadata_keys"],f["data_offset"] % 64,f["tensors"]["half"]["offset"])
print(t.tolist(model.load("model.gguf","weights")),t.tolist(model.load("model.gguf","half")))
""")
            self.assertEqual(result, "gguf 4 0 64\n[[1, 2, 3], [4, 5, 6]] [1.5, -2]")

    def test_host_io_and_tensor_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "x").write_bytes(safe({"x": spec("F64", [2], 0, 16)}, struct.pack("<2d", 1, 2)))
            text = 'import model\ntry:\n    model.load("x","x")\ncatch e:\n    print(e["code"])\n'
            denied = self.invoke(root, text, ("--no-file-io",))
            self.assertEqual(denied, "host_io")
            limited = self.invoke(root, "import compute\ncompute.memory_budget(15)\n" + text)
            self.assertEqual(limited, "memory_budget")

    def test_safetensors_rejects_corruption(self):
        body = b'{"dtype":"F32","shape":[2],"data_offsets":[0,8]}'
        payload = b"\0" * 8
        fixtures = [
            (safe(b'{"x":' + body + b',"\\u0078":' + body + b"}", payload), "file_format"),
            (safe({"x": spec("F32", [2], 0, 8), "y": spec("U8", [2], 6, 8)}, payload), "file_format"),
            (safe({"x": spec("F32", [2], 1, 9)}, b"\0" + payload), "file_format"),
            (safe({"x": spec("F32", [2], 0, 8)}, payload + b"\0"), "file_format"),
            (safe({"x": spec("F32", [2], 0, 8)}, payload[:-1]), "file_format"),
            (safe({"x": spec("F8_E4M3", [2], 0, 2)}, b"\0\0"), "encoding"),
            (safe({"x": spec("F64", [], 0, 8)}, payload), "shape"),
            (safe({"x": spec("F64", [2147483647] * 3, 0, 8)}, payload), "shape"),
            (safe({"__metadata__": {"x": ["not", "text"]}}), "file_format"),
            (safe(b'{"__metadata__":{"x":"1","x":"2"}}'), "file_format"),
            (safe(b'{"\\uD800":' + body + b"}", payload), "file_format"),
            (safe(b'{"x":{"dtype":"F32","dtype":"F32","shape":[2],"data_offsets":[0,8]}}',
                  payload), "file_format"),
            (struct.pack("<Q", 2**64 - 1) + b"{}", "file_format"),
        ]
        self.assert_rejections(fixtures)

    def test_gguf_rejects_corruption_and_unsupported_encodings(self):
        blob = b"\0" * 64
        a = ("a", [2], 0, 0)
        flag = gg_value("test.flag", 7, b"\1")
        fixtures = [
            (gguf([a], blob, version=2), "encoding"),
            (gguf([("q4", [32], 2, 0)], blob), "encoding"),
            (gguf([a, ("b", [2], 0, 0)], blob), "file_format"),
            (gguf([a, ("a", [2], 0, 32)], blob), "file_format"),
            (gguf([("a", [2], 0, 2)], blob), "file_format"),
            (gguf([("a", [2], 0, 64)], blob), "file_format"),
            (gguf([("a", [2], 0, 2**64 - 1)], blob), "file_format"),
            (gguf([("a", [2**32], 0, 0)], blob), "shape"),
            (gguf([a], blob, [flag, flag]), "file_format"),
            (gguf([a], blob, [gg_value("test.flag", 7, b"\x02")]), "file_format"),
            (gguf([a], blob, [gg_value("general.alignment", 4, struct.pack("<I", 12))]), "file_format"),
            (b"GGUF" + struct.pack("<IQQ", 3, 2**64-1, 0), "limit"),
        ]
        self.assert_rejections(fixtures)

    def test_bounded_header_mutations_return_to_vm(self):
        rng = random.Random(2302)
        payload = struct.pack("<2f", 1, 2)
        seeds = [safe({"a": spec("F32", [2], 0, 8)}, payload),
                 gguf([("a", [2], 0, 0)], payload)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(160):
                data = bytearray(seeds[i % 2])
                if i % 4:
                    for _ in range(1 + i % 6):
                        data[rng.randrange(len(data))] = rng.randrange(256)
                else:
                    del data[rng.randrange(len(data)):]
                (root / f"sample-{i}").write_bytes(data)
            output = self.invoke(root, """
import model
let rejected = 0
let completed = 0
for i in range(160):
    try:
        model.inspect(f"sample-{i}")
    catch e:
        rejected = rejected + 1
    completed = completed + 1
print(completed,rejected > 100)
""")
            self.assertEqual(output, "160 nae")
