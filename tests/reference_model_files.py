"""Round-trip Arda imports against independent GGUF and SafeTensors writers."""
from pathlib import Path
import tempfile
import unittest

from test_model_files import ModelHarness

try:
    import numpy as np
except ImportError:
    np = None
try:
    from safetensors.numpy import save_file
except ImportError:
    save_file = None
try:
    from gguf import GGUFWriter
except ImportError:
    GGUFWriter = None


class ModelWriterReferences(ModelHarness):
    def check_file(self, root, filename, inputs):
        program = "import model\nimport tensor as t\n"
        for name in inputs:
            program += f't.save("{name}.atn",model.load("{filename}","{name}"))\n'
        self.invoke(root, program)
        for name, expected in inputs.items():
            with self.subTest(tensor=name):
                actual = np.fromfile(root / f"{name}.atn", dtype=expected.dtype, offset=128)
                np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
                self.assertEqual(actual.tobytes(), expected.tobytes())

    @unittest.skipIf(np is None or save_file is None, "NumPy and safetensors are required")
    def test_safetensors_writer_reference(self):
        rng = np.random.default_rng(2302)
        inputs = {"weights": rng.normal(size=(13, 9)).astype("<f4"),
                  "index": rng.integers(-(2**62), 2**62, 17, dtype="<i8")}
        inputs["weights"][0, 0] = -0.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(inputs, root / "reference.safetensors", metadata={"origin": "numpy"})
            self.check_file(root, "reference.safetensors", inputs)

    @unittest.skipIf(np is None or GGUFWriter is None, "NumPy and gguf are required")
    def test_gguf_writer_reference(self):
        rng = np.random.default_rng(2303)
        inputs = {"weights": rng.normal(size=(3, 4, 7)).astype("<f4"),
                  "bias": rng.normal(size=13).astype("<f2")}
        inputs["bias"][0] = -0.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = GGUFWriter(root / "reference.gguf", "llama")
            writer.add_array("tokenizer.ggml.tokens", ["a", "β", "test"])
            for name, value in inputs.items():
                writer.add_tensor(name, value)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            self.check_file(root, "reference.gguf", inputs)
