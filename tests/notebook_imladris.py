"""Optional protocol and liveness validation with a real Jupyter client."""
import os
from pathlib import Path
import subprocess
import tempfile
from time import monotonic
import unittest

import psutil

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

from test_arda import BIN


class ArdaNotebookTests(unittest.TestCase):
    def test_protocol_state_diagnostics_and_cell_lifetime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = {**os.environ, "IPYTHONDIR": str(root / "ipython")}
            subprocess.run([BIN, "kernel", "--install", "--prefix", root,
                            "--max-instructions", "1000000"], env=environment,
                           check=True, capture_output=True, timeout=20)
            specs = KernelSpecManager(kernel_dirs=[str(root / "share/jupyter/kernels")])
            manager = KernelManager(kernel_name="arda", kernel_spec_manager=specs,
                                    transport="ipc", ip=str(root / "kernel"))
            manager.start_kernel(cwd=root, env=environment)
            client = manager.blocking_client()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=20)

                def shell_reply(request, timeout=15):
                    deadline = monotonic() + timeout
                    while monotonic() < deadline:
                        reply = client.get_shell_msg(timeout=max(0, deadline - monotonic()))
                        if reply["parent_header"].get("msg_id") == request:
                            return reply
                    self.fail(f"no Jupyter shell reply for {request}")

                request = client.is_complete("let broken = +")
                syntax = shell_reply(request)
                self.assertEqual(syntax["content"]["status"], "invalid")
                code = "let visible = 1\nvis"
                request = client.complete(code, cursor_pos=len(code))
                completion = shell_reply(request)
                self.assertIn("visible", completion["content"]["matches"])

                def execute(code, expected="ok"):
                    events = []
                    reply = client.execute_interactive(code, timeout=15, output_hook=events.append)
                    self.assertEqual(reply["content"]["status"], expected, reply)
                    return "".join(event["content"]["text"] for event in events
                                   if event["msg_type"] == "stream")

                events = []
                cell = ('%%doc\n# units: area in m^2\ndef area(x):\n    return x*x\n'
                        'raise {"code":"sentinel","message":"must not execute"}')
                reply = client.execute_interactive(cell, timeout=15, output_hook=events.append)
                self.assertEqual(reply["content"]["status"], "ok")
                doc = next(event["content"]["data"] for event in events
                           if event["msg_type"] == "display_data")
                self.assertIn("<math", doc["text/html"])
                self.assertIn("Units", doc["text/markdown"])
                execute("print(area(2))", "error")

                self.assertEqual(execute("let total = 2\nprint(total)"), "2\n")
                self.assertEqual(execute("total = total + 3\nprint(total)"), "5\n")
                execute("let bad = +", "error")
                execute("while true:\n    pass", "error")
                self.assertEqual(execute("print(total)"), "5\n")
                execute("import compute as c\nimport tensor as t\n"
                        "def scratch():\n    let x = t.zeros([1024], \"float64\")\n"
                        "    return t.sum(x)\n")
                sample = 'scratch()\nprint(c.memory_stats()["vm_heap_bytes"])\n'
                process = psutil.Process(manager.provisioner.pid)
                rss = []
                heap = []
                for i in range(120):
                    heap.append(int(execute(sample)))
                    if i in (12, 59, 119):
                        rss.append(process.memory_info().rss)
                peak = heap[12:]
                # Per-cell compilation roots and temporary tensors must be reclaimed.
                self.assertLessEqual(max(peak) - min(peak), 8192, peak)
                print(f"notebook peak sample RSS: {min(rss)}..{max(rss)} bytes")
                print(f"notebook VM heap after warmup: {min(peak)}..{max(peak)} bytes")
            finally:
                try:
                    manager.shutdown_kernel(now=True)
                finally:
                    client.stop_channels()
