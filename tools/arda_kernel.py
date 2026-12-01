"""An optional Jupyter kernel that retains one Arda VM across cells."""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from arda_front_tools import (documentation_details, documentation_markdown,
                              documentation_signature, front, source_doc)
from arda_lsp import Document, KEYWORDS


@contextmanager
def capture_native():
    libc = ctypes.CDLL(None)
    libc.fflush.argtypes = (ctypes.c_void_p,)
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        libc.fflush(None)
        descriptors = []
        try:
            for target in (1, 2):
                descriptors.append(os.dup(target))
            os.dup2(output.fileno(), 1)
            os.dup2(errors.fileno(), 2)
            yield output, errors, libc.fflush
        finally:
            libc.fflush(None)
            for target, saved in enumerate(descriptors, 1):
                os.dup2(saved, target)
                os.close(saved)


def output_text(stream):
    limit = 1024 * 1024
    stream.seek(0)
    data = stream.read(limit+1)
    return data[:limit].decode("utf-8", errors="replace") + ("\n[output truncated]\n"
                                                           if len(data) > limit else "")


def start(binary, arguments):
    from arda_front_tools import runtime_library

    cli = ArgumentParser(prog="arda kernel")
    cli.add_argument("-f", "--connection-file")
    cli.add_argument("--install", action="store_true")
    destination = cli.add_mutually_exclusive_group()
    destination.add_argument("--prefix")
    destination.add_argument("--user", action="store_true")
    cli.add_argument("--library", default=str(runtime_library(binary)))
    cli.add_argument("--max-instructions", type=int, default=0)
    cli.add_argument("--max-vm-bytes", type=int, default=0)
    args = cli.parse_args(arguments)
    library = Path(args.library).resolve()
    if not library.is_file():
        cli.error(f"cannot find {library}. Build Arda and its shared library with 'make all'.")
    for value in (args.max_instructions, args.max_vm_bytes):
        if not 0 <= value < 2**64:
            cli.error("runtime limits must be nonnegative and fit in 64 bits")
    if args.install and args.connection_file:
        cli.error("use either --install or a connection file")
    if args.prefix and not args.install:
        cli.error("--prefix applies to --install")
    try:
        from ipykernel.kernelapp import IPKernelApp
        from ipykernel.kernelbase import Kernel
        from jupyter_client.kernelspec import KernelSpecManager
    except ImportError as error:
        raise ValueError("the Jupyter kernel requires ipykernel and jupyter_client") from error

    if args.install:
        with tempfile.TemporaryDirectory(prefix="arda-kernelspec-") as folder:
            script = Path(__file__).with_name("arda_cli.py")
            argv = [sys.executable, "-I", "-B", str(script), binary, "kernel",
                    "-f", "{connection_file}", "--library", str(library), "--max-instructions",
                    str(args.max_instructions), "--max-vm-bytes", str(args.max_vm_bytes)]
            spec = {"argv": argv, "display_name": "Arda", "language": "arda"}
            (Path(folder) / "kernel.json").write_text(json.dumps(spec, indent=2)+"\n")
            manager = KernelSpecManager()
            print(manager.install_kernel_spec(folder, kernel_name="arda",
                                              user=args.user or not args.prefix, prefix=args.prefix))
        return 0

    if not args.connection_file:
        cli.error("a connection file is required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from arda import ArdaError, VM

    version = subprocess.check_output([binary, "--version"], text=True).strip().partition(" ")[2]

    class ArdaKernel(Kernel):
        implementation = "Arda"
        implementation_version = "1"
        language = "arda"
        language_version = version
        language_info = {"name": "arda", "mimetype": "text/x-arda", "file_extension": ".arda"}
        banner = "Arda | persistent scientific notebook"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.vm = VM(library, file_io=True)
            self.vm.set_limits(instructions=args.max_instructions, managed_bytes=args.max_vm_bytes)

        def do_execute(self, code, silent, store_history=True, user_expressions=None, allow_stdin=False,
                       *, cell_meta=None, cell_id=None):
            reply = {"status": "ok", "execution_count": self.execution_count,
                     "payload": [], "user_expressions": {}}
            messages = []
            try:
                directive, _, body = code.partition("\n")
                if directive.strip() == "%%doc":
                    records = source_doc(binary, body.encode("utf-8"), "<documentation cell>")
                    if not silent:
                        markdown = "\n\n".join(documentation_markdown(record) for record in records)
                        html = []
                        for record in records:
                            title = escape(documentation_signature(record))
                            details = "".join(f"<dt>{key}</dt><dd>{escape(value)}</dd>"
                                              for key, value in documentation_details(record))
                            html.append(f"<section><h3>{title}</h3>{record['formula_mathml'] or ''}"
                                        f"<dl>{details}</dl></section>")
                        self.send_response(self.iopub_socket, "display_data", {
                            "data": {"text/plain": markdown, "text/markdown": markdown,
                                     "text/html": "\n".join(html)}, "metadata": {}})
                    return reply
                with capture_native() as (output, errors, flush):
                    try:
                        self.vm.eval(code, f"<cell-{self.execution_count}>")
                    finally:
                        self.vm.collect()
                        if not silent:
                            flush(None)
                            messages = [(name, output_text(stream))
                                        for name, stream in (("stdout", output), ("stderr", errors))]
            except (ArdaError, ValueError, KeyboardInterrupt) as error:
                name = getattr(error, "code", type(error).__name__)
                message = str(error)
                reply.update(status="error", ename=name, evalue=message, traceback=[message])
            if not silent:
                for name, text in messages:
                    if text:
                        self.send_response(self.iopub_socket, "stream", {"name": name, "text": text})
                if reply["status"] == "error":
                    self.send_response(self.iopub_socket, "error",
                                       {key: reply[key] for key in ("ename", "evalue", "traceback")})
            return reply

        def do_complete(self, code, cursor_pos):
            doc = Document(code, binary, "<cell>")
            used = code[:cursor_pos]
            match = re.search(r"[^\W\d]\w*$", used)
            prefix = match.group() if match else ""
            names = set(KEYWORDS) | doc.visible(len(used.encode("utf-8"))).keys()
            return {"status": "ok", "matches": sorted(name for name in names if name.startswith(prefix)),
                    "cursor_start": cursor_pos-len(prefix), "cursor_end": cursor_pos, "metadata": {}}

        def do_is_complete(self, code):
            if code.partition("\n")[0].strip() == "%%doc":
                code = code.partition("\n")[2]
            errors = front(binary, code.encode("utf-8"), "<cell>", operation="check")
            if not errors:
                return {"status": "complete"}
            if "unclosed delimiter" in errors[0]["message"] or code.rstrip().endswith(":"):
                return {"status": "incomplete", "indent": "    "}
            return {"status": "invalid"}

        def do_shutdown(self, restart):
            self.vm.close()
            return {"status": "ok", "restart": restart}

    IPKernelApp.launch_instance(argv=["-f", args.connection_file], kernel_class=ArdaKernel)
    return 0
