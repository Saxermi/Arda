"""Exercise a relocated Arda installation using only the public prefix."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(prefix):
    prefix = prefix.rename(prefix.with_name("relocated prefix"))
    binary = prefix / "bin" / "arda"
    include = prefix / "include"
    lib = prefix / "lib"
    with TemporaryDirectory() as directory:
        caller = Path(directory)

        def run(*args, env=None):
            return subprocess.run(args, cwd=caller, env=env, check=True, capture_output=True,
                                  text=True, timeout=20).stdout.strip()

        if sys.platform.startswith("linux"):
            inventory = (Path(__file__).resolve().parents[1] / "docs/reviews/evidence"
                         / "cycle-003/candidate.exports").read_text().splitlines()
            symbols = run("nm", "-D", "--defined-only", lib / "libarda.so")
            assert sorted(line.split()[-1] for line in symbols.splitlines()) == sorted(inventory)

        version = run(binary, "--version").split()[-1]
        (caller / "arda.toml").write_text('[project]\nentry="main.arda"\n')
        (caller / "main.arda").write_text("let x=2\nprint(x*x)\n")
        assert run(binary, "run") == "4"
        run(binary, "fmt", "main.arda")
        run(binary, "fmt", "--check", "main.arda")
        assert json.loads(run(binary, "profile", "--json", "main.arda"))["exit_status"] == 0
        run(binary, "build", "--output", "project.tar")
        assert (caller / "project.tar").is_file()
        for command in ("bench", "cache", "debug", "explain", "kernel", "lock", "lsp", "slurm",
                        "test"):
            assert f"arda {command}" in run(binary, command, "--help")

        source = caller / "consumer.c"
        source.write_text('''#include "arda.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    ArdaVM *vm = NULL;
    assert(arda_abi_version() == ARDA_ABI_VERSION);
    assert(arda_vm_new(ARDA_ABI_VERSION, 0, &vm) == ARDA_OK);
    assert(arda_eval(vm, "let x = 21*2", "consumer.arda") == ARDA_OK);
    ArdaValue *value;
    int64_t x;
    assert(arda_get(vm, "x", &value) == ARDA_OK);
    assert(arda_read_int(value, &x) == ARDA_OK && x == 42);
    arda_release(value);
    assert(arda_vm_free(vm) == ARDA_OK);
    puts(arda_version());
}
''')
        cc = shlex.split(os.environ.get("CC", "cc"))
        libs = shlex.split(os.environ.get("LDLIBS", "-lm -pthread"))
        run(*cc, "-std=c11", f"-I{include}", source, lib / "libarda.a", *libs,
            "-o", caller / "static")
        run(*cc, "-std=c11", f"-I{include}", source, f"-L{lib}", "-larda",
            f"-Wl,-rpath,{lib}", *libs, "-o", caller / "shared")
        assert run(caller / "static") == run(caller / "shared") == version
        run(sys.executable, "-c",
            "from arda import VM; vm=VM(); vm.eval('let scientific = 6*7'); "
            "value=vm.get('scientific'); assert value.scalar() == 42; value.close(); vm.close()",
            env={**os.environ, "ARDA_LIBRARY": str(lib / "libarda.so"),
                 "PYTHONPATH": str(prefix / "libexec/arda/python")})
        print(f"relocated Arda {version} CLI, static/shared C consumers and Python adapter passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).absolute())
