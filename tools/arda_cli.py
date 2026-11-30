"""Command-line front end for the optional Arda developer tools."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys

# The executable launches Python in isolated mode. Load siblings from the
# trusted tool installation rather than from the project's working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arda_front_tools import format_source, front
from arda_project import Project, ProjectError, atomically, bundle, discover, read


def runtime(binary, source, project, flags, workdir=None):
    snapshot = project.snapshot() if project else nullcontext(None)
    with snapshot as packages:
        options = [f"--package-root={packages}"] if packages else []
        return subprocess.run([binary, *flags, *options, "--", str(source)],
                              cwd=workdir, check=False).returncode


def choose(path):
    target = Path(path).resolve() if path != "-" else Path.cwd()
    project = discover(target)
    if path == "-":
        return "-", project
    if target.is_dir():
        if not project or project.root != target:
            raise ProjectError(f"no arda.toml in project directory: {target}")
        target = project.entry()
    return target, project


def inspect(binary, verb, parser, arguments):
    from arda_profile import benchmark, diagnostics, explain_plan, measure, publish, slurm_script

    parser.add_argument("source", nargs="?", default=".")
    if verb == "slurm":
        parser.add_argument("--tasks", type=int, default=1)
        parser.add_argument("--nodes", type=int, default=1)
        parser.add_argument("--cpus-per-task", type=int, default=1)
        parser.add_argument("--minutes", type=int, default=10)
        args = parser.parse_args(arguments)
        if not (1 <= args.nodes <= args.tasks and args.cpus_per_task > 0 and args.minutes > 0):
            parser.error("request a positive task count, CPU count and duration, with nodes <= tasks")
        source, _ = choose(args.source)
        if source == "-" or not source.is_file():
            parser.error("a Slurm template requires a source file or project directory")
        sys.stdout.write(slurm_script(binary, source, args.tasks, args.nodes, args.cpus_per_task, args.minutes))
        return 0

    parser.add_argument("--output")
    parser.add_argument("--json", action="store_true")
    if verb == "bench":
        parser.add_argument("--runs", type=int, default=5)
        parser.add_argument("--warmup", type=int, default=1)
        parser.add_argument("--timeout", type=int, default=120)
    if verb == "explain":
        parser.add_argument("--run", action="store_true")
        parser.add_argument("--dot", action="store_true")
    args, flags = parser.parse_known_args(arguments)
    if verb == "explain" and not args.run:
        if args.output or flags:
            parser.error("export via stdout or use --run for a source and runtime options")
        explain_plan(Path(args.source), args.dot)
        return 0
    if (any(not flag.startswith("--") for flag in flags) or
            any(flag.split("=", 1)[0] in {"--package-root", "--profile-fd", "--tokens",
                                        "--tokens-json", "--bytecode", "--version", "--debug",
                                        "--source-name", "--"} for flag in flags)):
        parser.error("expected native execution options, such as --max-vm-bytes=N")
    source, project = choose(args.source)
    if verb == "bench" and (source == "-" or not 1 <= args.runs <= 1000 or
                            not 0 <= args.warmup <= 1000 or args.timeout < 1):
        parser.error("bench requires a file, 1–1000 trials, 0–1000 warmups and a positive timeout")
    if verb == "explain" and args.dot:
        parser.error("--dot renders an exported plan")
    protected = {source}
    if project:
        protected.update((project.root / "arda.toml", project.root / "arda.lock"))
    if args.output:
        output = Path(args.output).resolve()
        if output in protected or output.suffix in {".arda", ".toml", ".lock"}:
            parser.error("report output would replace a source or project control file")
    snapshot = project.snapshot() if project else nullcontext(None)
    with snapshot as packages:
        if verb == "bench":
            report = benchmark(binary, source, packages, flags, args.runs, args.warmup, args.timeout)
            publish(report, args.output, stdout=args.json or not args.output, protected=protected)
            return 0
        report, status = measure(binary, source, packages, flags, quiet=args.json)
    publish(report, args.output, stdout=args.json, protected=protected)
    if not args.json:
        diagnostics(report)
        if verb == "explain" and report["error_code"]:
            print(f"explain: {report['error_code']}: {report['error_message']}", file=sys.stderr)
    return status


def command(binary, verb, arguments):
    if verb == "lsp":
        from arda_lsp import serve
        parser = ArgumentParser(prog="arda lsp")
        parser.parse_args(arguments)
        return serve(binary)
    if verb == "kernel":
        from arda_kernel import start
        return start(binary, arguments)

    parser = ArgumentParser(prog=f"arda {verb}")
    if verb in {"profile", "bench", "explain", "slurm"}:
        return inspect(binary, verb, parser, arguments)
    if verb in {"run", "debug"}:
        parser.add_argument("source", nargs="?", default=".")
        parser.add_argument("--workdir", type=Path, help="base directory for runtime file paths")
        if verb == "debug":
            parser.add_argument("--break", dest="breakpoints", action="append", type=int, default=[])
        args, flags = parser.parse_known_args(arguments)
        if any(not flag.startswith("--") for flag in flags):
            parser.error("only native runtime options may follow the source")
        if any(flag.startswith("--package-root=") for flag in flags):
            parser.error("package roots are supplied by the project resolver")
        source, project = choose(args.source)
        workdir = args.workdir.resolve() if args.workdir is not None else None
        if workdir is not None and not workdir.is_dir():
            parser.error("working directory must be an existing directory")
        if verb == "debug":
            flags += ["--debug", *(f"--break={point}" for point in args.breakpoints)]
        return runtime(binary, source, project, flags, workdir)

    if verb == "fmt":
        parser.add_argument("files", nargs="+")
        parser.add_argument("--check", action="store_true")
        parser.add_argument("--dialect", choices=["preserve", "elvish", "english"], default="preserve")
        args = parser.parse_args(arguments)
        changed = False
        for name in args.files:
            path = Path(name).resolve()
            old = read(path)
            new = format_source(binary, old, path, args.dialect)
            if new != old:
                changed = True
                if args.check:
                    print(path)
                else:
                    atomically(path, lambda output: output.write(new), path.stat().st_mode & 0o777)
        return int(args.check and changed)

    if verb == "test":
        parser.add_argument("files", nargs="*")
        parser.add_argument("--gc-stress", action="store_true")
        args = parser.parse_args(arguments)
        files = args.files or sorted(Path("tests").rglob("test_*.arda"))
        if not files:
            raise ProjectError("no test sources found")
        failed = 0
        for path in files:
            source, project = choose(str(path))
            status = runtime(binary, source, project, ["--gc-stress"] if args.gc_stress else [])
            print(f"{'FAIL' if status else 'PASS'} {path}", flush=True)
            failed += bool(status)
        print(f"{len(files)-failed} passed, {failed} failed")
        return int(failed != 0)

    if verb == "cache":
        import arda_cache
        parser.add_argument("action", choices=["clean"])
        parser.add_argument("directory", nargs="?", default=".")
        args = parser.parse_args(arguments)
        root = Path(args.directory).resolve()
        if not (root / "arda.toml").is_file():
            raise ProjectError(f"no arda.toml in project directory: {root}")
        arda_cache.clean(root)
        return 0

    if verb == "lock":
        parser.add_argument("directory", nargs="?", default=".")
        args = parser.parse_args(arguments)
        project = Project(Path(args.directory).resolve())
        lock = project.root / "arda.lock"
        atomically(lock, lambda output: output.write(project.lock_bytes()))
        print(lock)
        return 0

    if verb == "build":
        parser.add_argument("source", nargs="?", default=".")
        parser.add_argument("-o", "--output")
        args = parser.parse_args(arguments)
        source, project = choose(args.source)
        if source == "-":
            parser.error("build requires a file or project directory")
        if source.suffix != ".arda":
            parser.error("build entry must be an .arda file")
        files = project.bundle_files() if project else {source.name: read(source)}
        entry = source.relative_to(project.root).as_posix() if project else source.name
        if entry not in files:
            raise ProjectError("the entry source is excluded from the bundle")
        for name, data in sorted(files.items()):
            if name.endswith(".arda"):
                errors = front(binary, data, name, operation="check")
                if errors:
                    raise ProjectError(errors[0]["message"])
        path = Path(args.output or f"{project.root.name if project else source.stem}.tar").resolve()
        if path.suffix != ".tar" or path == source:
            parser.error("build output must be a .tar file")
        bundle(path, files)
        print(path)
        return 0
    raise ProjectError(f"unknown command: {verb}")


if __name__ == "__main__":
    try:
        sys.exit(command(sys.argv[1], sys.argv[2], sys.argv[3:]))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"arda: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
