"""Local project manifests, verified package snapshots, and deterministic bundles."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import tomllib

import arda_cache


MAX_BYTES = 64 * 1024 * 1024
SKIP_DIRS = {".git", ".arda", "__pycache__", "build"}
NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}\Z")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")


class ProjectError(ValueError):
    pass


def atomically(path, write, mode=0o644):
    """Publish on the destination filesystem after closing the written file."""
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            write(output)
            os.fchmod(output.fileno(), mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def within(root, candidate):
    path = candidate.resolve()
    if not path.is_relative_to(root):
        raise ProjectError(f"path is outside the project: {candidate}")
    return path


def relative(value):
    if not isinstance(value, str) or not value or Path(value).is_absolute() or "\x00" in value:
        raise ProjectError("expected a relative filesystem path")
    return Path(value)


def read(path, limit=MAX_BYTES):
    if not path.is_file() or path.is_symlink():
        raise ProjectError(f"expected a regular file: {path}")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ProjectError(f"project input exceeds its byte limit: {path}")
    return data


def manifest(data, path):
    try:
        values = tomllib.loads(data.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise ProjectError(f"{path}: {error}") from error
    return values


def table(value, label):
    if not isinstance(value, dict):
        raise ProjectError(f"{label} must be a TOML table")
    return value


def project_files(root):
    for folder, dirs, files in os.walk(root, followlinks=False):
        parent = Path(folder)
        dirs[:] = sorted(item for item in dirs if item not in SKIP_DIRS)
        for directory in dirs:
            child = parent / directory
            if child.is_symlink():
                raise ProjectError(f"symbolic link in project source: {child}")
        for name in sorted(files):
            path = parent / name
            if path.suffix == ".arda" or name == "arda.toml":
                yield path


def digest(files):
    sha = hashlib.sha256()
    for path, data in sorted(files.items()):
        name = path.encode("utf-8")
        sha.update(len(name).to_bytes(8, "big"))
        sha.update(name)
        sha.update(len(data).to_bytes(8, "big"))
        sha.update(data)
    return sha.hexdigest()


@dataclass
class Package:
    version: str
    location: str
    files: dict[str, bytes]

    def metadata(self):
        return {"version": self.version, "path": self.location, "sha256": digest(self.files)}


class Project:
    def __init__(self, root):
        self.root = root
        self.manifest = root / "arda.toml"
        self.values = manifest(read(self.manifest, 65536), self.manifest)
        self.packages = {}
        dependencies = table(self.values.get("dependencies", {}), "dependencies")
        self.remaining = MAX_BYTES
        self.resolve(dependencies, root, ())

    def resolve(self, dependencies, parent, chain):
        for name, specification in sorted(dependencies.items()):
            if not NAME.fullmatch(name):
                raise ProjectError(f"invalid package name: {name}")
            if name in chain:
                path = " -> ".join((*chain, name))
                raise ProjectError(f"dependency cycle: {path}")
            spec = table(specification, f"dependencies.{name}")
            version = spec.get("version")
            if set(spec) != {"version", "path"} or not isinstance(version, str) or not VERSION.fullmatch(version):
                raise ProjectError(f"{name}: require an exact MAJOR.MINOR.PATCH version and a local path")
            path = within(self.root, parent / relative(spec["path"]))
            if path == self.root or not path.is_dir():
                raise ProjectError(f"{name}: expected a local package directory")
            location = path.relative_to(self.root).as_posix()
            old = self.packages.get(name)
            if old is not None:
                if (old.location, old.version) != (location, version):
                    raise ProjectError(f"conflicting package versions or paths for {name}")
                continue
            if len(self.packages) >= 128:
                raise ProjectError("too many dependencies")
            description = path / "arda.toml"
            info = read(description, 65536)
            values = manifest(info, description)
            package = table(values.get("package", {}), "[package]")
            if package.get("name") != name or package.get("version") != version:
                raise ProjectError(f"{name}: package name or version differs from the manifest")
            files = {"arda.toml": info}
            self.remaining -= len(info)
            if self.remaining < 0:
                raise ProjectError("dependencies exceed the project byte limit")
            for file in project_files(path):
                if file != description:
                    data = read(file, self.remaining)
                    files[file.relative_to(path).as_posix()] = data
                    self.remaining -= len(data)
            if "main.arda" not in files:
                raise ProjectError(f"{name}: package must contain main.arda")
            self.packages[name] = Package(version, location, files)
            self.resolve(table(values.get("dependencies", {}), "dependencies"), path, (*chain, name))

    def entry(self):
        info = table(self.values.get("project", {}), "[project]")
        entry = within(self.root, self.root / relative(info.get("entry", "main.arda")))
        if entry.suffix != ".arda":
            raise ProjectError("project entry must be an .arda source")
        return entry

    def lock_bytes(self):
        lock = {"schema": 1, "packages": {name: pkg.metadata() for name, pkg in self.packages.items()}}
        return (json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

    def verify(self):
        lock = self.root / "arda.lock"
        if not self.packages and not lock.exists():
            return None
        if not lock.exists():
            raise ProjectError("missing arda.lock, run 'arda lock' to approve the dependencies")
        expected = self.lock_bytes()
        if read(lock, 1024 * 1024) != expected:
            raise ProjectError("arda.lock differs from the local package sources, review before running 'arda lock'")
        return expected

    @contextmanager
    def snapshot(self):
        verified = self.verify()
        if not self.packages:
            yield None
            return
        key = hashlib.sha256(verified).hexdigest()
        files = {f"{name}/{path}": data for name, package in self.packages.items()
                 for path, data in package.files.items()}
        with arda_cache.snapshot(self.root, key, files) as root:
            yield root

    def bundle_files(self):
        verified = self.verify()
        files = {}
        for package in self.packages.values():
            for name, data in package.files.items():
                files[f"{package.location}/{name}"] = data
        remaining = MAX_BYTES - sum(map(len, files.values()))
        for path in project_files(self.root):
            name = path.relative_to(self.root).as_posix()
            if name not in files:
                files[name] = read(path, remaining)
                remaining -= len(files[name])
        if verified is not None:
            files["arda.lock"] = verified
        return files


def discover(target):
    root = target if target.is_dir() else target.parent
    for directory in (root, *root.parents):
        if (directory / "arda.toml").is_file():
            return Project(directory)
    return None


def bundle(path, sources):
    def write(output):
        with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for name, data in sorted(sources.items()):
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
    atomically(path, write)
