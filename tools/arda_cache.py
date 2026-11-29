"""Content-addressed package snapshots shared by local Arda runs."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile


KEY = re.compile(r"[0-9a-f]{64}\Z")


def location(project):
    current = project
    for part in (".arda", "cache", "packages-v1"):
        current /= part
        current.mkdir(mode=0o700, exist_ok=True)
        if current.is_symlink() or not current.is_dir():
            raise ValueError(f"expected a real cache directory: {current}")
    return current


@contextmanager
def lock(cache):
    fd = os.open(cache / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular package cache lock file")
        yield fd
    finally:
        os.close(fd)


def discard(path):
    if not path.is_symlink() and path.is_dir():
        # Published directories are read-only. Restore owner access to the
        # directories being removed, without ever following symbolic links.
        for directory, children, _ in os.walk(path, followlinks=False):
            os.chmod(directory, 0o700)
            children[:] = [child for child in children if not (Path(directory) / child).is_symlink()]
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def matches(path, files, folders):
    if path.is_symlink() or not path.is_dir():
        return False
    seen = 0
    try:
        for directory, children, entries in os.walk(path, followlinks=False):
            parent = Path(directory)
            if parent.stat().st_mode & 0o222:
                return False
            for child in children:
                folder = parent / child
                if folder.is_symlink() or folder.relative_to(path).as_posix() not in folders:
                    return False
            for entry in entries:
                file = parent / entry
                expected = files.get(file.relative_to(path).as_posix())
                if expected is None:
                    return False
                fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o222
                            or info.st_size != len(expected)):
                        return False
                    if stream.read(len(expected) + 1) != expected:
                        return False
                seen += 1
    except OSError:
        return False
    return seen == len(files)


def publish(cache, destination, files):
    staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=cache))
    try:
        for name, data in files.items():
            output = staging / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            output.chmod(0o444)
        for directory, _, _ in os.walk(staging, topdown=False):
            os.chmod(directory, 0o555)
        discard(destination)
        staging.rename(destination)
    finally:
        discard(staging)


@contextmanager
def snapshot(project, key, files):
    cache = location(project)
    target = cache / key
    folders = {parent.as_posix() for name in files for parent in Path(name).parents}
    with lock(cache) as fd:
        while True:
            fcntl.flock(fd, fcntl.LOCK_SH)
            if matches(target, files, folders):
                yield target
                return
            fcntl.flock(fd, fcntl.LOCK_EX)
            if not matches(target, files, folders):
                publish(cache, target, files)
            # Recheck after converting back to a shared lease. A concurrent
            # cleanup can win the lock between the two acquisitions.
            fcntl.flock(fd, fcntl.LOCK_UN)


def clean(project):
    cache = location(project)
    with lock(cache) as fd:
        # A running program holds a shared lease on its imports.
        fcntl.flock(fd, fcntl.LOCK_EX)
        for path in cache.iterdir():
            if KEY.fullmatch(path.name) or path.name.startswith(".pending-"):
                discard(path)
