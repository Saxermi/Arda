# Cycle 002 Ubuntu installation and replay follow-up

The candidate is `4f92d70ba1c3c4e83d6d060744958d36795f775b`. Both builds
use the same clean Git archive, SHA-256
`fc1200ee8fe57225034de7e61ff906cc2485b24b54d8d70210b297f4b809e414`.
The builds use `REPRODUCIBLE=1`, the commit timestamp as
`SOURCE_DATE_EPOCH` and the portable C11 configuration. No hosted runner
was used.

## Environments

| Role | Environment | Toolchain |
| --- | --- | --- |
| Replay reference | Debian 13.7 x86-64 Cloud host | GCC 14.2.0, GNU binutils 2.44, glibc 2.41, Python 3.12.14 |
| Installation and replay consumer | Fresh Ubuntu 24.04.5 LTS x86-64 container on the same Cloud host | GCC 13.3.0, GNU binutils 2.42, glibc 2.39, Python 3.12.3 |

The Ubuntu container used the official `ubuntu@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b`
base image. Builds and checks ran as an unprivileged user with
networking disabled after toolchain setup. Ubuntu uses a separate
userspace and toolchain. It shares the host's Linux 6.18.64 kernel.
This run cannot supply independent cross-machine evidence for DX-0004.

## DX-0001 and DX-0005 results

Both Ubuntu builds produced identical bytes for these artifacts. One
source path contained spaces.

| Artifact | Ubuntu SHA-256 |
| --- | --- |
| `arda` | `24a2b8afc85bb6b67cf9734a35b73908d75acf0bd1cc2cf0e50c6d501cb2ad53` |
| `libarda.a` | `ccf606af6e5cc9bcd1785e5e6450ac264255fcb7317a39e75bf9abadd7448fc5` |
| `libarda.so` | `623accf35e58a95f0f16d1e67786999125ec1126f8990944c367d346ff677eeb` |

The relocated prefix passed `make test-install` and the board's installed
developer workflows. The latter ran in a fresh container that mounted
the installed prefix and test fixtures without access to the build tree.
It verified the CLI, static and shared C consumers, Python embedding,
the moved scientific project and live editor queries. A binary-only
installation retained its expected diagnostic for missing developer
tools. A real Jupyter client passed protocol, persistent state and
static MathML checks. The decimal source control passed at
`LC_ALL=de_DE.UTF-8`. The public header and 35 versioned `ARDA_1` dynamic
export names agreed across both installed Linux builds.

The portable Ubuntu core suite ran 438 cases with 2 optional skips.
Both C host linkages passed. All 8 Python embedding cases passed with
development dependencies installed. The reference suite ran 129 cases
with 21 optional skips in each of two configurations, NumPy 1.26.4 with
SciPy 1.15.0 and NumPy 2.3.5 with SciPy 1.17.0.

Ubuntu's packaged SciPy 1.11.4 produced four errors in the optional
reference suite. Three callers require the newer `rtol` keyword and the
single-row `solve_banded` reference is incorrect in SciPy through 1.14.1.
The development requirements now specify the tested lower bound of
SciPy 1.15. Arda's installed prefix and runtime have no SciPy dependency.
Native ARM64 qualification is deferred under DEC-012.

## DX-0004 results

A relocated Debian installation generated the bounded reference and
the approved inputs were transferred with it. Ubuntu produced
`[1, 2, 3]` with a zero relative residual, recomputed independently
from the binary64 solution using exact rational operations. The reverse
transfer from Ubuntu to Debian gave the same numerical result. In both
directions the executable hashes and build configurations differed.
The run configuration, observed workers and verification criterion
matched. The provider library field remained unknown, as recorded by
the portable build. The wrong solution, changed tolerance, modified
Matrix Market bytes and cancellation residual of 2 were rejected in
both directions. The valid cancellation control passed.

This is cross-environment evidence from one cloud host. An independent
run on a second qualified machine remains open. The recorded bundle
hashes and both replay reports are available for comparison.
[Replay evidence](dx-followup-replay-002.json)

## Repeat the build and installation checks

Run from the source repository to produce the archive and save the timestamp.

```sh
candidate=4f92d70ba1c3c4e83d6d060744958d36795f775b
git archive --format=tar --prefix=arda/ "$candidate" > candidate.tar
git show -s --format=%ct "$candidate" > source-date-epoch
```

Transfer both files to the clean environment with GCC, GNU binutils, make
and Python 3.11 or newer installed. Extract the archive into two empty
source directories.

```sh
export SOURCE_DATE_EPOCH="$(cat source-date-epoch)"
scratch=$(mktemp -d)
mkdir "$scratch/first" "$scratch/second source"
tar -xf candidate.tar -C "$scratch/first"
tar -xf candidate.tar -C "$scratch/second source"
first="$scratch/first/arda"
second="$scratch/second source/arda"
make -C "$first" -j2 REPRODUCIBLE=1 all
make -C "$second" -j2 REPRODUCIBLE=1 all
build=build/blas0-lapack0-sanitize0-repro
for artifact in arda libarda.a libarda.so; do
    cmp "$first/$build/$artifact" "$second/$build/$artifact" || exit 1
    sha256sum "$first/$build/$artifact"
done
make -C "$first" REPRODUCIBLE=1 install DESTDIR="$scratch/stage" PREFIX=/arda-prefix
prefix="$scratch/relocated prefix"
mv "$scratch/stage/arda-prefix" "$prefix"
make -C "$first" -j2 REPRODUCIBLE=1 test test-host test-python test-install
script_dir="$first/docs/reviews/evidence/validation-scripts"
cd "$scratch"
python3 "$script_dir/developer_workflows_002.py" \
  --repository "$first" --prefix "$prefix" --scratch "$scratch/workflow"
JUPYTER_RUNTIME_DIR="$scratch/jupyter" ARDA_BIN="$prefix/bin/arda" PYTHONPATH="$first/tests" \
  python3 -m unittest notebook_imladris -v
```

For the notebook test, install compatible `jupyter_client`, `ipykernel`
and `psutil` in the test environment.

## Repeat the transferred replay

Use the [transfer runner](../validation-scripts/replay_transfer_002.py)
with the original [board runner](../validation-scripts/developer_workflows_002.py)
beside it. Run the first command with the relocated reference installation
and the board's Matrix Market fixture. Copy the resulting directory
intact to the machine running the second command. Use a fresh build and
relocated prefix there. The report prints the identity of each executable
and verifies both the approved input bytes and the independently computed
solution and residual. Save both reports, the archive hash and the
machine/toolchain details with the evidence.

```sh
python3 replay_transfer_002.py record "/path/to/reference prefix/bin/arda" \
  reference --matrix /path/to/examples/imladris/heat_matrix.mtx > reference.json
python3 replay_transfer_002.py replay "/path/to/candidate prefix/bin/arda" \
  /path/to/transferred/reference > replay.json
```

The predeclared mode is numerical agreement for one-rank portable
Float64, with solution tolerance `1e-13` and relative residual tolerance
`1e-12`. The checks include a wrong solution, a changed tolerance, a
format-valid input byte change and the exact cancellation residual of 2.
The identical-input zero-residual cancellation control must still pass.
