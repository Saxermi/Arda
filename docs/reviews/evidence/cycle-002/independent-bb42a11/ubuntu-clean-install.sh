#!/usr/bin/env bash
set -euo pipefail
cat /etc/os-release
uname -m
cc --version | sed -n '1p'
ld --version | sed -n '1p'
python3 --version
id -u
export SOURCE_DATE_EPOCH="$(cat /review/source-date-epoch)" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(mktemp -d)
first="$root/first"
second="$root/second source"
mkdir "$first" "$second"
tar -xf /review/candidate.tar -C "$first"
tar -xf /review/candidate.tar -C "$second"
first="$first/arda"
second="$second/arda"
make -C "$first" -j2 REPRODUCIBLE=1 all > "$root/first-build.log" 2>&1
make -C "$second" -j2 REPRODUCIBLE=1 all > "$root/second-build.log" 2>&1
build=build/blas0-lapack0-sanitize0-repro
for artifact in arda libarda.a libarda.so; do
    cmp "$first/$build/$artifact" "$second/$build/$artifact"
    sha256sum "$first/$build/$artifact"
done
make -C "$first" REPRODUCIBLE=1 install DESTDIR="$root/stage" PREFIX=/arda-prefix
prefix="$root/relocated prefix"
mv "$root/stage/arda-prefix" "$prefix"
make -C "$first" -j1 REPRODUCIBLE=1 test-install
runner="$first/docs/reviews/evidence/validation-scripts"
python3 "$runner/developer_workflows_002.py" --repository "$first" --prefix "$prefix" --scratch "$root/workflow"
python3 "$runner/replay_transfer_002.py" replay "$prefix/bin/arda" /review/debian-bundle
python3 "$runner/replay_transfer_002.py" record "$prefix/bin/arda" "$root/ubuntu-bundle" --matrix "$first/examples/imladris/heat_matrix.mtx"
if python3 -c 'import ipykernel, jupyter_client, psutil' 2>/dev/null; then
    JUPYTER_RUNTIME_DIR="$root/jupyter" ARDA_BIN="$prefix/bin/arda" PYTHONPATH="$first/tests" python3 -m unittest notebook_imladris -v
else
    printf 'Ubuntu notebook skipped because optional Jupyter Python packages are absent.\n'
fi
printf 'UBUNTU_REPLAY_BUNDLE='
tar -C "$root/ubuntu-bundle" -cf - . | base64 -w0
printf '\n'
