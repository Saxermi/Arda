#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo"
build="$(realpath "${1:-build/blas0-lapack0-sanitize0}")"
sanitized="${2:-0}"
fixtures="$script_dir/../reproductions"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
link=()
if [[ "$sanitized" == 1 ]]; then
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    export UBSAN_OPTIONS=halt_on_error=1
    link=(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie)
fi

printf 'Revision %s\n' "$(git rev-parse HEAD)"
cc --version | sed -n '1p'
uname -srm
"$build/arda" --version
sed '/interim = nil/d; s/nc.shape(result), len(controls)/nc.shape(result), len(controls), nc.shape(interim)/' \
    "$fixtures/runtime-managed-budget-recovery.arda" > "$scratch/retained.arda"
sed 's/range(1024)/range(30000)/; s/65536/1500000/g' \
    "$fixtures/runtime-managed-budget-recovery.arda" > "$scratch/large.arda"
for gc in normal stress; do
    options=()
    if [[ "$gc" == stress ]]; then
        options=(--gc-stress)
    fi
    printf '\nManaged limit and genuine over-cap control, %s GC\n' "$gc"
    timeout 10 "$build/arda" "${options[@]}" --gc-profile --max-vm-bytes=1150000 \
        "$fixtures/runtime-managed-budget-recovery.arda"
    report_status=0
    timeout 10 "$build/arda" "${options[@]}" --max-vm-bytes=1150000 \
        "$scratch/retained.arda" > "$scratch/retained.txt" 2>&1 || report_status=$?
    cat "$scratch/retained.txt"
    [[ "$report_status" == 1 ]]
    rg -q 'managed VM memory limit exceeded' "$scratch/retained.txt"
    printf '\nDense LU original fallback, %s GC\n' "$gc"
    timeout 10 "$build/arda" "${options[@]}" "$fixtures/runtime-linalg-budget-recovery.arda"
done
printf '\nLarger managed budget probe, normal GC\n'
timeout 10 "$build/arda" --gc-profile --max-vm-bytes=25000000 "$scratch/large.arda"
printf '\nExisting cleanup and ownership regressions\n'
ARDA_BIN="$build/arda" PYTHONPATH=tests python3 -m unittest -v test_linalg test_tensor_memory
printf '\nC ABI original and extended checks\n'
cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude "$fixtures/runtime-import-retry.c" \
    "$build/libarda.a" "${link[@]}" -lm -pthread -o "$scratch/import-retry"
cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude "$fixtures/runtime-host-tensor-allocation.c" \
    "$build/libarda.a" "${link[@]}" -Wl,--wrap=calloc -lm -pthread -o "$scratch/host-tensor-allocation"
cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude "$fixtures/runtime-cycle002-host-status.c" \
    "$build/libarda.a" "${link[@]}" -lm -pthread -o "$scratch/host-status"
cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude tests/host_allocation.c \
    "$build/libarda.a" "${link[@]}" -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc \
    -lm -pthread -o "$scratch/host-allocation-static"
(
    cd "$fixtures"
    timeout 10 "$scratch/import-retry"
)
timeout 10 "$scratch/host-tensor-allocation"
timeout 10 "$scratch/host-tensor-allocation" fail-copy
timeout 10 "$scratch/host-status"
timeout 10 "$scratch/host-allocation-static"

if [[ "$sanitized" == 0 ]]; then
    cc -std=c11 -Wall -Wextra -Wpedantic -DARDA_SHARED_FAULT_TEST -Iinclude \
        tests/host_allocation.c -L"$build" -larda -Wl,-rpath,"$build" -lm -pthread \
        -o "$scratch/host-allocation-shared"
    timeout 10 "$scratch/host-allocation-shared"
    ARDA_LIBRARY="$build/libarda.so" PYTHONPATH=tests:python python3 -m unittest -v \
        interop_python.HostTests.test_aborted_module_requires_a_new_vm_and_preserves_completed_dependencies
fi
