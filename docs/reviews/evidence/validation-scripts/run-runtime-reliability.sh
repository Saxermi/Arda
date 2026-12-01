#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo"

build="${1:-build/blas0-lapack0-sanitize0}"
command_dir="$script_dir/../reproductions"
vm_byte_limit="${ARDA_RUNTIME_REVIEW_VM_BYTES:-1150000}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

report() {
    local title="$1"
    local status=0
    shift
    printf '\n%s\n' "$title"
    timeout 10 "$@" || status=$?
    printf 'Exit status %s\n' "$status"
    if (( status == 124 )); then
        exit "$status"
    fi
}

printf 'Revision %s\n' "$(git rev-parse HEAD)"
cc --version | sed -n '1p'
uname -srm
"$build/arda" --version
sed '/interim = nil/a\    collect()\n    collect()\n    print("after explicit collection", heap_bytes())' \
    "$command_dir/runtime-managed-budget-recovery.arda" > "$scratch/managed-budget-control.arda"

report 'Managed budget baseline' "$build/arda" \
    "$command_dir/runtime-managed-budget-recovery.arda"
report 'Managed budget with cap' "$build/arda" --max-vm-bytes="$vm_byte_limit" \
    "$command_dir/runtime-managed-budget-recovery.arda"
report 'Managed budget with cap and explicit collection' "$build/arda" \
    --max-vm-bytes="$vm_byte_limit" "$scratch/managed-budget-control.arda"
report 'Dense LU fallback and budget reuse' "$build/arda" \
    "$command_dir/runtime-linalg-budget-recovery.arda"
report 'Dense LU fallback and budget reuse under GC stress' "$build/arda" --gc-stress \
    "$command_dir/runtime-linalg-budget-recovery.arda"

if [[ -f "$build/libarda.a" ]]; then
    cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude "$command_dir/runtime-import-retry.c" \
        "$build/libarda.a" -lm -pthread -o "$scratch/import-retry"
    cc -std=c11 -Wall -Wextra -Wpedantic -Iinclude "$command_dir/runtime-host-tensor-allocation.c" \
        "$build/libarda.a" -Wl,--wrap=calloc -lm -pthread -o "$scratch/host-tensor-allocation"
    (
        cd "$command_dir"
        report 'Public C ABI module retry' "$scratch/import-retry"
    )
    report 'Public C ABI copy baseline' "$scratch/host-tensor-allocation"
    report 'Public C ABI copy with one injected allocation failure' \
        "$scratch/host-tensor-allocation" fail-copy
fi
