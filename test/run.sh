#!/bin/sh
# Run test programs in parallel, and print a line for each of them.
# SPDX-License-Identifier: MIT
#
#   run.sh DEVICE PROGRAMS...
#
# JOBS is the number of programs at once, at most 4 without it.  The output of
# failed programs and of skipped tests follows at the end.

# Check what the passes of the compiler do.
export YOPI_VERIFY="${YOPI_VERIFY-1}"

device=$1
shift

out=$(mktemp -d "${TMPDIR:-/tmp}/yopi-test.XXXXXX") || exit 1
trap 'rm -rf "$out"' EXIT
trap 'exit 1' HUP INT TERM

# Run all programs that no other worker has taken.
worker() {
    for program in "$@"; do
        name=${program##*/test-}
        mkdir "$out/$name" 2>/dev/null || continue

        start=$(date +%s)
        if "$program" "$device" >"$out/$name/log" 2>&1; then
            result=ok
        else
            result=FAILED
            : >"$out/$name/failed"
        fi

        if grep '^skipped' "$out/$name/log" >"$out/$name/skipped"; then
            result="$result, $(wc -l <"$out/$name/skipped" | tr -d ' ') skipped"
        fi

        printf '%-8s %3ds  %s\n' "$name" $(($(date +%s) - start)) "$result"
    done
}

jobs=${JOBS:-4}
while [ "$jobs" -gt 0 ]; do
    worker "$@" &
    jobs=$((jobs - 1))
done
wait

status=0
for program in "$@"; do
    name=${program##*/test-}

    if [ -e "$out/$name/failed" ] || [ ! -e "$out/$name/log" ]; then
        printf '\n%s:\n' "$name"
        cat "$out/$name/log"
        status=1
    elif [ -s "$out/$name/skipped" ]; then
        printf '\n%s:\n' "$name"
        cat "$out/$name/skipped"
    fi
done

exit $status
