#!/usr/bin/env bash
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$dir/conexo" ]]; then
    make -C "$dir" -j4 >&2
fi
if [[ -d "$dir/tools/syzygy" ]]; then
    exec "$dir/conexo" --cnx6 --syzygy "$dir/tools/syzygy" "$@"
fi
exec "$dir/conexo" --cnx6 "$@"
