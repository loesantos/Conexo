#!/usr/bin/env bash
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$dir/conexo" ]]; then
    make -C "$dir" -j4 >&2
fi
exec "$dir/conexo" --cnx5 "$@"
