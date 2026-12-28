#!/bin/sh
# Build in a new release directory. Sign only pq_routed_encode with the dedicated offline key.
set -eu
export LC_ALL=C
src=$(dirname "$0")
out=${1:?Specify a new release directory}
mkdir "$out"
bin="$out/pq_routed_encode"
cc -static -O2 -Wall -Wextra -Werror -fstack-protector-strong "$src/pq_routed_encode_main.c" -o "$bin"
headers=$(readelf -W -l -S "$bin")
case "$headers" in
    *INTERP*|*DYNAMIC*) echo "Refuse a dynamic launcher" >&2; exit 1 ;;
    *LOAD*) ;;
    *) exit 1 ;;
esac
digest=$(sha256sum "$bin")
sed "s/\"sha256\": null/\"sha256\": \"${digest%% *}\"/" "$src/buda_app_manifest.json" > "$out/buda_app_manifest.json"
printf '%s\n' "$digest"
