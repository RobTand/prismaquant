#!/usr/bin/env bash
# After the READY probe, call write_serve_manifest NAME MODEL OUT [IMAGE] [BASE_URL].
# Use paths inside the container. Set OUT to a new file outside MODEL.

write_serve_manifest() {
  local name="$1" model="$2" out="${3:-}" image="${4:-vllm-node:latest}"
  local base_url="${5:-http://127.0.0.1:${PORT:-8000}}"
  if [[ -z "$out" ]] || ! docker exec "$name" python3 -P /repo/tools/prismaquant_source_bootstrap.py \
       run-tool serve-fingerprint write --out "$out" --image "$image" \
       --base-url "$base_url" --source-checkpoint "$model"; then
    echo "[serve] WARN could not write the serve manifest at ${out:-an unspecified output path}" >&2
  fi
}
