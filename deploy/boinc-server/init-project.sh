#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../boinc"
runtime=${1:-docker}
: "${FLUX_JOB_ID:?BOINC requires a time-limited Flux job}" "${BOINC_PUBLIC_ORIGIN:?Set the HTTPS origin}"
: "${MARIADB_PASSWORD:?Set the project password}" "${MARIADB_ROOT_PASSWORD:?Set the administrator password}"
[[ $MARIADB_PASSWORD != "$MARIADB_ROOT_PASSWORD" && $BOINC_SERVER_SHA256 =~ ^[a-f0-9]{64}$ ]]
[[ $BOINC_CODE_SIGN_SHA256 =~ ^[a-f0-9]{64}$ && $BOINC_PUBLIC_ORIGIN =~ ^https://[a-zA-Z0-9.-]+(:[0-9]+)?$ ]]
compose=("$runtime" compose -f docker-compose.boinc.yml)
"${compose[@]}" config --quiet
"$runtime" volume inspect pq_boinc_upload_private >/dev/null
echo "VERIFIED ${SECONDS}s"
checks='
    cd /run/boinc/keys
    test -s upload_private
    test -s upload_public
    echo "'"$BOINC_CODE_SIGN_SHA256"'  code_sign_public" | sha256sum --check
    test -s /home/boincadm/boinc/db/schema.sql
    test -s /home/boincadm/boinc/db/constraints.sql
'
if [[ ${2:-} ]]; then
    # Do not mount or create project and database volumes during inspection.
    "$runtime" compose -f - run -T --rm --no-deps --entrypoint sh server -ec "$checks" <<'YAML'
name: pq-boinc-check
services:
  server:
    image: ${BOINC_SERVER_REPOSITORY}@sha256:${BOINC_SERVER_SHA256}
    read_only: true
    network_mode: none
    volumes: [upload_private:/run/boinc/keys:ro]
volumes:
  upload_private: {external: true, name: pq_boinc_upload_private}
YAML
    echo "READY ${SECONDS}s"
    exit
fi
for volume in pq_boinc_project pq_boinc_database; do
    "$runtime" volume inspect "$volume" >/dev/null 2>&1 || "$runtime" volume create "$volume"
done
server=("${compose[@]}" run -T --rm --no-deps --entrypoint sh server -ec)
python3 - <<'PY' | "${server[@]}" "$checks"'
    cd /home/boincadm/project
    umask 077
    mkdir -p upload download apps log_pqboinc
    tmp=$(mktemp .config.XXXXXX)
    trap "rm -f $tmp" EXIT
    cat > "$tmp"
    if test -e config.xml; then cmp "$tmp" config.xml; else ln "$tmp" config.xml; fi
'
import os, sys
from pathlib import Path
from xml.sax.saxutils import escape
template = Path("project_config.xml").read_text()
sys.stdout.write(template.replace("REPLACE_WITH_OFFLINE_FINGERPRINT", os.environ["BOINC_CODE_SIGN_SHA256"])
                 .replace("https://boinc.example.org", os.environ["BOINC_PUBLIC_ORIGIN"])
                 .replace("REPLACE_WITH_PROJECT_DB_PASSWORD", escape(os.environ["MARIADB_PASSWORD"])))
PY
trap '"${compose[@]}" stop' EXIT
"${compose[@]}" up -d --wait mysql
database() {
    "${compose[@]}" exec -T mysql sh -ec 'MYSQL_PWD=$MARIADB_PASSWORD exec mariadb -N -u "$MARIADB_USER" "$MARIADB_DATABASE"'
}
if [[ $(database <<< "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema=DATABASE()") == 0 ]]; then
    "${server[@]}" 'cat /home/boincadm/boinc/db/schema.sql /home/boincadm/boinc/db/constraints.sql' | database
fi
database <<< "SELECT id FROM workunit LIMIT 0; SELECT id FROM result LIMIT 0;"
"${compose[@]}" up -d --wait server
echo "READY ${SECONDS}s"
"${compose[@]}" wait server
