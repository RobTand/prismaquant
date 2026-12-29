# Off-LAN Coordination & Staging Deployment Guide (Zero-R2 Baseline)

Cloudflare is used **strictly for lightweight off-LAN coordination** (`relay.prismaquant.org`
tiny signed JSON over Zero Trust Free Tunnel + authoritative DNS) — never for compute,
model hosting, trusted LAN fleet runs (`/mnt/shared` NFS/RDMA has zero cloud dependency),
or bulk staging bytes.

> [!IMPORTANT]
> **R2 Upload Meter Worker (`meter.prismaquant.org`) is DEFERRED / NOT DEPLOYED for the
> `$0/mo` baseline.** Official Cloudflare billing documentation states that Cloudflare
> Spending Limits cover Workers and Durable Objects separately and **exclude R2**; alerts
> do not block usage, and R2 pay-as-you-go overages above the account-wide 10 GB-mo Free
> Tier have no provider hard cap. Off-LAN bulk staging instead uses the self-hosted
> `prismaquant/dag_federated_local_staging.py` service on fleet storage.

## Four-Path Traffic Map (Option 2 Baseline — Proposed, Not Yet Deployed)

| Traffic Path | Transport & Hostname | Cloud Cost / Terms | Notes |
|---|---|---|---|
| **Trusted LAN fleet** | `/mnt/shared` (NFS + 100 Gbps RDMA) + Flux | `$0` (0 bytes cloud) | No cloud dependency. |
| **Off-LAN coordination** | `relay.prismaquant.org` → 1 dedicated `cloudflared` tunnel → `http://127.0.0.1:8443` (`prismaquant-infra/cloudflare/relay.yml.in`) | `$0` base plan (`Zero Trust Free` advertised `$0 forever`, 50-user cap, App connector/tunnel included; does not override CDN terms or guarantee zero cost for other services) | Tiny signed JSON only (heartbeats, work offers, leases, completions). Never mount `/v2/upload` or `/v2/object` on port `8443`. |
| **Off-LAN base model weights** | Direct HTTP Range from Hugging Face | `$0` (0 bytes Cloudflare) | Verified by signed SHA-256 digests. |
| **Off-LAN bulk staging** | Self-hosted `prismaquant/dag_federated_local_staging.py` (default `127.0.0.1:8444`) backed by local ZFS (`storage_pool/pq-campaigns`). **Option 2 (current plan):** trusted remote nodes over WireGuard/Tailscale. **Future public option:** DNS-only (grey-cloud, non-proxied) direct TLS or a fixed-cap ingress VPS reverse proxy. | `$0` cloud storage/egress (local hardware, power, disk wear, and ISP bandwidth/caps are separate) | **Do NOT proxy bulk staging through Cloudflare Tunnel:** Cloudflare Tunnel published applications route through Cloudflare's CDN (`developers.cloudflare.com/tunnel/concepts/routing/`), and Cloudflare's Application Services CDN Terms (`cloudflare.com/service-specific-terms-application-services/`) restrict disproportionate large-file transfers on non-Enterprise CDN plans (plus Free enforces a 100 MB upload limit). |
| **Isolated BOINC server** *(deferred)* | `boinc.prismaquant.org` → `prismaquant-infra/cloudflare/boinc.yml.in` | Deferred | Separate host/VM; not deployed. |
| **Cloudflare R2 Upload Meter Worker** *(deferred reference)* | `meter.prismaquant.org` → `deploy/cloudflare/wrangler.toml` | Deferred (not deployed) | Retained as offline-validated reference (`wrangler deploy --dry-run` default & `--env free_tier`). |

## Self-Hosted Local Staging (`prismaquant/dag_federated_local_staging.py`)

### Implemented Controls vs. Documented Differences & Prerequisites

- **Implemented in local code (static-reviewed for defensive controls, functional correctness, wire compatibility, and test coverage — NOT vulnerability discovery or a comprehensive security audit):**
  - Keyless Ed25519 DSSE verification before body streaming, reservations, or disk writes; controller signing keys stay off the staging host.
  - Durable publication (`mkstemp` → file `fsync` → `os.replace` → `objects/` & `.tmp/` directory `fsync` → SQLite `BEGIN IMMEDIATE` `ready` commit) plus startup reconciliation of missing `ready`/`acked` files.
  - Explicit fail-closed CLI deployment modes (`tls_certfile`+`tls_keyfile` with `TLSv1_2` floor, loopback-only `trust_proxy_https=True`, or explicit `require_https=False`), TLS handshake socket/slot cleanup, default `127.0.0.1:8444` bind, 32 connection slots, 15s socket idle timeout, and CLI `reap_interval_s=60` default.
  - Pre-accounting `Range` validation across all 6 routes (`PUT`/`HEAD`/`LIST`/`ACK`/`REAP` rejected with `416`; `GET` strips leading zeros and enforces `<= 16` significant digits + JS `Number.MAX_SAFE_INTEGER` end and inclusive-length bounds).
- **Documented differences from `deploy/cloudflare/r2_upload_meter_worker.js`:**
  - **Duplicate `Range` headers:** Local staging rejects duplicate `Range` headers fail-closed with `400` (anti-smuggling header check) before accounting; the Worker uses Fetch `Headers.get()` where comma-combined duplicates fail its regex with `416`.
  - **Raw `Range` header length bounds:** Neither adapter enforces an in-app raw header length cap. Local `ThreadingHTTPServer` relies on Python stdlib `http.client._MAXLINE` (65,536 bytes); `LocalStagingASGI` relies on the external ASGI server/reverse proxy; the Worker relies on Cloudflare ingress limits.
  - **`LIST` pagination cursors:** Cursors are backend-specific opaque tokens; local staging emits `cursor: null` on the terminal page, whereas the Worker may omit an undefined cursor.
  - **Untested synthetic edge cases noted in review:** ASGI-adapter padded-range path, 5,000 leading zeros followed by a valid range value, oversized first operand alone, and acceptance at the exact `MAX_SAFE_INTEGER` numeric boundary.
- **Mandatory deployment prerequisites (not yet provisioned live):**
  - Isolated VLAN 10 DMZ VM (`br-dmz`) + firewall/VPN configuration (WAN-IP exposure depends on actual VPN/DNS/network config and is not established as zero).
  - External TLS reverse proxy with total request deadlines, header/body/connection limits, rate limiting, and `X-Forwarded-Proto` scrubbing at the trusted boundary (socket idle timeouts do not establish total request deadlines).
  - Private, ordinary staging directory on one filesystem with working `flock`/SQLite semantics, ZFS dataset quota leaving headroom for SQLite WAL/metadata, `systemd` resource limits, and monitoring.

## Offline Local Validation (Existing Tools Only)

```bash
# 1. Verify deferred Worker JS syntax (Node >= 20)
node --check deploy/cloudflare/r2_upload_meter_worker.js

# 2. Verify wrangler.toml syntax and fail-closed defaults
python3 -c '
import tomllib
from pathlib import Path
cfg = tomllib.loads(Path("deploy/cloudflare/wrangler.toml").read_text())
assert cfg["workers_dev"] is False and cfg["preview_urls"] is False
assert cfg["r2_buckets"] == [{"binding": "R2_STAGING", "bucket_name": "prismaquant-staging"}]
assert cfg["routes"] == [{"pattern": "meter.prismaquant.org", "custom_domain": True}]
print("WRANGLER_TOML_OK")
'
```

## Minimal Scoped Permissions (Only When Operator Explicitly Approves Live Tunnel Setup)

- **Never use Super Administrator keys.** Any future live coordination-tunnel step should use a least-privilege API token scoped solely to:
  - `Account → Cloudflare Tunnel: Edit`
  - `Zone (prismaquant.org) → DNS: Edit`
- Zero Billing, zero R2, and zero Workers permissions are needed for the zero-R2 coordination-only baseline. Preserve all 3 existing tunnels (`convocation`, `tl2-dl380g10`, `tunnel`).
