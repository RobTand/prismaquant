# Add a worker or relay

Use an existing Linux host. Keep the GPU, SQLite databases, input files and
result storage on hardware you control. Use the cloud only for coordination
within a free plan. Stop at the free limit. Do not enable paid overflow.
No command below provisions a cloud service.

## Prepare the host

Install Docker or Podman, Bash, Python 3, curl, flock and Cosign 3 from
approved sources. Use the signed release catalog and its adjacent
`deploy-catalog.json.sigstore.json` bundle. The default URL selects the latest
release. Use `--catalog /path/to/deploy-catalog.json` to pin a release.
The installer checks the workflow identity and the platform image digest.
It has no build fallback. A missing catalog or signature stops installation.

The release workflow enables the new image jobs only for a public repository
with `PQ_FREE_PUBLIC_RELEASE=true`. Leave it unset unless all registry packages
are public and release distribution fits the free allowances. This switch
does not set a provider spending limit.

## Worker

Use a supported NVIDIA driver and container runtime on amd64 or arm64.
Podman needs NVIDIA CDI. AMD needs amd64, the amdgpu driver, KFD and a
render device. Enable unprivileged user namespaces. On AppArmor systems,
select an approved profile with `PQ_APPARMOR_PROFILE`. The supervisor uses
the host PID namespace and unmasked system paths for GPU accounting.
The child uses a separate network namespace. Run only on a dedicated host.

1. Copy `deploy/worker/pq-worker.json.example` to
   `/etc/prismaquant/pq-worker.json`. Give UID 65532 read access.
2. Pin the controller public key, `controller_origin` and `meter_origin`.
   The worker reads weights directly from Hugging Face by default. To use a
   fleet mirror, set `input_origin` to an HTTPS server that supports byte
   ranges at `/<repo>/resolve/<commit>/<file>`. The worker reads the numeric
   contract from `<controller_origin>/v2/contracts/<sha256>` unless you set
   `contract_origin`. Use a separate local staging server for sidecars and
   results. Keep the worker disabled if only a paid data path is available.
   For an approved VPN or LAN pilot, set `allow_private_fleet_origins` to
   JSON `true`. The default is `false`. TLS certificate checks always apply.
   Hugging Face addresses must always be public. The default `trust_class`
   is `PUBLIC_VOLUNTEER`. Only a preauthorized remote fleet worker can use
   `TRUSTED_REMOTE_FLEET`. Public enrollment cannot grant fleet access.
3. Review the campaign, temperature, power and per-session transfer limits.
   Add only approved campaign IDs to `consent.campaigns`. The command line
   cannot grant consent.
4. Run the following commands in the assigned GPU allocation on a fleet host.

```sh
deploy/pq-deploy worker --device 0 --preflight-only --flux-job
deploy/pq-deploy worker --device 0 --campaign example --flux-job
```

Preflight checks the sandbox, driver, memory domain, encoder ABI and codebook.
It does not enroll. A Flux launch reports `STAGED` and leaves both deployment
pointers unchanged. The installer saves each configuration in a private
deployment directory. Each container reads its own read-only snapshot.
Run the installer again to apply edits. If a detached upgrade fails, the
installer restarts the previous container and checks its readiness. The
upgrade exits with an error even if recovery succeeds.

A normal start creates a private seed for each GPU in
the state volume. Keep this volume on restart. The worker saves the signed
consent and the full campaign binding before enrollment. A changed binding
requires a new campaign ID and local approval. A shared memory device has
zero host spill. Use `--runtime podman` to select Podman.
For a dedicated volunteer machine outside the fleet, omit `--flux-job`.
The optional systemd unit reads `PQ_RUNTIME` and `GPU_DEVICE_NUM` from
`/etc/prismaquant/deploy.env`. It runs the installer with `--foreground`,
waits for the container to exit and restarts it after a failure. Readiness
requires a fresh signed relay time sample. After a restart, the worker checks
the saved lease before it requests new work. Keep the private progress files
with the seed. For NVIDIA Compose, set `PQ_CLIENT_VERSION` to the verified
release version.
Use the installer for AMD. Use `--rollback` on the same host and device to
verify and restore the previous release, configuration and campaign override.
An explicit `--campaign` takes precedence. Rollback does not
revert stored data. Keep the deployment state directory private and intact.

## Relay

The relay requires the control plane in #6646. Set `PQ_RELAY_CONFIG` to
a local JSON file with `controller_public_key`, approved `bindings` and
`db_path` set to `/var/lib/prismaquant/relay/relay.db`. Give UID 65532
read access. Keep signing keys off the relay. Run `deploy/pq-deploy relay
--preflight-only`, then `deploy/pq-deploy relay`. Terminate HTTPS at a
trusted proxy on the same host. Forward only from that proxy to loopback
port 8443 over HTTP. Configure cloudflared to supply `X-Forwarded-Proto: https`
and the client address. Uvicorn trusts the bridge gateway only. Compose
reserves `172.31.254.0/29` and uses gateway `172.31.254.1`. The installer
creates the dedicated bridge `pq-relay-net` and checks both values. Remove
`PQ_CONTROLLER_PUBLIC_KEY_HEX` and `PQ_RELAY_PORT` before launch. Check
`/healthz` before you admit traffic.

## Fleet qualification

Run `python3 tools/qualify_fleet_host.py measurements.json --output evidence`
on saved measurements. Use a fresh directory for each generation.
Supply the host, platform, device, GPU count (`gpus`), `shares_per_gpu`,
`cores`, `memory_gib`, `device_bytes`, `host_bytes`, `uma`, `scratch`
(root and filesystem) and `qualifications`. Include `shared_memory_gib` on
UMA. Each role needs `numeric_class`, measured relative `rate`, an image
pinned by digest and the exact `kernel`. For a different numeric class,
include measured `parity` with `device`, `compared` and `different`.
The tool verifies the evidence and prints the eligibility pin for the DAG.
It does not run a benchmark or submit a job.

## BOINC pilot

BOINC is off by default. Only `pq-deploy boinc` starts the project.
Use a separate BOINC host in a time-limited Flux allocation. Supply the
qualified `BOINC_SERVER_REPOSITORY`, `BOINC_SERVER_SHA256`, `BOINC_PUBLIC_ORIGIN`,
`BOINC_CODE_SIGN_SHA256` and distinct `MARIADB_PASSWORD` and
`MARIADB_ROOT_PASSWORD` values through the local secret manager.
Provision `pq_boinc_upload_private` offline with the upload key pair and
the public code-signing key. Keep the signing key offline. The qualified
image must include the project tree and the BOINC SQL files under
`/home/boincadm/boinc/db`. Run `deploy/pq-deploy boinc --preflight-only`,
then `deploy/pq-deploy boinc`. The installer initializes an empty database
and refuses a conflicting project configuration. Install the offline-signed
static application with the existing BOINC release procedure before attachment.
Preflight checks the upload keys, public key fingerprint and SQL files inside
the pinned server image. It does not start the database.

Keep the installed BOINC client state in `/var/lib/prismaquant/volunteer`.
The work slot supplies only the signed offer bundle and GPU assignment.

- `client.json` holds the controller public key, HTTPS origins, device records,
  probe, client version and transfer limit.
- `worker.seed` holds the private 32-byte seed. Set mode 0600.
- `inputs/<manifest-sha256>.json` holds the input manifest.
- `consent/<binding-sha256>.json` holds the signed campaign consent.
- `contracts/<contract-sha256>` holds the numeric contract bytes.
- `controller_clock.json` holds `boot_id`, `utc_s` and `boottime_s`. Refresh it
  after each reboot.
- `progress/` holds the rate journal. If the relay does not supply the tokens,
  provision `tokens/<lease-sha256>.json` in the same private state directory.
