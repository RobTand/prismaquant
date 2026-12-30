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
2. Pin the controller public key and HTTPS origins. Route
   `/v2/contracts/<sha256>` and `/<repo>/resolve/<commit>/<file>` to a
   range-capable HTTPS server on your hardware at `input_origin`. Use separate
   host names for storage, the relay and the meter. The relay supplies signed
   offers, UTC samples and input manifests. Use a self-hosted meter for sidecar reads and
   result uploads. Keep the worker disabled if only a paid data path is available.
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
`/etc/prismaquant/deploy.env`. The worker Compose file targets NVIDIA.
Use the installer for AMD. Use `--rollback` on the same host and device to
verify and restore the previous release and configuration. This does not
revert stored data. Keep the deployment state directory private and intact.

## Relay

The relay requires the control plane in #6646. Set `PQ_RELAY_CONFIG` to
a local JSON file with `controller_public_key`, approved `bindings` and
`db_path` set to `/var/lib/prismaquant/relay/relay.sqlite`. Give UID 65532
read access. Keep signing keys off the relay. Run `deploy/pq-deploy relay
--preflight-only`, then `deploy/pq-deploy relay`. Terminate HTTPS at a
trusted proxy on the same host. Forward only from that proxy to loopback
port 8443 over HTTP. Configure cloudflared to supply `X-Forwarded-Proto: https`
and the client address. Uvicorn trusts the bridge gateway only. Compose
reserves `172.31.254.0/29` and uses gateway `172.31.254.1`. The installer
reads the gateway from the runtime. Check `/healthz` before admitting traffic.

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
