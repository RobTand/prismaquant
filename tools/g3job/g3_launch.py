#!/usr/bin/env python3
"""Launch a G3 score or a staged range check in the PACT container.

For scoring, supply the TR3 census, unit manifest and output directories.
Pass --exl3-dir when the selected manifest picks read EXL3 weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prismaquant import pact_campaign_container

IMAGE = "prismaquant-glm-producer:content-qualified-20260908"
IMAGE_CONTENT = "eb8592abd71390231b49aba119e36f02ad91ea867b06df1c67af3833004d07bd"

p = argparse.ArgumentParser(description=__doc__)
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--arm")
g.add_argument("--arms", help="comma-separated arms for one multi-arm source pass (null first)")
g.add_argument('--reader-smoke', help='JSON for one staged-range CUDA correctness smoke; no quality arm')
p.add_argument("--run-tag", default="cold1")
p.add_argument("--manifest-sha256")
p.add_argument("--manifest-name", default="unit_manifest_v3.json")
p.add_argument("--manifest-root")
p.add_argument("--census-root", help="TR3 panel, reference binding and teacher directories")
p.add_argument("--exl3-dir")
p.add_argument("--output-root", required=True)
p.add_argument("--source-preparation")
p.add_argument("--source-preparation-sha256")
p.add_argument("--read-plan", help="the application read plan (data manifest v2) bound to the staged manifest")
p.add_argument("--read-plan-sha256")
args = p.parse_args()
if not args.reader_smoke and not (args.manifest_sha256 and args.manifest_root and args.census_root):
    p.error("a scorer requires --manifest-sha256, --manifest-root and --census-root")

HOST = os.uname().nodename
name = ("reader-smoke" if args.reader_smoke else "multi" if args.arms else args.arm) + "-" + args.run_tag
runs = Path(args.output_root)
for d in ("tmp", "cache", "hf-cache", "torch-cache"):
    (runs / d).mkdir(parents=True, exist_ok=True)
if (runs / name).exists():
    raise SystemExit(f"{runs / name} exists; refusing to overwrite a run")
for a in (args.arms.split(",") if args.arms else []):
    if (runs / f"{a}-{args.run_tag}").exists():
        raise SystemExit(f"{runs / (a + '-' + args.run_tag)} exists; refusing to overwrite a run")
if not args.reader_smoke:
    (runs / f"staging-{name}").mkdir(exist_ok=False)

mounts = [("/mnt/shared/models/GLM-5.3-Flash-BF16", "/source")]
if not args.reader_smoke:
    census = Path(args.census_root)
    mounts += [
        (str(census / "tr3-teacher-inputs-01"), "/panel"),
        (str(census / "exl3-first-artifact-01"), "/binding"),
        (str(census / "tr3-teacher-04/artifact"), "/teacher1"),
        (str(census / "tr3-teacher-exl3ref-01/artifact"), "/teacher2"),
        (args.manifest_root, "/g3in"),
    ]
    if args.exl3_dir:
        mounts.append((args.exl3_dir, "/exl3"))
    if args.source_preparation:
        from g3_prepared_source import read_prepared_source_json
        read_prepared_source_json(args.source_preparation, args.source_preparation_sha256)
        root = str(Path(args.source_preparation).resolve().parent)
        mounts.append((root, root))
spec = {"container": {"image": IMAGE, "content_sha256": IMAGE_CONTENT,
                      "mounts": [{"source": s, "target": t, "readonly": True} for s, t in mounts]
                      + [{"source": str(runs), "target": "/out"}]},
        "env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PRISMAQUANT_LAYER_READ_THREADS": "4", "PRISMAQUANT_RELEASE_SOURCE_PAGES": "1",
                "PRISMAQUANT_DETERMINISTIC": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "TRITON_CACHE_DIR": "/tmp/triton", "PRISMAQUANT_TMPDIR": "/out/tmp", "TMPDIR": "/out/tmp",
                "XDG_CACHE_HOME": "/out/cache", "HF_HOME": "/out/hf-cache", "TORCH_HOME": "/out/torch-cache",
                "G3_PQ_ROOT": "/workspace"}}
from g3_residency import container_contract
staged_mounts, staged_env = container_contract()
spec["container"]["mounts"].extend(staged_mounts)
spec["env"].update(staged_env)
spec["env"]["G3_HOST_MOUNTS"] = json.dumps({target: source for source, target in mounts})
if staged_mounts:
    from g3_residency import launch_read_plan
    if not args.read_plan or not args.read_plan_sha256:
        p.error("a staged run requires --read-plan and --read-plan-sha256")
    read_plan_path = runs / f"{name}.read-plan.json"
    with read_plan_path.open("x") as stream:
        json.dump(launch_read_plan(args.read_plan, args.read_plan_sha256), stream, separators=(",", ":"))
    spec["env"]["G3_READ_PLAN"] = f"/out/{read_plan_path.name}"
if "PRISMAQUANT_DEV_MODE" in os.environ:
    spec["env"]["PRISMAQUANT_DEV_MODE"] = os.environ["PRISMAQUANT_DEV_MODE"]
if args.reader_smoke:
    cmd = ['python3', '/workspace/tools/g3job/g3_residency_smoke.py', '--spec', args.reader_smoke,
           '--out', f'/out/{name}.json']
else:
    cmd = ["python3", "/workspace/tools/g3job/g3_offline_decoded_kl.py",
           "--run-tag", args.run_tag, "--out", f"/out/{name}",
           "--manifest", "/g3in/" + args.manifest_name, "--manifest-sha256", args.manifest_sha256]
    if args.exl3_dir:
        cmd += ["--exl3-dir", "/exl3"]
    cmd += (["--arms", args.arms, "--decode-threads", "3"] if args.arms else ["--arm", args.arm]) + [
            "--model", "/source",
            "--panel", "/panel/final_panel_handoff.json", "--arrays-root", "/panel/arrays",
            "--reference-binding", "/binding/root-bf16-upstream-source-binding.json",
            "--reference-binding-sha256", "23370e25f6b42e316f72d6cbc8f3f5747a65705b388c910da93545f487edc0fa",
            "--source-derivative-json", "/panel/original-execution.json",
            "--source-derivative-sha256", "38e0b9de817f645c4bec37c0d4a3e58baecccb040f5718dc069a72c7385a0bed",
            "--offload-folder", f"/out/staging-{name}", "--cache-headroom-gb", "12",
            "--teacher", "/teacher1",
            "--teacher-sha256", "1cc798a32a3457f996e859f778fe61fd987561b91490fe2953b698457ea747ae",
            "--teacher2", "/teacher2",
            "--teacher2-sha256", "da595505a3e9a2bcced69bde1f156f71b62f43571b1797cede21d12f4b9c423b"]
    if args.source_preparation:
        cmd += ["--source-preparation", args.source_preparation,
                "--source-preparation-sha256", args.source_preparation_sha256]

launch = {"g3_launch": name, "host": HOST, "spec": spec, "cmd": cmd}
launch_path = runs / f"{name}.launch.json"
launch_path.write_text(json.dumps(launch, indent=1))
print(json.dumps(launch), flush=True)
from g3_pq_policy.dev_mode import dev_mode_enabled, seal_check
if dev_mode_enabled():
    # The adapter still observes/publishes the actual image digest. Only its
    # recorded-versus-running image seal is converted to the central stamp.
    expected_image = spec["container"].pop("content_sha256")
    original_image_digest = pact_campaign_container.image_content_sha256
    def image_metadata(inspected):
        actual = original_image_digest(inspected)
        seal_check("producer image content", expected_image, actual, where="G3 launch",
                   refusal=RuntimeError(f"container image content differs for {IMAGE!r}: "
                                        f"expected {expected_image}, observed {actual}"))
        return actual
    pact_campaign_container.image_content_sha256 = image_metadata
raise SystemExit(pact_campaign_container.main(["--spec", json.dumps(spec), "--"] + cmd))
