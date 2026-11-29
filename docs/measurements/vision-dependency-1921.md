# Full-gamut vision acceptance dependency for #1921

Publication on #1921 is pending. Keep #1921 open until qualified receipts are available.
Accepted A8S source-native BF16 parity is unchanged.

**Missing arm: PrismaQuant qualification for full-gamut vision.**
#2812 reports that the supplied PrismaQuant TrustLadder environment has CPU-only torch.
It reports no CUDA, vLLM, Docker, or checkpoint-dependent checks in that environment.
The reported environment cannot produce the required receipts.
#2812 also reports that inspected main has the roster and measured allocator plumbing.
These reports are unverified. Source inspection and CPU fixtures do not establish
complete capture, an admitted panel, original-wire byte equivalence, or served quality.
Tessera's separate GPU test arm neither supplies the missing arm nor authorizes this work.

The existing owner decision must authorize future qualification. This note authorizes
no GPU run, model download, benchmark, or admission change. It adds no CPU implementation
or child campaign. Preserve the independent producer, export, and runtime gates and the
GLM source-precision pin. Tessera main support does not replace the PrismaQuant pin.

## Required evidence in the original measurement scope

Reuse the separately owned #1271/#2772 evidence for rows 1–3 of the
[pending evidence index](../design/pending_gpu_1921.md). Do not duplicate MTP qualification.
The row numbers below follow #2812's scope, which includes capture before the panel.

4. Complete real visual and merger Fisher, Hessian, and activation capture.
   Compare requested, live, and measured coverage. Record residency and the disposition of out-of-memory cases.
5. A legal per-shape Tessera rung panel at the exact PrismaQuant pin.
   Record quality, cost, serialized bytes, and runtime for each admitted cell.
   Distinguish measured, refused, and pending cells.
   Bind the panel to the exact Tessera commit and packaged runtime contract SHA-256.
6. Selected original-wire cache, export, and full-artifact witnesses.
   Record exact source, name, shape, recipe, and byte identities and complete selected coverage.
   Show unchanged wire bytes and reconcile the full artifact's byte count.
7. Recognition by the pinned plugin and correct mixed-rung behavior on supported tensor parallelism (TP).
   Supply a matched multimodal BF16/EXL3 serving A/B with served quality and speed evidence.

Bind all rows to shared immutable calibration, source, processor, and configuration identities.
Use approved pass bars. Actual identities, tolerances, receipts, and approvals remain pending.
For any performance, residency, or cost claim, retain before/after in-process profiles and
aligned Netdata from both boxes. Include GB10 completed work per joule and power-envelope evidence.

Run any required GPU or served validation through a Flux job; CPU checks alone do not establish serving or numerical qualification.
Keep the exact original measurement scope. This route applies only after authorization.

## #2812 hold

#2812 reports PR references #2845 and #3156. These references are unverified.
Keep #2812 open until the PR owner or readiness lead resolves both references.
