# PrismaGraph guard source (#3015)

## Verified in the repository

- Scanner: [prismaquant/vendored/tautology.py](../../prismaquant/vendored/tautology.py).
- Git blob: `3f2c21d0ad75fe7f8c67bf375a857d5b2a552f76`.
  The scanner bytes match the blob in the [design record](../design/static_tautology_guard.md).
- Contract: [SB156-static-tautology-guard.md](SB156-static-tautology-guard.md).
  This copy omits one host path from the prototype command.
  The receipt does not identify the host. It identifies the PrismaGraph prototype environment.
- Guard source delivery owner: unknown. The contract assigns vendoring to each project.
  Neither the contract nor the design record names a person to deliver the source.

## Upstream provenance (unverified outside the repository)

- The design record identifies [the scanner at `b905a80d838bb3d743be29889f54e8567bbc12cf`](https://github.com/RobTand/prismagraph/blob/b905a80d838bb3d743be29889f54e8567bbc12cf/prismagraph/tautology.py).
- The design record reports no contract at that revision or on upstream main on 2026-10-28.
  Issue #3015 also reports that the inspected snapshots and two public routes did not supply the artifacts.
  Neither report establishes current availability.
- The shared GitHub receipt identifies [the contract at `0f47031b1a112f65383cbce10797e47d1b7078e6`](https://github.com/RobTand/prismagraph/blob/0f47031b1a112f65383cbce10797e47d1b7078e6/docs/prismagraph/bootstrap/contracts/SB156-static-tautology-guard.md).
  The TL3b CPU box did not fetch either file from upstream.
  The copy preserves the receipt text except for the host path.
  The outside claims in the contract are unverified.

## Contract receipt

On the TL3b CPU box, the read-only Paperclip evidence store contains `github-evidence.json`.
The receipt is in run `PRI-53` for principal `13cf3d11-3515-4e61-96a7-c20d68a89b1b`.
Receipt SHA-256: `b80ab79b930038cb7eea2982e3a94327290fbc379fa16060c8486d0f7dbeed01`.
In `upstreamContract.content[0].text`, the embedded resource URI names the contract revision and path above.
The resource has 7,849 UTF-8 bytes and Git blob `0e877a6fef29f3794903e2cbb6121502e126e89a`.
Its SHA-256 is `e10bf0fcf5f9a9373b06c5e6f83742a04d3e85db7ec62eda3c37e89c6f3ac512`.
The copy matches the resource except for the host path.
The SHA-256 values of the bytes before and after the path are:

- Contract part 1 SHA-256: `1b5965396b1f4ffd06197563b34f9273b9d35d4ac94d283b0f2216caf7317a52`.
- Contract part 2 SHA-256: `105a4081830ea86b5e443b890dc7c1d8e92a8278dacd696f2fd504920c609978`.

The scanner and an authorized contract source are available.
The public contract copy is not byte-identical to the original because of the host path rule.
The missing-source fallback for prismaquant#2997 does not apply.

Check routing from #3015: “Run any required development checks through PrismaBuild at priority -10.”
