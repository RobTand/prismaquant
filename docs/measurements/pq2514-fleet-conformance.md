# #2514: Fleet CPU conformance

- PrismaQuant revision at the run: `ebaa30df93d382857f4df5e2da879f3a45ae15f8`.
- Worker hostname: `sparky`.
- Interpreter: the Python of the supplied aarch64 TL3b worker virtual environment (CPython 3.12.3).
- Packages: Torch `2.15.0+cpu`, Transformers `5.16.1`, Tessera Quant `0.1.0`.
- The supplied TL3b worker environment includes pinned Tessera.
  The development pin is `e89757b9e39866dd253ca76215c112226724921f` (`TESSERA_DEV_PIN_COMMIT`).
- Pin identity: `installed_runtime_snapshot().sha256` of the installed Tessera package is
  `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`.
  This digest is equal to `TESSERA_DEV_PIN_CONTRACT_SHA256`, the reviewed contract digest of the pin.
- Limit: the install metadata gives a local directory source with no VCS commit.
  That source directory was not present at the run. Thus the run cannot show the Tessera commit directly.
  The digest identifies the contract bytes, not the installed commit.

## Command

The command selects the full conformance file with the original CPU marker filter.

```sh
python -m pytest -q -rxXs -o junit_family=xunit1 -m 'not integration and not slow' --junitxml "$TL3B_OUT/conformance.xml" tests/test_profile_detection_and_calibration.py tests/test_spec_match_profile.py tests/test_name_projection.py tests/test_model_profile_conformance.py > "$TL3B_OUT/pytest.log" 2>&1
```

## Result

Pytest exited with code 0. The JUnit report gives these counts by file:

| File | Passed | Skipped | Expected failures | Failures or errors |
| --- | ---: | ---: | ---: | ---: |
| `tests/test_model_profile_conformance.py` | 323 | 12 | 1 | 0 |
| `tests/test_name_projection.py` | 31 | 0 | 0 | 0 |
| `tests/test_profile_detection_and_calibration.py` | 8 | 0 | 0 | 0 |
| `tests/test_spec_match_profile.py` | 430 | 0 | 0 | 0 |

`tests/test_model_profile_conformance.py::test_fused_group_is_self_consistent_on_cpu[Glm5NextProfile]` passed.
The 12 existing skips cover the default profile and documentation or parse-time fields.
The existing expected failure is `test_every_serving_spec_field_has_a_reader[RuntimePackageSpec.module]`.
The marker filter deselected 60 cases in the combined run.

Run outputs: `$TL3B_OUT/pytest.log` and `$TL3B_OUT/conformance.xml`.
The pytest log gave 792 passed, 12 skipped, 60 deselected and 1 xfailed for the combined run.
This run gives CPU evidence only.
It does not qualify GPU or served behavior.
