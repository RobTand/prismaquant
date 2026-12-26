# Completed architecture-refactor tooling

These scripts record the October 14–16 refactor and its Unicode and
idempotence tests. Use commit `5af6092384f4567472c5165b15e2e716cb87f39a`
for the complete original tools. Do not run these scripts on the current
package layout.

The refactor used `tools/freeze_refactor_checkout.py` to capture edited
sources before submission. The tests in `tests/test_refactor_source_capture.py`
check that it rejects source files with merge conflicts.

The native-render comparison driver moved here after the codec review fixes.
Its archived bytes are from `dfad64a185`; that version uses the explicit lever
and public codec interfaces. The original pre-review driver remains available
at `5af6092384`. Permanent native-render tests now cover the codec boundary,
recorded fused globals and exported-cache parity directly.
