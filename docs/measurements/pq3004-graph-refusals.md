# PQ #3004 graph receipt population checks

The issue has one acceptance item that covers the O1 and O4 refusal cases.

The checks require the producer to verify the entire population in each arm. A true equality flag alone cannot establish coverage.

| Check | `origin/main` at `7a58d7ef4` | Evidence in this change |
| --- | --- | --- |
| O1. Refuse a graph pass with short integer counts. | PARTLY. `tests/test_graph_shipcard_numerical.py::test_shared_rule_rederives_numerical_and_replay_refusals[incomplete_population]:64` removes a pass. `[forged_equal]` reduces membership only. | `tests/test_graph_shipcard_numerical.py::test_shared_rule_refuses_truncated_population[graph]:25` reduces both counts and checks the population refusal. |
| O4. Refuse a truncated eager population. | NOT COVERED. | `tests/test_graph_shipcard_numerical.py::test_shared_rule_refuses_truncated_population[eager]:25` reduces both eager repeat counts and checks the population refusal. |
| Shared verification | The consumer checks the producer verdict. | Reject an unavailable verifier. |

Each test preserves the original `equal` verdict and updates both receipt digests.
In the original verifier, replace `for arm in eager + graph:` with
`for arm in eager:` for `[graph]`, or `for arm in graph:` for `[eager]`.
The graph mutation returns a verdict refusal instead of a population refusal.
The eager mutation accepts the receipt.

Require zero skipped nodes. Use one CPU worker and a 1 GiB memory budget.
Flux CPU job `f3cxPmN6GwH` at `678b915a5` passed 74 tests with zero skips. The static check exited 0. The mutation review used source inspection only.
