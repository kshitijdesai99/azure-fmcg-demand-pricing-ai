# Live Azure smoke-test evidence (`eastasia`)

All smoke resource groups listed below were deleted via `scripts/teardown.sh` and verified to have zero active resources. Subscription IDs have been sanitized to `<subscription-id>`.

## Verified live in Azure (`eastasia`)

| Component | Result | Evidence |
|---|---|---|
| Bicep IaC (`infra/main.bicep`) | `Succeeded` in `rg-fmcg-smoke-20261214ea3` | [bicep-outputs-eastasia3.json](bicep-outputs-eastasia3.json) |
| Synapse Spark batch 0 (`small` pool) | `Succeeded` | [synapse-submit.txt](synapse-submit.txt), [synapse-features-files.json](synapse-features-files.json) |
| AML `Standard_D4as_v4` pipeline (`kind_basil_z49kcv9zfp`) | `Completed` + scaled to zero | [aml-submit.txt](aml-submit.txt) |
| AML Model Registry (`fmcg-model` v1, `mlflow_model`) | Registered | [endpoint-eastasia3/model.json](endpoint-eastasia3/model.json) |
| Zero-resource teardown (`scripts/teardown.sh`) | `0` active resources across all runs | [teardown.txt](teardown.txt), [teardown-eastasia.txt](teardown-eastasia.txt), [teardown-eastasia2.txt](teardown-eastasia2.txt), [teardown-eastasia3.txt](teardown-eastasia3.txt) |

## Not live-deployed (verified locally)

- **Managed Online Endpoint (`Standard_D2as_v4`)**: `az ml online-endpoint create` in `rg-fmcg-smoke-20261214ea3` failed before deployment with `InferencingClientCallFailed` / `NotFound` and `RoleAssignmentExists`. `scripts/smoke-endpoint.sh` is verified via `bash -n` and a mock `az` trace; MLflow `pyfunc` scoring with `smoke-request.json` is verified locally.
- **Historical error records**: [bicep-error.txt](bicep-error.txt) (initial policy/region check), [policy-assignments.json](policy-assignments.json), and [bicep-outputs-eastasia2.json](bicep-outputs-eastasia2.json) (prior `RoleAssignmentExists` before `cpuRegistry` removal in `infra/main.bicep`).
