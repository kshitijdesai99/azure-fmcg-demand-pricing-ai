# Azure smoke-test infrastructure

Bicep deploys one disposable resource group with ADLS Gen2, Synapse built-in Serverless SQL and a three-node Spark 3.5 pool, and an Azure ML workspace with a one-node CPU limit. Spark pauses after ten idle minutes. AML training scales to zero after two idle minutes. AML uses its own flat-namespace storage, Basic ACR, Standard Key Vault and workspace-backed Application Insights. The lake accepts Entra authentication and the Synapse workspace accepts traffic from one operator IP.

## Cost and preflight

Retail observation on 14 December 2026 in East US, USD before tax. Estimated **USD 4.26** for one run, with **USD 10** allocated within the USD 25 project target. The East US Azure Compute SKU catalog shows no restrictions for the chosen DASv4 sizes. AML reported four available DASv4 cluster cores and 20 regional dedicated cores. Subscription-level cluster quota does not establish endpoint quota or deploy-time capacity. Reprice any change to region or SKU before approval.

| Meter | Run allowance | USD |
| --- | --- | ---: |
| Synapse Spark Small MemoryOptimized | 12 vCores × 60 minutes at 0.138/vCore-hour, including 15 minutes startup and 10 pause | 1.656 |
| Built-in SQL | Up to 5 GB processed at 5/TB | 0.025 |
| AML training, Linux Standard_D4as_v4 | One four-core node × 90 minutes including startup and idle at 0.192/hour | 0.288 |
| Managed endpoint, Linux Standard_D2as_v4 | One deployment × one two-core instance × 120 minutes at 0.096/hour | 0.192 |
| Hot LRS storage and operations | At most 20 GB across lake and AML storage for four hours, plus 0.75 operations allowance | 0.760 |
| Basic ACR | One day at 0.1666/day and up to 30 minutes of task CPU at 0.0001/second | 0.350 |
| Standard Key Vault | 10,000 operations at 0.03/10,000 | 0.030 |
| Log Analytics | Up to 0.25 GB at 2.30/GB | 0.580 |
| Disk and egress | 0.25 disk allowance and 0.13 for up to 1 GB egress | 0.380 |

Microsoft's East US retail API lists a zero general compute inference surcharge and a zero standard training vCPU surcharge. Allow four DASv4 endpoint cores including the upgrade reservation. Wait for training to scale down before endpoint creation. The Synapse SQL procedure in this directory sets a 1 TB daily fallback. The planned single small Parquet query has a 5 GB operating allowance. The fallback can be exceeded by a query already in progress. [Retail Prices API](https://learn.microsoft.com/rest/api/cost-management/retail-prices/azure-retail-prices) · [Synapse pricing](https://azure.microsoft.com/en-us/pricing/details/synapse-analytics/) · [AML pricing](https://azure.microsoft.com/en-us/pricing/details/machine-learning/) · [Serverless SQL limits](https://learn.microsoft.com/en-us/azure/synapse-analytics/sql/data-processed) · [AML endpoint quota](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-quotas)

Use a single four-hour resource-group window. Set an alarm before starting and initiate teardown by 3 hours 30 minutes, or as soon as evidence is captured. Job timeouts are wall-clock control points. Azure startup, deletion, and metered reporting can lag. Use free DevOps capacity and stop on a failed allocation, timeout, or unexpected charge.

## Approved run

1. Start with a new `rg-fmcg-smoke-<run>` group in the approved region and tag it `workload=azure-fmcg-smoke`. Run `az deployment group create --resource-group "$GROUP" --name fmcg --template-file infra/main.bicep` with a protected, out-of-repo ARM parameter file. Supply `operatorIp`, `sqlEntraObjectId`, `sqlEntraLogin`, a generated `sqlAdminPassword`, and, for Azure DevOps, the optional `pipelinePrincipalId` object ID. Deployment requires role-assignment permissions. Keep the parameter file out of logs and remove it after use. Obtain account, filesystem, workspace and pool names from the deployment outputs.
2. Prepare a scoped copy of the public retail Parquet with the repository data command and upload it to the lake with Entra auth. Upload `scripts/synapse_features.py` there as well. Build the project wheel with `python -m build --wheel`, upload it with `az synapse workspace-package upload --workspace-name "$SYNAPSE" --package "$WHEEL"`, and attach it using `az synapse spark pool update --resource-group "$GROUP" --workspace-name "$SYNAPSE" --name small --package-action Add --package "$(basename "$WHEEL")"`. The operator needs the appropriate Synapse RBAC role to run Spark. Confirm the wheel is installed before submitting one run.
3. Run `scripts/submit-synapse.sh "$SYNAPSE" small "$ENTRYPOINT_ABFSS" "$PREPARED_ABFSS" "$FEATURES_ABFSS"`. Use the same feature folder as the AML input. Apply `infra/sql-limit.sql` as the Entra operator on the built-in SQL endpoint. Run one count over a small known output Parquet file and record the processed bytes.
4. Run `scripts/submit-aml.sh "$GROUP" "$WORKSPACE" "$FEATURES_ABFSS"` or use the manual Azure DevOps stage. The stage requires a federated Azure Resource Manager service connection restricted to this workload and a protected `fmcg-smoke` environment with approval configured in DevOps. Feature files are read using the AML cluster identity. The named `training` output contains the MLflow model, the actual endpoint payload and software reports.
5. After AML training completes and the node scales down, run `scripts/smoke-endpoint.sh "$GROUP" "$WORKSPACE" "$JOB" "$EVIDENCE_DIR"`. It registers the model from AML job lineage, deploys one Entra-authenticated instance, invokes one real request, checks the prediction row and requests endpoint deletion. Save the real Spark/SQL and AML run outcomes, metrics and monitoring reports, and the endpoint result before deleting the group. Review evidence for private identifiers and credentials before publishing.
6. Run `scripts/teardown.sh "$GROUP" --confirm` immediately, including after any partial deployment. It verifies the ownership tag before deletion, waits for resource-group disappearance and checks `az resource list` for zero active resources in the group. If verification fails, inspect the activity log and keep ownership until Azure confirms the deletion.

The resource group contains the billable resources created by this workflow. Azure ML, Key Vault and Log Analytics can retain soft-deleted metadata, and cost data can arrive after deletion. Retained names may require a new run suffix. Report the timestamp and scope of the resource check separately from eventual billing. [Workspace soft deletion](https://learn.microsoft.com/en-us/azure/machine-learning/concept-soft-delete)

## Verification status

Live `eastasia` smoke runs verified `infra/main.bicep` provisioning, Synapse Spark batch 0 (`small`), Azure ML `Standard_D4as_v4` training + scale-to-zero, Azure ML Model Registry (`fmcg-model` v1), and `scripts/teardown.sh` zero-resource deletion (`docs/evidence/`). Live Managed Online Endpoint (`Standard_D2as_v4`) deployment was not completed (`az ml online-endpoint create` failed with `InferencingClientCallFailed` / `NotFound` and `RoleAssignmentExists`); MLflow `pyfunc` scoring with `smoke-request.json` and `scripts/smoke-endpoint.sh` are verified locally.
