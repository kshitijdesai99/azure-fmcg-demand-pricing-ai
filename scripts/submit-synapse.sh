#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 || ! "$1" =~ ^[a-z0-9-]+$ || "$2" != small ]]; then
  echo "Usage: $0 <synapse-workspace> small <entrypoint-abfss> <prepared-abfss> <features-abfss>" >&2
  exit 2
fi

workspace=$1
pool=$2
for uri in "$3" "$4" "$5"; do
  case "$uri" in
    abfss://*@*.dfs.core.windows.net/*) ;;
    *) echo 'The entry point, input, and output must be ADLS Gen2 ABFSS paths.' >&2; exit 2 ;;
  esac
done

url="https://$workspace.dev.azuresynapse.net/livyApi/versions/2024-04-03/sparkPools/$pool/batches"
auth=(--resource https://dev.azuresynapse.net --only-show-errors)
body=$(python3 - "$3" "$4" "$5" <<'PY'
import json
import sys

entrypoint, prepared, features = sys.argv[1:]
print(json.dumps({
    "name": "fmcg-features",
    "file": entrypoint,
    "args": ["--input", prepared, "--output", features],
    "driverCores": 4,
    "driverMemory": "28g",
    "executorCores": 4,
    "executorMemory": "28g",
    "numExecutors": 2,
}))
PY
)
id=$(az rest "${auth[@]}" --method post --url "$url" --body "$body" --query id -o tsv)
[[ "$id" =~ ^[0-9]+$ ]]
echo "Synapse Spark batch $id"

cancel() {
  az synapse spark job cancel --workspace-name "$workspace" --spark-pool-name "$pool" \
    --livy-id "$id" --only-show-errors -o none
}
trap 'cancel; exit 130' INT
trap 'cancel; exit 143' TERM

deadline=$((SECONDS + 3000))
while (( SECONDS < deadline )); do
  if state=$(az rest "${auth[@]}" --method get --url "$url/$id" --query state -o tsv); then
    case "$state" in
      success) echo "Synapse Spark batch $id succeeded."; exit 0 ;;
      dead|error|killed) echo "Synapse Spark batch $id ended in $state." >&2; exit 1 ;;
    esac
  fi
  sleep 15
done

cancel
echo 'Spark exceeded the 50-minute startup and run allowance. Verify cancellation and proceed to teardown.' >&2
exit 1
