#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 || ! "$1" =~ ^rg-fmcg-smoke-[a-z0-9-]+$ || ! "$3" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Usage: $0 rg-fmcg-smoke-<run> <workspace> <completed-training-job> <new-evidence-directory>" >&2
  exit 2
fi

group=$1
workspace=$2
job=$3
evidence=$4
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scope=(--resource-group "$group" --workspace-name "$workspace" --only-show-errors)
owner=$(az group show --name "$group" --query 'tags.workload' -o tsv --only-show-errors)
[[ "$owner" == azure-fmcg-smoke ]]
[[ "$(az ml job show "${scope[@]}" --name "$job" --query status -o tsv)" == Completed ]]

# Wait for the 4-core training cluster to scale to zero before creating the 2-core endpoint.
scale_deadline=$((SECONDS + 300))
while :; do
  if nodes=$(az ml compute list-nodes "${scope[@]}" --name cpu-smoke --query 'length(@)' -o tsv); then
    if [[ "$nodes" == 0 ]]; then
      break
    fi
  fi
  if (( SECONDS >= scale_deadline )); then
    echo 'Training compute cpu-smoke did not scale to zero within 5 minutes.' >&2
    exit 1
  fi
  sleep 15
done

mkdir "$evidence"
download=$(mktemp -d)
cleanup_endpoint=false
endpoint="fmcg-$(python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:18])' "$workspace/$job")"

cleanup() {
  status=$?
  trap - EXIT
  rm -rf -- "$download"
  if [[ "$cleanup_endpoint" == true ]]; then
    if az ml online-endpoint delete "${scope[@]}" --name "$endpoint" --yes --no-wait -o none; then
      echo 'Requested endpoint deletion. Verify resource-group teardown immediately.'
    else
      echo 'Could not request endpoint deletion. Run resource-group teardown immediately.' >&2
      status=1
    fi
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Fetch the real scoring payload and retain the named AML output as the model's lineage.
az ml job download "${scope[@]}" --name "$job" --output-name training --download-path "$download"
request=$(find "$download" -type f -name smoke-request.json -print -quit)
[[ -n "$request" ]]
az ml model create "${scope[@]}" --name fmcg-model --type mlflow_model \
  --path "azureml://jobs/$job/outputs/training/paths/model/" \
  --query '{name:name,version:version,type:type}' -o json > "$evidence/model.json"
model_version=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$evidence/model.json")
[[ "$model_version" =~ ^[1-9][0-9]*$ ]]

if [[ "$(az ml online-endpoint list "${scope[@]}" --query "length([?name=='$endpoint'])" -o tsv)" != 0 ]]; then
  echo 'An endpoint from this run already exists. Inspect it and clean up before any retry.' >&2
  exit 1
fi

deadline=$((SECONDS + 6600))
wait_ready() {
  while (( SECONDS < deadline )); do
    if state=$("$@" --query provisioning_state -o tsv); then
      case "$state" in
        Succeeded) return 0 ;;
        Failed|Canceled|Deleting) echo "Endpoint resource ended in $state." >&2; return 1 ;;
      esac
    fi
    sleep 15
  done
  echo 'Endpoint smoke test reached its 110-minute deadline.' >&2
  return 1
}

cleanup_endpoint=true
az ml online-endpoint create "${scope[@]}" --file "$repo/infra/endpoint.yml" \
  --name "$endpoint" --no-wait -o none
wait_ready az ml online-endpoint show "${scope[@]}" --name "$endpoint"

az ml online-deployment create "${scope[@]}" --file "$repo/infra/endpoint-deployment.yml" \
  --endpoint-name "$endpoint" --model "azureml:fmcg-model:$model_version" --no-wait -o none
wait_ready az ml online-deployment show "${scope[@]}" --endpoint-name "$endpoint" --name smoke

# Target the deployment directly; no percentage-based routing is needed for one probe.
az ml online-endpoint invoke "${scope[@]}" --name "$endpoint" --deployment-name smoke \
  --request-file "$request" -o json > "$evidence/endpoint-response.json"
python3 - "$evidence/endpoint-response.json" <<'PY'
import json
import math
import sys
from pathlib import Path

response = json.loads(Path(sys.argv[1]).read_text())
if isinstance(response, str):
    response = json.loads(response)
rows = response.get("predictions", []) if isinstance(response, dict) else response
if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
    raise SystemExit("Expected one MLflow prediction row.")
if not rows[0] or not all(
    isinstance(value, (int, float)) and math.isfinite(value) for value in rows[0].values()
):
    raise SystemExit("Expected finite numeric model outputs.")
PY
echo "Endpoint smoke test passed. Evidence saved in $evidence."
