#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || "$1" != rg-fmcg-smoke-* || -z "$2" ]]; then
  echo "Usage: $0 rg-fmcg-smoke-<run> <workspace> <feature-folder-uri>" >&2
  exit 2
fi

group=$1
workspace=$2
features=$3
case "$features" in
  azureml://datastores/*/paths/* | abfss://*@*.dfs.core.windows.net/*) ;;
  *) echo 'Supply an Azure ML datastore or ADLS Gen2 feature folder URI.' >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scope=(--resource-group "$group" --workspace-name "$workspace" --only-show-errors)
job=$(az ml job create "${scope[@]}" --file "$repo/infra/aml-pipeline.yml" \
  --set "inputs.features.path=$features" --query name -o tsv)
[[ -n "$job" ]]
echo "AML pipeline job $job"

cancel() {
  az ml job cancel "${scope[@]}" --name "$job" -o none || return
  echo "Requested cancellation of $job."
}
trap 'cancel; exit 130' INT
trap 'cancel; exit 143' TERM

deadline=$((SECONDS + 5400))
while (( SECONDS < deadline )); do
  if status=$(az ml job show "${scope[@]}" --name "$job" --query status -o tsv); then
    case "$status" in
      Completed) echo "AML pipeline completed."; exit 0 ;;
      Failed|Canceled|NotResponding) echo "AML pipeline ended with $status." >&2; exit 1 ;;
    esac
  fi
  sleep 20
done

cancel
echo 'AML pipeline exceeded the 90-minute window. Verify cancellation and run teardown.' >&2
exit 1
