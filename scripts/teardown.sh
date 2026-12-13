#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || "$2" != --confirm || ! "$1" =~ ^rg-fmcg-smoke-[a-z0-9-]+$ ]]; then
  echo "Usage: $0 rg-fmcg-smoke-<run> --confirm" >&2
  exit 2
fi

group=$1
subscription=$(az account show --query id -o tsv --only-show-errors)
[[ -n "$subscription" ]]
scope=(--subscription "$subscription" --only-show-errors)
group_exists() {
  az group exists "${scope[@]}" --name "$group" -o tsv
}

exists=$(group_exists)
if [[ "$exists" == true ]]; then
  owner=$(az group show "${scope[@]}" --name "$group" --query 'tags.workload' -o tsv)
  if [[ "$owner" != azure-fmcg-smoke ]]; then
    echo 'Refusing to delete a resource group without the FMCG smoke ownership tag.' >&2
    exit 2
  fi
  az group delete "${scope[@]}" --name "$group" --yes --no-wait
elif [[ "$exists" != false ]]; then
  echo 'Could not determine whether the resource group exists.' >&2
  exit 1
fi

deadline=$((SECONDS + 1800))
while :; do
  exists=$(group_exists)
  if [[ "$exists" == false ]]; then
    break
  fi
  if [[ "$exists" != true ]] || (( SECONDS >= deadline )); then
    echo 'Resource group deletion is unverified. Inspect the Azure activity log and retry verification.' >&2
    exit 1
  fi
  sleep 15
done

# List at subscription scope so a deleted group does not cause a group-not-found response.
remaining=$(az resource list "${scope[@]}" --query "length([?resourceGroup=='$group'])" -o tsv)
if [[ "$remaining" != 0 ]]; then
  echo "Teardown unverified. Remaining resource count: $remaining" >&2
  exit 1
fi
echo "Verified $group is deleted and az resource list returned zero active resources for it."
