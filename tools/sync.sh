#!/bin/bash
# Pull the VM's run data into runs/ (incremental). Usage: tools/sync.sh [loop]
# The VM's address changes when it restarts, so it is looked up on every pass.
# Which VM, project and account: tools/sync.local.env (gitignored; VM, VM_USER, GCP_ACCOUNT,
# GCP_PROJECT, GCP_ZONE, HOST_KEY_ALIAS).
set -u
cd "$(dirname "$0")/.."
[ -f tools/sync.local.env ] && . tools/sync.local.env
VM="${VM:-bump-evo-1}"
VM_USER="${VM_USER:-$USER}"
GCP_ZONE="${GCP_ZONE:-us-central1-a}"
SSH="ssh -i $HOME/.ssh/google_compute_engine -o UserKnownHostsFile=$HOME/.ssh/google_compute_known_hosts${HOST_KEY_ALIAS:+ -o HostKeyAlias=$HOST_KEY_ALIAS} -o ConnectTimeout=15"
# Earlier seasons are finished: pull NOVA once more, then keep pulling HEIST.
RUNS="${RUNS:-nova heist}"
while true; do
  IP=$(gcloud compute instances describe "$VM" ${GCP_ACCOUNT:+--account=$GCP_ACCOUNT} ${GCP_PROJECT:+--project=$GCP_PROJECT} --zone="$GCP_ZONE" --format="value(networkInterfaces[0].accessConfigs[0].natIP)" 2>/dev/null)
  if [ -n "$IP" ]; then
    for r in $RUNS; do
      mkdir -p "runs/$r"
      rsync -az --partial --exclude state.bin --exclude '*.tmp' -e "$SSH" "$VM_USER@$IP:runs/$r/" "runs/$r/" && echo "$(date '+%H:%M:%S') synced $r $(du -sh "runs/$r" | cut -f1)"
    done
    RUNS=heist
  else
    echo "$(date '+%H:%M:%S') VM is not running"
  fi
  [ "${1:-}" = loop ] || break
  sleep 300
done
