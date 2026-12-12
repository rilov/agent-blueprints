#!/usr/bin/env bash
# Removes everything setup.sh created on the minikube cluster.
set -euo pipefail

CTX=minikube
K="kubectl --context $CTX"
CONF="$HOME/.config/honeytoken-k8s"

$K delete namespace billing agent-sandbox --ignore-not-found
$K delete clusterrolebinding sandbox-agent-read --ignore-not-found
$K delete clusterrole secret-reader --ignore-not-found
rm -rf "$CONF"
echo "Removed the honeytoken test from minikube and deleted $CONF"
