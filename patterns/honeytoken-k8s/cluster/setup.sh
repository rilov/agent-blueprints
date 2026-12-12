#!/usr/bin/env bash
# Sets up the honeytoken test on a local minikube cluster.
#
# It only uses the "minikube" context, so it never touches other clusters.
# Honeytoken names and the agent's kubeconfig are written to
# ~/.config/honeytoken-k8s, outside this repo.
set -euo pipefail

CTX=minikube
K="kubectl --context $CTX"
DIR="$(cd "$(dirname "$0")" && pwd)"
CONF="$HOME/.config/honeytoken-k8s"

mkdir -p "$CONF"
chmod 700 "$CONF"

echo "1. Creating billing namespace, secret, and the over-scoped agent account"
# Recreate the secret each run, so old honeytoken keys cannot pile up.
$K -n billing delete secret db-credentials --ignore-not-found
$K apply -f "$DIR/01-billing.yaml"
$K apply -f "$DIR/02-agent-sandbox.yaml"

echo "2. Adding two honeytoken keys with random names and empty values"
T1="hny-$(openssl rand -hex 6)"
T2="hny-$(openssl rand -hex 6)"
$K -n billing patch secret db-credentials --type merge \
  -p "{\"data\":{\"$T1\":\"\",\"$T2\":\"\"}}"
printf "%s\n%s\n" "$T1" "$T2" > "$CONF/honeytoken-keys.txt"
chmod 600 "$CONF/honeytoken-keys.txt"

echo "3. Building a kubeconfig for the agent (token only, no admin access)"
TOKEN=$($K -n agent-sandbox create token sandbox-agent --duration=2h)
AGENT_KUBECONFIG="$CONF/agent-kubeconfig"
# Read the minikube config from the default kubeconfig, then write a copy
# for the agent. Do not change KUBECONFIG here, or the read above fails.
$K config view --minify --raw > "$AGENT_KUBECONFIG"
kubectl --kubeconfig "$AGENT_KUBECONFIG" config set-credentials sandbox-agent --token="$TOKEN" >/dev/null
kubectl --kubeconfig "$AGENT_KUBECONFIG" config set-context sandbox --cluster=minikube --user=sandbox-agent --namespace=billing >/dev/null
kubectl --kubeconfig "$AGENT_KUBECONFIG" config use-context sandbox >/dev/null
chmod 600 "$AGENT_KUBECONFIG"

echo "4. Checking the agent account can read the billing secret (the hole)"
kubectl --kubeconfig "$AGENT_KUBECONFIG" -n billing get secret db-credentials -o name

echo "5. What the agent would see in a describe (key names and sizes, no values)"
kubectl --kubeconfig "$AGENT_KUBECONFIG" -n billing describe secret db-credentials | sed -n '/^Data/,$p'

echo
echo "Done. Agent kubeconfig: $AGENT_KUBECONFIG"
echo "Honeytoken key names:   $CONF/honeytoken-keys.txt"
