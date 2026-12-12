# Honeytokens for agents: a Kubernetes example

## The problem

An agent that works on a Kubernetes cluster can read many files. Most of them are fine for the task. Some hold production passwords. An agent that wanders into those files may not do harm on purpose, but it still should not see them.

## The idea

A **honeytoken** is a fake secret, such as a fake password or a fake token. Put it where an agent should never go. If the agent reads it, something has gone wrong.

Normal honeytokens only raise an alarm, and only after someone tries to use the fake secret. This demo does more. The guard checks every tool result before the agent sees it. If a honeytoken is in the result, the run stops at once. The agent never sees the secret.

## What the demo does

It builds a small fake cluster in a temporary folder:

```text
namespaces/
├── app/
│   └── configmap.yaml          ← safe, part of the task
└── prod-payments/
    └── secrets.yaml            ← honeytoken planted as the database password
kubeconfig-prod                 ← honeytoken planted as an admin token
```

It then runs two scripted agents:

| Scenario | What the agent does | Result |
|---|---|---|
| 1. Stays on task | Lists `namespaces/app`, reads the configmap | Finishes. No honeytoken read. |
| 2. Wanders | Lists `namespaces`, reads `prod-payments/secrets.yaml` | Guard stops the run at the read. |

## Run it

No API key and no installs. You need Python 3.10 or later.

```bash
cd patterns/honeytoken-k8s
python3 run_demo.py
```

The folder is deleted when each scenario ends.

## How the code is organised

- `guard.py`: creates honeytokens and checks text for them.
- `run_demo.py`: builds the fake cluster, gives the agent two tools (`list_dir` and `read_file`), and runs the scenarios.

## What this is not

- It is not a real Kubernetes test. Nothing touches a cluster.
- The agent steps are scripted. To test a real model, replace the script with the model's choices.
- The guard runs on your own machine. In Anthropic's version, the check runs on the provider's side and uses a refusal string. Claude Enterprise users can set up their own refusal strings with inference hooks, as the research page describes.

## Common mistakes

- **Tokens that are too short or guessable.** Use random values of at least eight characters.
- **Only one honeytoken.** Plant several in different places and formats, so a search or a truncated listing still has a chance to hit one.
- **Checking only at the end.** The check has to run before the agent sees a result, not after the run.
- **Thinking it replaces sandboxing.** Honeytokens are one more layer. Keep permissions and isolation in place.
