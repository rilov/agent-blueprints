# The bootstrap and agent image: Python, kubectl, and the scripts in this folder.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates openssl \
 && rm -rf /var/lib/apt/lists/* \
 && ARCH="$(dpkg --print-architecture)" \
 && curl -fsSL -o /usr/local/bin/kubectl \
      "https://dl.k8s.io/release/v1.31.4/bin/linux/${ARCH}/kubectl" \
 && chmod +x /usr/local/bin/kubectl

WORKDIR /work
COPY bootstrap.sh local_agent.py 01-billing.yaml 02-agent-sandbox.yaml ./
RUN chmod +x bootstrap.sh

ENTRYPOINT ["python3", "local_agent.py"]
