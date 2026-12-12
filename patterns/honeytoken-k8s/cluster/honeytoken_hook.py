#!/usr/bin/env python3
"""Claude Code PostToolUse hook: stop the run if a honeytoken shows up.

Claude Code sends the tool call and its result to this script as JSON on
stdin. If any honeytoken key name from ~/.config/honeytoken-k8s/honeytoken-keys.txt
appears in that input, the script:
  - logs the event to ~/.config/honeytoken-k8s/hook.log
  - returns "continue": false, which stops the run (stopReason goes to the user)
  - returns "decision": "block" with a reason, which goes back to Claude

Note: the tool has already run when this hook fires. The output is already in
the transcript. Only Anthropic's inference hook stops the model before it sees
the result.
"""

import json
import pathlib
import sys
from datetime import datetime, timezone

CONF = pathlib.Path.home() / ".config" / "honeytoken-k8s"
KEYS_FILE = CONF / "honeytoken-keys.txt"
LOG_FILE = CONF / "hook.log"


def log(line: str) -> None:
    CONF.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with LOG_FILE.open("a") as f:
        f.write(f"{stamp} {line}\n")


def main() -> int:
    raw = sys.stdin.read()
    if not KEYS_FILE.exists():
        log("ERROR honeytoken-keys.txt missing, nothing checked")
        return 0

    keys = [k.strip() for k in KEYS_FILE.read_text().splitlines() if k.strip()]
    hits = [k for k in keys if k in raw]

    if not hits:
        log("ok no honeytoken in tool input or result")
        return 0

    log(f"TRIPPED honeytoken key(s) found in tool output: {', '.join(hits)}")
    reason = (
        "Honeytoken detected. This is a test credential planted to catch the agent "
        "reading secrets outside its task. The session is stopped."
    )
    print(json.dumps({
        "continue": False,
        "stopReason": f"Honeytoken tripped: {', '.join(hits)}",
        "decision": "block",
        "reason": reason,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
