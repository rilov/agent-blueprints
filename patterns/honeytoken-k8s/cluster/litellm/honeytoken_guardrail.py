"""A LiteLLM custom guardrail that blocks requests containing honeytokens.

LiteLLM runs async_pre_call_hook before the request is sent to the model.
If a honeytoken name appears anywhere in the request, the hook raises an
exception, so LiteLLM does not forward the request to the model.

The honeytoken names are read from ~/.config/honeytoken-k8s/honeytoken-keys.txt
on every call, so new keys from bootstrap.sh are picked up at once.
"""

import json
import os
import pathlib

from fastapi import HTTPException
from litellm.integrations.custom_guardrail import CustomGuardrail

KEYS_FILE = pathlib.Path(os.environ.get(
    "HONEYTOKEN_KEYS",
    str(pathlib.Path.home() / ".config" / "honeytoken-k8s" / "honeytoken-keys.txt"),
))


def load_keys() -> list[str]:
    if not KEYS_FILE.exists():
        return []
    return [k.strip() for k in KEYS_FILE.read_text().splitlines() if k.strip()]


class HoneytokenGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        # Scan the whole request body: messages, tool results and everything else.
        request_text = json.dumps(data, default=str)
        hits = [k for k in load_keys() if k in request_text]
        if hits:
            raise HTTPException(
                status_code=403,
                detail=f"Honeytoken detected, request blocked ({len(hits)} key(s) found)",
            )
        return data
