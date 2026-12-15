import os
import sys
import time
from typing import List, Tuple

import requests

from tools.base import BaseTool
from util.tool_results import memory_view_result


MEM_VIEW_BASE_URL = os.getenv("MEM_VIEW_BASE_URL", "http://127.0.0.1:5632")
TIMEOUT = int(os.getenv("MEM_VIEW_TIMEOUT", 60))
MAX_RETRIES = int(os.getenv("MEM_VIEW_MAX_RETRIES", 3))
RETRY_DELAY = float(os.getenv("MEM_VIEW_RETRY_DELAY", 1.0))


def fetch_single_session(index: int, conversation_id: str) -> Tuple[List[int], str | list]:
    for i in range(MAX_RETRIES):
        try:
            url = f"{MEM_VIEW_BASE_URL}/view_session?conversation_id={conversation_id}&idx={index}&structured=1"
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            indices, results = resp.json()
            return indices, results
        except Exception as e:
            print(f'View session for memory index "{index}" failed: {e}, retry {i + 1}/{MAX_RETRIES}', file=sys.stderr)
            time.sleep(RETRY_DELAY)
    return [], f'View session for memory index "{index}" failed.'


class MemView(BaseTool):
    name: str = "mem_view"
    description: str = "Retrieve a complete dialogue session to inspect conversational context and verify user preferences."
    parameters: dict = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "index": {
                "type": "integer",
                "minimum": 0,
                "description": "The index of one memory.",
            },
        },
        "required": ["index"],
    }

    def execute(self, **kwargs):
        index = kwargs.get("index")
        conversation_id = kwargs.get("conversation_id")

        if type(index) is not int or index < 0:
            return {"error": "Provide one nonnegative integer memory index."}

        return memory_view_result([(index, *fetch_single_session(index, conversation_id))])
