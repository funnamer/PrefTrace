import os
import sys
import time
from urllib.parse import quote_plus

import requests

from tools.base import BaseTool
from util.tool_results import memory_search_result
from util.shopping_rules import SEARCH_QUERY_ERROR, single_search_query


MEM_SEARCH_BASE_URL = os.getenv("MEM_SEARCH_BASE_URL", "http://127.0.0.1:5632")
TIMEOUT = int(os.getenv("MEM_SEARCH_TIMEOUT", 60))
MAX_RETRIES = int(os.getenv("MEM_SEARCH_MAX_RETRIES", 3))
RETRY_DELAY = float(os.getenv("MEM_SEARCH_RETRY_DELAY", 1.0))


def single_mem_search(query: str, conversation_id: str, search_path: str = "/search") -> dict:
    for i in range(MAX_RETRIES):
        try:
            url = f"{MEM_SEARCH_BASE_URL}{search_path}?conversation_id={conversation_id}&query={quote_plus(query)}&k=10&structured=1"
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            indices, result = resp.json()

            return memory_search_result(indices, result)
        except Exception as e:
            print(f"Single memory search error: {e}, retry {i + 1}/{MAX_RETRIES}", file=sys.stderr)
            time.sleep(RETRY_DELAY)

    return {"error": "Memory search failed. Please try again later."}


class MemSemanticSearch(BaseTool):
    name: str = "mem_semantic_search"
    description: str = "Retrieve relevant dialogue history using semantic search."
    search_path = "/search"
    parameters: dict = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "pattern": r"\S", "description": "One search query."},
        },
        "required": ["query"],
    }

    def execute(self, **kwargs):
        query = single_search_query(kwargs)
        if query is None:
            return {"error": SEARCH_QUERY_ERROR}

        return single_mem_search(query, kwargs.get("conversation_id"), self.search_path)


class MemKeywordSearch(MemSemanticSearch):
    name = "mem_keyword_search"
    description = "Retrieve relevant dialogue history using keyword search."
    search_path = "/search_keywords"
