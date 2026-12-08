import os
import sys
import time

import requests

from tools.base import BaseTool
from util.tool_results import PRODUCT_SEARCH_LIMIT, product_search_result
from util.shopping_rules import SEARCH_QUERY_ERROR, single_search_query


PRODUCT_SEARCH_BASE_URL = os.getenv("PRODUCT_SEARCH_BASE_URL", "http://127.0.0.1:5631")
TIMEOUT = int(os.getenv("PRODUCT_SEARCH_TIMEOUT", 60))
MAX_RETRIES = int(os.getenv("PRODUCT_SEARCH_MAX_RETRIES", 3))
RETRY_DELAY = float(os.getenv("PRODUCT_SEARCH_RETRY_DELAY", 1.0))


class ProductSearch(BaseTool):
    name: str = "product_search"
    description: str = "Search the product catalog for candidate products matching the given query and filters."
    parameters: dict = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {
                "type": "string",
                "pattern": r"\S",
                "description": "Keywords or phrase describing the desired product.",
            },
            "shop_id": {
                "type": "string",
                "description": "Restrict search to a specific shop using its unique Shop ID.",
            },
            "price": {
                "type": "string",
                "description": 'Filter products by price range in the format "min-max" (e.g., "0-100") or "min-" for no upper bound (e.g., "1000-").',
            },
        },
        "required": ["query"],
    }

    def execute(self, **kwargs):
        query = single_search_query(kwargs)
        shop_id = kwargs.get("shop_id")
        price = kwargs.get("price")

        if query is None:
            return {"error": SEARCH_QUERY_ERROR}

        if price:
            try:
                price_range = price.split("-")
                price_range = [float(p) if p else float('inf') for p in price_range]
                assert price_range[0] <= price_range[1]
                assert price_range[0] >= 0
            except Exception as e:
                print(f"Error occurred during parsing price range: {e}", file=sys.stderr)
                return {"error": "Invalid price range. Please provide a price range in the format of 'min-max' (e.g., '0-100') or 'min-' for no upper bound (e.g., '1000-')."}

        params = {"query": query, "k": PRODUCT_SEARCH_LIMIT}
        if shop_id:
            params["shop_id"] = shop_id
        if price:
            params["price"] = price

        url = f"{PRODUCT_SEARCH_BASE_URL}/product_search"
        for i in range(MAX_RETRIES):
            try:
                resp = requests.get(url, params=params, timeout=TIMEOUT)
                resp.raise_for_status()
                return product_search_result(resp.json())
            except Exception as e:
                print(f"Error occurred during product search: {e}, retry {i + 1}/{MAX_RETRIES}", file=sys.stderr)
                time.sleep(RETRY_DELAY)
        return {"error": "Product search failed."}
