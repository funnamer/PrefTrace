import os
import sys
import time

import requests

from tools.base import BaseTool
from util.tool_results import product_view_result
from util.shopping_rules import PRODUCT_VIEW_ERROR, single_product_view_id


PRODUCT_VIEW_BASE_URL = os.getenv("PRODUCT_VIEW_BASE_URL", "http://127.0.0.1:5631")
TIMEOUT = int(os.getenv("PRODUCT_VIEW_TIMEOUT", 60))
MAX_RETRIES = int(os.getenv("PRODUCT_VIEW_MAX_RETRIES", 3))
RETRY_DELAY = float(os.getenv("PRODUCT_VIEW_RETRY_DELAY", 1.0))


def fetch_product_detail(product_id: str) -> dict:
    url = f"{PRODUCT_VIEW_BASE_URL}/product_view"
    error_message = "Error occurred during fetching product attributes and options."
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params={"product_ids": product_id}, timeout=TIMEOUT)
            response.raise_for_status()
            product = next((item for item in response.json() if item["product_id"] == product_id), None)
            return product_view_result(product_id, product)
        except Exception as error:
            error_message = f"Error occurred during fetching product attributes and options: {error}"
            print(f"{error_message}, retry {attempt + 1}/{MAX_RETRIES}", file=sys.stderr)
            if attempt + 1 < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
    return {"product_id": product_id, "error": error_message}


class ProductView(BaseTool):
    name: str = "product_view"
    description: str = "Retrieve the attributes, specifications, and available options of one product."
    parameters: dict = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "product_id": {"type": "string", "pattern": "^[0-9]+$", "description": "The ID of one product."},
        },
        "required": ["product_id"],
    }

    def execute(self, **kwargs):
        product_id = single_product_view_id(kwargs)
        if product_id is None:
            return {"error": PRODUCT_VIEW_ERROR}
        return fetch_product_detail(product_id)
