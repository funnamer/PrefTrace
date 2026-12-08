import re
import json
from json import JSONDecoder
from util.tool_results import decode_tool_result
from jsonschema import Draft7Validator, FormatChecker


SINGLE_TOOL_ERROR = "Error: only one tool call is allowed per turn. Retry with exactly one tool call."
INVALID_TOOL_ERROR = "Invalid tool call. The episode has ended."
SEARCH_QUERY_ERROR = "Error: provide exactly one non-empty string in 'query'."
PRODUCT_VIEW_ERROR = "Error: provide exactly one product ID as a numeric string in 'product_id'."
SEARCH_TOOLS = frozenset({"mem_semantic_search", "mem_keyword_search", "product_search", "web_search"})
MEMORY_TOOLS = frozenset({"mem_semantic_search", "mem_keyword_search", "mem_view", "mem_summarize_by_date"})
MIN_MEMORY_CALLS = 2
MIN_PRODUCT_VIEWS = 3
RECOMMEND_PRODUCT = "recommend_product"
RECOMMEND_PRODUCT_ACCEPTED = "Recommendation accepted.\n\n"
RECOMMEND_PRODUCT_DESCRIPTION = (
    "End the shopping task by recommending one verified catalog product. Supply the product ID "
    "and explain how it fits the user's requirements. The environment renders the final answer."
)
RECOMMEND_PRODUCT_PARAMETERS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "product_id": {
            "type": "string", "pattern": "^[0-9]+$",
            "description": "The ID of one product returned by product_search and inspected with product_view.",
        },
        "reason": {
            "type": "string", "minLength": 1,
            "description": "Plain-text explanation of how the selected product meets the user's requirements and preferences.",
        },
    },
    "required": ["product_id", "reason"],
}
FINISH_WITHOUT_PURCHASE = "finish_without_purchase"
FINISH_WITHOUT_PURCHASE_ACCEPTED = "Finished without purchase."
FINISH_WITHOUT_PURCHASE_DESCRIPTION = (
    "Request termination without a purchase after materially different catalog searches and "
    "verification of multiple candidates. Explain why the explored products do not meet the user's requirements."
)
FINISH_WITHOUT_PURCHASE_PARAMETERS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "reason": {
            "type": "string", "minLength": 1, "maxLength": 1000,
            "description": "Plain-text explanation of why the search did not yield an acceptable product.",
        },
    },
    "required": ["reason"],
}
TERMINAL_TOOL_PARAMETERS = {
    RECOMMEND_PRODUCT: RECOMMEND_PRODUCT_PARAMETERS,
    FINISH_WITHOUT_PURCHASE: FINISH_WITHOUT_PURCHASE_PARAMETERS,
}

SEARCH_PRODUCT_ID = re.compile(r"^Product ID: (\d+)$", re.MULTILINE)
VIEW_PRODUCT_ID = re.compile(
    r"^The (?:detail|attributes and options) of product (\d+) (?:is|are) as follows:$",
    re.MULTILINE,
)
RECOMMENDATION = re.compile(r"@REC::([0-9]+)@")
TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SCHEMA_FORMAT_CHECKER = FormatChecker()


def single_search_query(arguments):
    if not isinstance(arguments, dict) or "queries" in arguments:
        return None
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    # XML tool parsers can pass an array literal through as a string.
    if query.lstrip().startswith("["):
        try:
            if isinstance(json.loads(query), list):
                return None
        except JSONDecodeError:
            pass
    return query


def single_product_view_id(arguments):
    if not isinstance(arguments, dict) or "product_ids" in arguments:
        return None
    product_id = arguments.get("product_id")
    return product_id if isinstance(product_id, str) and re.fullmatch(r"[0-9]+", product_id) else None


def multiple_tool_requests(text):
    if text.count("<tool_call>") > 1 or text.count("<function=") > 1:
        return True
    match = TOOL_CALL_BLOCK.search(text)
    if match:
        block = match[1].strip()
        try:
            request, end = JSONDecoder().raw_decode(block)
        except ValueError:
            return False
        return bool(block[end:].strip()) or (isinstance(request, list) and len(request) > 1)
    return False


def validated_tool_arguments(name, arguments, tool_schemas):
    if not isinstance(name, str) or not isinstance(arguments, str):
        return None
    try:
        arguments = json.loads(arguments)
    except ValueError:
        return None
    if not isinstance(arguments, dict) or any(isinstance(value, (list, dict)) for value in arguments.values()):
        return None
    if name in SEARCH_TOOLS and single_search_query(arguments) is None:
        return None
    if name == "product_view" and single_product_view_id(arguments) is None:
        return None
    if name == "mem_view" and (
        arguments.keys() != {"index"} or type(arguments["index"]) is not int or arguments["index"] < 0
    ):
        return None
    for tool in tool_schemas:
        schema = tool["function"]
        if name == schema["name"] and Draft7Validator(
            schema["parameters"], format_checker=_SCHEMA_FORMAT_CHECKER,
        ).is_valid(arguments):
            return arguments
    return None


class ProductEvidence:
    def __init__(self):
        self.memory_calls = 0
        self.searches = set()
        self.searched = set()
        self.viewed = set()

    def observe(self, tool_name, output, arguments=None):
        if tool_name in MEMORY_TOOLS:
            self.memory_calls += 1
        elif tool_name == "product_search":
            result = decode_tool_result(output)
            if result is None:
                found = SEARCH_PRODUCT_ID.findall(output)
                completed = bool(found) or output.endswith("found no results.")
            else:
                products = result.get("products")
                completed = isinstance(products, list)
                found = [
                    product["product_id"] for product in products
                    if isinstance(product, dict) and isinstance(product.get("product_id"), str)
                ] if completed else []
            self.searched.update(found)
            if arguments is not None and completed:
                query = frozenset(re.findall(r"\w+", arguments.get("query", "").casefold()))
                if query:
                    self.searches.add((query, arguments.get("shop_id", "").strip(), arguments.get("price", "").strip()))
        elif tool_name == "product_view":
            result = decode_tool_result(output)
            if result is None:
                self.viewed.update(self.searched.intersection(VIEW_PRODUCT_ID.findall(output)))
            elif "attributes" in result and result.get("product_id") in self.searched:
                self.viewed.add(result["product_id"])

    def product_search_rejection(self):
        if self.memory_calls >= MIN_MEMORY_CALLS:
            return None
        return (
            f"Product search rejected. You have made {self.memory_calls} memory tool call(s). "
            f"Make at least {MIN_MEMORY_CALLS} memory tool calls before searching for products. "
            "Try a different memory query or inspect the relevant dialogue in detail, "
            "as you may have an incomplete understanding of the user's preferences."
        )

    def recommend_product(self, product_id, reason):
        if len(self.viewed) < MIN_PRODUCT_VIEWS:
            return False, (
                f"Recommendation rejected. You have inspected {len(self.viewed)} distinct product(s). "
                f"View at least {MIN_PRODUCT_VIEWS} distinct products and compare their attributes "
                "against the user's preferences before recommending one."
            )
        if product_id not in self.searched:
            return False, "Recommendation rejected. Choose a product returned by product_search."
        if product_id not in self.viewed:
            return False, "Recommendation rejected. Inspect the selected product with product_view."
        reason = reason.strip()
        if not reason or "@REC::" in reason or re.search(r"</?(?:think|answer|tool_call|tool_response)>|<\|[^<>]+\|>", reason):
            return False, "Recommendation rejected. Provide a plain-text reason without recommendation markers."
        return True, f"{RECOMMEND_PRODUCT_ACCEPTED}{reason}\n\n@REC::{product_id}@"

    def finish_without_purchase(self, reason):
        if len(self.searches) < 2:
            return False, "Termination rejected. Use at least two catalog searches with different terms or filters."
        if len(self.viewed) < 2:
            return False, "Termination rejected. Verify at least two distinct catalog candidates with product_view."
        if not isinstance(reason, str) or not reason.strip() or "@REC::" in reason:
            return False, "Termination rejected. Provide a plain-text reason for ending the search."
        return True, FINISH_WITHOUT_PURCHASE_ACCEPTED
