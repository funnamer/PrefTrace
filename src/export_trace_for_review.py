"""Export a native shopping rollout as one chronological message list."""

import argparse
import json
from pathlib import Path
import re

from util.tool_results import decode_tool_result, memory_search_result, memory_view_result


_SEARCH_COUNT = re.compile(r" found (\d+) results:$")
_PRODUCT = re.compile(
    r"^\d+\. (.*?)\nProduct ID: (\d+)\nShop ID: ([^\n]*)\nPrice: \$([^\n]*)$",
    re.MULTILINE | re.DOTALL,
)
_PRODUCT_DETAIL = re.compile(
    r"^The (?:detail|attributes and options) of product (\d+) (?:is|are) as follows:"
    r"\nAttributes: ?(.*?)\nOptions:(?:\n(.*))?$",
    re.DOTALL,
)
_MEMORY_INDEX = re.compile(r"^\[Date: [^\n]*?, Index: (\d+)\]", re.MULTILINE)
_SESSION = re.compile(r'^The dialogue session includes memory indices "([0-9, ]+)" is:\n\n(.*)$', re.DOTALL)
_RECOMMENDATION = re.compile(r"Recommendation accepted\.\n\n(.*?)\n\n@REC::(\d+)@", re.DOTALL)


def attribute_fields(text):
    fields = {}
    for field in text.split("; ") if text else []:
        key, separator, value = field.partition(" = ")
        if not separator or key in fields:
            return None
        fields[key] = value
    return fields


def review_tool_content(name, content):
    structured = decode_tool_result(content)
    if structured is not None:
        return structured
    if not isinstance(content, str):
        return {"text": content}

    if name == "product_view":
        match = _PRODUCT_DETAIL.fullmatch(content)
        if match:
            product_id, attributes, options = match.groups()
            fields = attribute_fields(attributes)
            options = options.removeprefix("- ").split("\n- ") if options else []
            return {
                "product_id": product_id,
                "attributes": fields if fields is not None else {"text": attributes},
                "options": [
                    fields if (fields := attribute_fields(option)) is not None else {"text": option}
                    for option in options
                ],
            }
    elif name == "product_search":
        header, _, body = content.partition("\n\n")
        products = [
            {"product_id": product_id, "product_name": title, "shop_id": shop, "price": price}
            for title, product_id, shop, price in _PRODUCT.findall(body)
        ]
        count = _SEARCH_COUNT.search(header)
        if count and len(products) == int(count[1]):
            return {"products": products}
        if content.endswith("found no results."):
            return {"products": []}
    elif name in {"mem_semantic_search", "mem_keyword_search"}:
        header, _, body = content.partition("\n\n")
        indices = [int(index) for index in _MEMORY_INDEX.findall(body)]
        count = _SEARCH_COUNT.search(header)
        if count and len(indices) == int(count[1]):
            return memory_search_result(indices, body)
        if content.endswith("found no results."):
            return {"memories": []}
    elif name == "mem_view":
        sessions = []
        for part in content.split("\n\n==========\n\n"):
            match = _SESSION.fullmatch(part)
            if match is None:
                break
            sessions.append((None, [int(index) for index in match[1].split(",")], match[2]))
        else:
            return memory_view_result(sessions)
    elif name == "recommend_product":
        match = _RECOMMENDATION.fullmatch(content)
        if match:
            return {"accepted": True, "product_id": match[2], "answer": match[1]}
    elif name == "finish_without_purchase" and content == "Finished without purchase.":
        return {"accepted": True}

    if content.startswith(("Termination rejected.", "Recommendation rejected.")):
        return {"accepted": False, "error": content}
    if name == "mem_summarize_by_date" and content.startswith("Summarize sessions") and " failed:" in content:
        return {"error": content}
    if content.startswith(("Error:", "Product search rejected.")) or content.endswith("not found."):
        return {"error": content}
    return {"text": content}


def review_messages(messages):
    calls = {}
    for message in messages:
        if message["role"] == "assistant":
            calls.update((call["id"], call["function"]["name"]) for call in message.get("tool_calls", []))
        if message["role"] == "tool":
            name = calls.get(message.get("tool_call_id"))
            yield {**message, "content": review_tool_content(name, message["content"])}
        else:
            yield message


def review_record(trace):
    if not isinstance(trace, list) or not trace:
        raise ValueError("Expected a nonempty native rollout.")

    final = trace[-1]
    messages = [*final["prompt"], final["assistant_message"]]
    result = final.get("terminal_tool_response", final.get("tool_result"))
    if result is not None:
        call, = final["assistant_message"]["tool_calls"]
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    info = final["extra_info"]
    return {
        "messages": list(review_messages(messages)),
        "question_id": info["question_id"],
        "model": info["model"],
        "steps": len(trace),
        "outcome": {
            key: final[key]
            for key in ("termination", "rejected", "error", "environment_error", "completion_failed")
            if key in final
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Native rollout JSONL file")
    parser.add_argument("--line", type=int, required=True, help="1-based source line")
    parser.add_argument("--output", type=Path, required=True, help="Review JSON file")
    args = parser.parse_args()
    if args.line < 1:
        parser.error("--line must be at least 1")
    if args.source.resolve() == args.output.resolve():
        parser.error("The review file must have a different path from the source.")

    with args.source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line_number == args.line:
                record = review_record(json.loads(line))
                break
        else:
            parser.error(f"Source file has no line {args.line}.")

    record["source"] = {"file": str(args.source), "line": args.line}
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
