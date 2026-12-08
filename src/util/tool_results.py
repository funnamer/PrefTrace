import json
import re


PRODUCT_SEARCH_LIMIT = 20


def encode_tool_result(result):
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def decode_tool_result(content):
    if isinstance(content, dict):
        return content
    if isinstance(content, str) and content.startswith("{"):
        try:
            result = json.loads(content)
        except ValueError:
            return None
        if isinstance(result, dict):
            return result
    return None


def product_search_result(products):
    fields = ("product_id", "product_name", "shop_id", "price")
    return {"products": [{key: product[key] for key in fields} for product in products[:PRODUCT_SEARCH_LIMIT]]}


def product_view_result(product_id, product):
    if product is None:
        return {"product_id": product_id, "error": "Product details not found."}
    return {
        "product_id": product_id,
        "attributes": product.get("attributes") or {},
        "options": [option for option in product.get("options") or [] if option],
    }


_SEARCH_NOTE = re.compile(r"^\[Date: ([^\n]*?), Index: (\d+)\] ([^\n:]+): ", re.MULTILINE)
_SESSION_NOTE = re.compile(r"^\[Date: ([^\n]*)\]\n|^\[Index: (\d+)\] ([^\n:]+): ", re.MULTILINE)


def memory_search_result(indices, text):
    if isinstance(text, list):
        return {"memories": text}
    if not indices:
        return {"memories": []}
    matches = list(_SEARCH_NOTE.finditer(text))
    if [int(match[2]) for match in matches] != indices:
        return {"indices": indices, "content": text}
    ends = [match.start() for match in matches[1:]] + [len(text)]
    memories = []
    for match, end in zip(matches, ends):
        content = text[match.end():end].removesuffix("\n\n----------\n\n")
        memories.append({"index": int(match[2]), "date": match[1], "role": match[3], "content": content})
    return {"memories": memories}


def memory_session_result(indices, text):
    if isinstance(text, list):
        return {"turns": text}
    matches = list(_SESSION_NOTE.finditer(text))
    if [int(match[2]) for match in matches if match[2]] != list(indices):
        return {"indices": list(indices), "content": text}
    ends = [match.start() for match in matches[1:]] + [len(text)]
    date = ""
    turns = []
    for match, end in zip(matches, ends):
        if match[1] is not None:
            date = match[1]
            continue
        content = text[match.end():end].rstrip("\n")
        turns.append({"index": int(match[2]), "date": date, "role": match[3], "content": content})
    return {"turns": turns}


def memory_view_result(sessions):
    unique_sessions = {}
    errors = []
    for requested, indices, content in sessions:
        if not indices:
            errors.append({"index": requested, "error": content})
        elif tuple(indices) not in unique_sessions:
            unique_sessions[tuple(indices)] = memory_session_result(indices, content)
    result = {"sessions": list(unique_sessions.values())}
    if errors:
        result["errors"] = errors
    return result


def terminal_tool_result(accepted, message, *, product_id=None, reason=None):
    if not accepted:
        return {"accepted": False, "error": message}
    if product_id is not None:
        return {"accepted": True, "product_id": product_id, "answer": reason}
    return {"accepted": True, "reason": reason}


def fit_tool_result(content, limit):
    """Keep bounded tool messages parseable when the rollout has a character limit."""
    if limit is None or len(content) <= limit:
        return content
    result = decode_tool_result(content)
    if result is not None:
        for field in ("products", "memories", "sessions", "summaries", "options"):
            items = result.get(field)
            if isinstance(items, list) and items:
                shortened = {**result, field: [], "truncated": True}
                while items:
                    items = items[:-1]
                    shortened[field] = items
                    candidate = encode_tool_result(shortened)
                    if len(candidate) <= limit:
                        return candidate
                break
    error = encode_tool_result({"error": "Tool result exceeded the size limit.", "truncated": True})
    return error if len(error) <= limit else "{}"
