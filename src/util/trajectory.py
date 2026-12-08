import json
import re

from util.shopping_rules import (
    FINISH_WITHOUT_PURCHASE, FINISH_WITHOUT_PURCHASE_ACCEPTED,
    RECOMMEND_PRODUCT, RECOMMEND_PRODUCT_ACCEPTED, RECOMMENDATION, TERMINAL_TOOL_PARAMETERS, ProductEvidence,
    validated_tool_arguments,
)

from util.tool_results import decode_tool_result

_TURN_HEADER = re.compile(r"<\|im_start\|>(assistant|user|tool|system)\n")
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def migrate_recorded_search_call(name, arguments):
    """Convert a saved single-query call to the current tool schema."""
    if name == "mem_search":
        name = "mem_semantic_search"
    if name in {"mem_semantic_search", "mem_keyword_search", "web_search"} and isinstance(arguments, dict):
        queries = arguments.get("queries")
        if arguments.keys() == {"queries"} and isinstance(queries, list) and len(queries) == 1:
            arguments = {"query": queries[0]}
    return name, arguments


def migrate_recorded_tool_call(name, arguments):
    """Convert archived calls when one scalar value represents the recorded action."""
    name, arguments = migrate_recorded_search_call(name, arguments)
    if not isinstance(arguments, dict):
        return name, arguments
    if name == "mem_view" and arguments.keys() == {"indices"}:
        indices = arguments["indices"]
        if isinstance(indices, list) and len(indices) == 1:
            arguments = {"index": indices[0]}
    elif name == "product_view" and arguments.keys() == {"product_ids"}:
        product_ids = arguments["product_ids"]
        if isinstance(product_ids, list) and len(product_ids) == 1:
            arguments = {"product_id": product_ids[0]}
    elif name == FINISH_WITHOUT_PURCHASE and arguments.keys() == {"reason", "rejected_candidates"}:
        arguments = {"reason": arguments["reason"]}
    return name, arguments


def single_product_id(answer: str) -> str | None:
    """Read the single recommendation marker from final assistant text."""
    match = RECOMMENDATION.search(answer)
    return match[1] if match and answer.count("@REC::") == 1 else None


def native_final_answer(transcript: str) -> str:
    """Read the last assistant turn from a Qwen rollout or a standalone reply."""
    last_turn = None
    for turn in _TURN_HEADER.finditer(transcript):
        last_turn = turn
    if last_turn is not None:
        if last_turn[1] != "assistant":
            return ""
        transcript = transcript[last_turn.end():]
    answer = transcript.split("<|im_end|>", 1)[0].strip()
    if answer.startswith("<think>"):
        _, _, answer = answer.partition("</think>")
        answer = answer.strip()
    if "<tool_call" in answer or "<function=" in answer:
        return ""
    return answer


def rollout_tool_results(transcript: str):
    pending = None
    turns = list(_TURN_HEADER.finditer(transcript))
    for index, turn in enumerate(turns):
        end = turns[index + 1].start() if index + 1 < len(turns) else len(transcript)
        content = transcript[turn.end():end].split("<|im_end|>", 1)[0]
        if turn[1] == "assistant":
            pending = None
            calls = _TOOL_CALL.findall(content)
            if len(calls) == 1:
                call = calls[0]
                if call.startswith("<function="):
                    pending = call[len("<function="):].split(">", 1)[0]
                else:
                    try:
                        pending = json.loads(call)["name"]
                    except (KeyError, TypeError, ValueError):
                        continue
        elif isinstance(pending, str) and turn[1] in {"user", "tool"}:
            output = _TOOL_RESPONSE.fullmatch(content.strip())
            if output:
                yield pending, output[1]
            pending = None


def rollout_product_evidence(transcript: str) -> ProductEvidence:
    evidence = ProductEvidence()
    for name, output in rollout_tool_results(transcript):
        evidence.observe(name, output)
    return evidence


def rollout_terminal_result(transcript: str):
    turns = list(_TURN_HEADER.finditer(transcript))
    if not turns:
        return None
    last = turns[-1]
    if last[1] == "assistant" and re.fullmatch(
        r"\s*(?:<think>\s*(?:</think>\s*)?)?", transcript[last.end():],
    ):
        # veRL may append an empty generation prefix after the terminal tool result.
        turns.pop()
    if not turns or turns[-1][1] not in {"user", "tool"}:
        return None
    final_tool_text = transcript[turns[-1].end():].split("<|im_end|>", 1)[0].strip()
    tool_result = _TOOL_RESPONSE.fullmatch(final_tool_text)
    if tool_result is None:
        return None
    last_result = None
    for last_result in rollout_tool_results(transcript):
        pass
    if last_result and last_result[1] == tool_result[1]:
        return last_result
    return None


def rollout_finished_without_purchase(transcript: str) -> bool:
    return finished_without_purchase_result(rollout_terminal_result(transcript))


def finished_without_purchase_result(result):
    if result is None or result[0] != FINISH_WITHOUT_PURCHASE:
        return False
    output = decode_tool_result(result[1])
    if output is not None:
        return output.get("accepted") is True
    return result[1] == FINISH_WITHOUT_PURCHASE_ACCEPTED


def native_product_evidence(messages) -> ProductEvidence:
    evidence = ProductEvidence()
    pending = None
    for message in messages:
        if message["role"] == "assistant":
            calls = message.get("tool_calls", [])
            pending = calls[0] if len(calls) == 1 else None
        elif message["role"] == "tool" and pending and message.get("tool_call_id") == pending.get("id"):
            evidence.observe(pending["function"]["name"], message["content"])
            pending = None
    return evidence


class NativeTrajectoryError(ValueError):
    pass


def native_message(step):
    message = step.get("assistant_message")
    # Offline analysis can also read trajectories from archived experiments.
    if not isinstance(message, dict) or message.get("role") != "assistant" or step.get("stage") not in {"stage_1", "stage_2", "one_stage"}:
        raise NativeTrajectoryError("Expected a native trajectory with stage and assistant_message fields.")
    return message


def invalid_tool_turns(trace, tools):
    invalid = []
    for turn, step in enumerate(trace, 1):
        message = step.get("assistant_message")
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if (step.get("rejected") or step.get("environment_error")
                or not isinstance(calls, list) or len(calls) != 1):
            invalid.append(turn)
            continue
        function = calls[0].get("function") if isinstance(calls[0], dict) else None
        if not isinstance(function, dict) or validated_tool_arguments(
            function.get("name"), function.get("arguments"), tools,
        ) is None:
            invalid.append(turn)
    return invalid


def step_answer(step, stage=None):
    message = native_message(step)
    answer_stages = {"stage_2", "one_stage"} if stage is None else {stage}
    if step["stage"] in answer_stages and not step.get("rejected"):
        if step.get("termination") == RECOMMEND_PRODUCT:
            return recommendation_result_answer(step.get("terminal_tool_response") or "")
        if not message.get("tool_calls"):
            return (message.get("content") or "").strip()
    return ""


def recommendation_result_answer(result):
    structured = decode_tool_result(result)
    if structured is not None:
        answer = structured.get("answer")
        product_id = structured.get("product_id")
        if structured.get("accepted") is True and isinstance(answer, str) and isinstance(product_id, str):
            if re.fullmatch(r"[0-9]+", product_id) and answer.strip():
                return f"{answer.strip()}\n\n@REC::{product_id}@"
        return ""
    return result[len(RECOMMEND_PRODUCT_ACCEPTED):] if isinstance(result, str) and result.startswith(RECOMMEND_PRODUCT_ACCEPTED) else ""


def native_tool_calls(message):
    for call in message.get("tool_calls", []):
        try:
            function = call["function"]
            arguments = json.loads(function["arguments"])
            if function["name"] and isinstance(arguments, dict):
                yield {"name": function["name"], "arguments": arguments}
        except (KeyError, TypeError, ValueError):
            continue


def accepted_terminal_call(step):
    name = step.get("termination")
    if step.get("rejected") or name not in TERMINAL_TOOL_PARAMETERS:
        return None
    message = native_message(step)
    if len(message.get("tool_calls", [])) != 1:
        return None
    call = next(native_tool_calls(message), None)
    return call if call and call["name"] == name else None
