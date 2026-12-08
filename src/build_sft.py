"""Export single-stage traces as structured tool-use examples for LLaMA-Factory."""

import argparse
from collections import Counter
import random

import tiktoken
from tqdm import tqdm
import ujson as json

from one_stage_agent import training_tools
from prompt.agent import one_stage_prompt
from util.shopping_rules import TERMINAL_TOOL_PARAMETERS, validated_tool_arguments
from util.trajectory import accepted_terminal_call, migrate_recorded_tool_call, native_message, native_tool_calls


def training_reply(message, tools):
    calls = message.get("tool_calls", [])
    if len(calls) != 1:
        return None
    call = next(native_tool_calls(message), None)
    if call is None:
        return None
    name, arguments = migrate_recorded_tool_call(call["name"], call["arguments"])
    if validated_tool_arguments(name, json.dumps(arguments), tools) is None:
        return None
    # LLaMA-Factory renders this structured call with the model template.
    return {"role": "function", "content": json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)}


def training_target(step, tools):
    message = native_message(step)
    reply = training_reply(message, tools)
    if reply is None:
        return None
    name = message["tool_calls"][0]["function"]["name"]
    return reply if name not in TERMINAL_TOOL_PARAMETERS or step.get("termination") == name else None


def training_history(messages, tools):
    if len(messages) < 2 or messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return None
    history = [{"role": "user", "content": messages[1]["content"]}]
    pending = None
    for message in messages[2:]:
        if pending is not None:
            if message.get("role") != "tool" or message.get("tool_call_id") != pending:
                return None
            history.append({"role": "observation", "content": message["content"]})
            pending = None
        else:
            calls = message.get("tool_calls", [])
            if message.get("role") != "assistant" or len(calls) != 1:
                return None
            reply = training_reply(message, tools)
            pending = calls[0].get("id")
            if not reply or pending is None:
                return None
            history.append(reply)
    return history if pending is None else None


def build_sft(args):
    tools = training_tools()
    schema = json.dumps(tools, ensure_ascii=False)
    encoder = tiktoken.get_encoding("cl100k_base")
    common_length = len(encoder.encode_ordinary(one_stage_prompt + "\n" + schema))
    question_ids = set()
    counts = Counter()
    examples = []

    for filename in args.rs_files.split(","):
        with open(filename) as source:
            for line in tqdm(source, desc=f"Building SFT data for {filename}"):
                if not line.strip():
                    continue
                trace = json.loads(line)
                if (
                    not trace or any(step.get("stage") != "one_stage" for step in trace)
                    or accepted_terminal_call(trace[-1]) is None
                ):
                    continue
                question_id = trace[0]["extra_info"]["question_id"]
                if question_id in question_ids:
                    continue
                saved = False
                for step in trace:
                    if step.get("rejected"):
                        continue
                    reply = training_target(step, tools)
                    history = training_history(step["prompt"], tools)
                    if reply is None or history is None:
                        continue
                    messages = [*history, reply]
                    length = common_length + sum(len(encoder.encode_ordinary(m["content"])) for m in messages)
                    if length >= args.cutoff_len:
                        continue
                    examples.append({"system": one_stage_prompt, "tools": schema, "messages": messages})
                    counts[json.loads(reply["content"])["name"]] += 1
                    saved = True
                if saved:
                    question_ids.add(question_id)

    if not examples:
        raise ValueError("No action-only SFT steps found in newly sampled trajectories with accepted terminal tool calls.")

    random.Random(42).shuffle(examples)
    with open(args.sft_file, "w") as output:
        if args.sft_file.endswith(".jsonl"):
            for example in examples:
                output.write(json.dumps(example, ensure_ascii=False) + "\n")
        else:
            json.dump(examples, output, ensure_ascii=False, indent=4)
    print(f"Exported {len(examples)} steps from {len(question_ids)} trajectories: {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rs_files", required=True)
    parser.add_argument("--sft_file", required=True)
    parser.add_argument("--cutoff_len", type=int, default=16384)
    build_sft(parser.parse_args())
