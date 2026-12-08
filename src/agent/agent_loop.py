import os
import sys
import time
import copy
from typing import Dict, Any, List, Optional
from queue import Queue

import ujson as json
import portalocker
from tqdm import tqdm
from pydantic import BaseModel, PrivateAttr

from tools import all_tools
from util.llm import CompletionRequest
from util.tool_results import encode_tool_result, terminal_tool_result
from util.shopping_rules import (
    INVALID_TOOL_ERROR, RECOMMEND_PRODUCT, RECOMMEND_PRODUCT_ACCEPTED, SINGLE_TOOL_ERROR,
    TERMINAL_TOOL_PARAMETERS, ProductEvidence, validated_tool_arguments,
)
from mem.retriever import ConversationDTO


class AgentLoop(BaseModel):
    conversation_id: str
    conversation: ConversationDTO
    model: str

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    max_steps: int = 20
    cur_step: int = 0
    toolmap: dict[str, Any] = {toolclass().name: toolclass() for toolclass in all_tools}
    messages: list[Dict[str, Any]] = []
    tracker: List[Dict[str, Any]] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _product_evidence: ProductEvidence = PrivateAttr(default_factory=ProductEvidence)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def clear_messages(self):
        self.messages.clear()
        self._product_evidence = ProductEvidence()

    def run_native_dialogue(
        self, client, stage, instructions, query, tool_names, *, tool_schemas=None, request_options=None
    ):
        self.clear_messages()
        self.add_message("system", instructions)
        self.add_message("user", query)
        tools = tool_schemas if tool_schemas is not None else [
            self.toolmap[name].to_openai_tool() for name in tool_names
        ]
        thinking_disabled = (request_options or {}).get("extra_body", {}).get("thinking", {}).get("type") == "disabled"

        while self.cur_step < self.max_steps:
            self.cur_step += 1
            result = client.batch_complete([CompletionRequest(
                messages=self.messages,
                model=self.model,
                max_tokens=8192,
                extra_kwargs={"tools": tools, "tool_choice": "auto", **(request_options or {})},
            )])[0]
            if not result.success:
                print(f"Completion failed in {stage}: {result.error}", file=sys.stderr)
                if self.tracker:
                    self.tracker[-1]["completion_failed"] = True
                return None

            choice = result.raw_response.choices[0]
            assistant = choice.message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True)
            if result.reasoning_content is not None or (self.model == "deepseek-flash" and not thinking_disabled):
                assistant["reasoning_content"] = result.reasoning_content or ""
            if choice.finish_reason not in {"stop", "tool_calls"}:
                return None

            calls = assistant.get("tool_calls", [])
            content = (assistant.get("content") or "").strip()
            self.prompt_tokens = result.prompt_tokens
            self.completion_tokens = result.completion_tokens
            call_ids = [call.get("id") for call in calls]
            if calls and (not all(call_ids) or len(set(call_ids)) != len(calls)):
                self.record_step(content, stage=stage, assistant_message=assistant, rejected=True, error=INVALID_TOOL_ERROR)
                return None
            if len(calls) == 1:
                function = calls[0].get("function") or {}
                name = function.get("name")
                arguments = validated_tool_arguments(name, function.get("arguments"), tools)
                if name not in tool_names or arguments is None:
                    self.record_step(content, stage=stage, assistant_message=assistant, rejected=True, error=INVALID_TOOL_ERROR)
                    return None
            elif not calls:
                self.record_step(content, stage=stage, assistant_message=assistant, rejected=True, error=INVALID_TOOL_ERROR)
                return None

            finish_result = None
            search_rejection = None
            if len(calls) == 1 and name in TERMINAL_TOOL_PARAMETERS:
                finish_result = self.toolmap[name].execute(evidence=self._product_evidence, **arguments)
            elif len(calls) == 1 and name == "product_search":
                search_rejection = self._product_evidence.product_search_rejection()
            trace_fields = {"stage": stage, "assistant_message": assistant}
            if len(calls) > 1:
                trace_fields["environment_error"] = SINGLE_TOOL_ERROR
            elif search_rejection:
                trace_fields.update(environment_error=search_rejection, rejected=True, tool_result={"error": search_rejection})
            if finish_result is not None:
                accepted, tool_output = finish_result
                terminal_result = terminal_tool_result(
                    accepted, tool_output, product_id=arguments.get("product_id"), reason=arguments["reason"],
                )
                trace_fields["terminal_tool_response"] = terminal_result
                if accepted:
                    trace_fields["termination"] = name
                else:
                    trace_fields["rejected"] = True
            self.record_step(content, **trace_fields)
            self.messages.append(assistant)
            if len(calls) > 1:
                # Native APIs require one response for each request ID.
                for call in calls:
                    self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": encode_tool_result({"error": SINGLE_TOOL_ERROR})})
                continue
            if search_rejection:
                self.messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": encode_tool_result({"error": search_rejection})})
                continue
            if finish_result is not None:
                self.messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": encode_tool_result(terminal_result)})
                if accepted:
                    if name == RECOMMEND_PRODUCT:
                        return tool_output.removeprefix(RECOMMEND_PRODUCT_ACCEPTED)
                    return arguments["reason"].strip()
                continue

            try:
                output = self.toolmap[name].execute(**arguments, conversation_id=self.conversation_id)
            except Exception as error:
                output = {"error": f"Tool {name} failed ({type(error).__name__}). Retry if needed."}
            self.tracker[-1]["tool_result"] = output
            self._product_evidence.observe(name, output, arguments)
            self.messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": encode_tool_result(output)})
        return None

    def record_step(self, content: str, **fields):
        trace = {
            **fields,
            "data_source": "shopping_companion",
            "prompt": self.messages,
            "ability": "agent",
            "reward_model": {
                "style": "rule",
                "ground_truth": content,
            },
            "extra_info": {
                "max_steps": self.max_steps,
                "cur_steps": self.cur_step,
                "question_id": self.conversation.question_id,
                "question_type": self.conversation.question_type,
                "question": self.conversation.question,
                "question_date": self.conversation.question_date,
                "timestamp": int(time.time() * 1000),
                "model": self.model,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            },
        }
        self.tracker.append(copy.deepcopy(trace))

    def run(self):
        raise NotImplementedError


def producer(queue: Queue, hyp_file: str, ref_file: str, threads: int):
    # Load had questions from hypothesis file
    had_question_ids = set()
    if os.path.exists(hyp_file):
        with open(hyp_file, "r") as fin:
            portalocker.lock(fin, portalocker.LOCK_EX)
            for line in fin:
                jsonarr = json.loads(line.strip())
                if not jsonarr or jsonarr[-1].get("completion_failed"):
                    continue
                question_id = jsonarr[0].get("extra_info", {}).get("question_id")
                if not question_id:
                    continue
                had_question_ids.add(question_id)
            portalocker.unlock(fin)

    # Load remaining questions from reference file
    with open(ref_file, "r") as fin:
        for line in tqdm(fin, desc="Loading remaining questions from reference file: "):
            item = json.loads(line.strip())
            item = ConversationDTO(**item)

            if item.question_id in had_question_ids:
                continue

            queue.put(item)
            had_question_ids.add(item.question_id)

    # Put None to the queue to indicate the end of the questions
    for _ in range(threads):
        queue.put(None)


def consumer(
    AgentClass: AgentLoop,
    queue: Queue,
    hyp_file: str,
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
):
    while True:
        item = queue.get()
        if item is None:
            break
        conversation_id = item.question_id.rsplit("_", 1)[0]
        agent = AgentClass(
            conversation_id=conversation_id,
            conversation=item,
            model=model,
            base_url=base_url,
            api_key=api_key,
                )
        agent.run()
        with open(hyp_file, "a") as fout:
            portalocker.lock(fout, portalocker.LOCK_EX)
            fout.write(json.dumps(agent.tracker) + "\n")
            portalocker.unlock(fout)
