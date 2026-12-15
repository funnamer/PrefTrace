from pathlib import Path
import json
import os
import sys

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import ToolResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from util.tool_results import decode_tool_result, encode_tool_result
from util.shopping_rules import (
    MEMORY_TOOLS, SEARCH_TOOLS, SINGLE_TOOL_ERROR, TERMINAL_TOOL_PARAMETERS,
    ProductEvidence, multiple_tool_requests, validated_tool_arguments,
)


_REJECTED_TOOL = "__shopping_turn_error"
_GROUNDED_REWARD = os.getenv("GRPO_REWARD_PROFILE") == "grounded_single_product"


class ShoppingToolAgentLoop(ToolAgentLoop):
    @staticmethod
    def _restore_terminal_parameters(schemas):
        # veRL's schema model drops constraints and nested properties.
        return [
            {**tool, "function": {**tool["function"], "parameters": TERMINAL_TOOL_PARAMETERS[tool["function"]["name"]]}}
            if tool["function"]["name"] in TERMINAL_TOOL_PARAMETERS else tool
            for tool in schemas
        ]

    def _prefill_empty_thinking(self, agent_data, *, after_tool=False):
        if self.apply_chat_template_kwargs.get("enable_thinking") is not False:
            return True
        # The Qwen3 Thinking template always opens a thinking block.
        tail = self.tokenizer.decode(agent_data.prompt_ids[-12:])
        if not tail.rstrip().endswith("<think>"):
            return True
        prefix = self.tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
        if after_tool and len(agent_data.response_mask) + len(prefix) >= self.response_length:
            return False
        agent_data.prompt_ids.extend(prefix)
        if after_tool:
            agent_data.response_mask.extend([0] * len(prefix))
            if agent_data.response_logprobs:
                agent_data.response_logprobs.extend([0.0] * len(prefix))
        return True

    async def _handle_pending_state(self, agent_data, sampling_params):
        self.tool_schemas = self._restore_terminal_parameters(self.tool_schemas)
        if hasattr(agent_data, "_active_tool_schemas"):
            agent_data._active_tool_schemas = self._restore_terminal_parameters(agent_data._active_tool_schemas)
        state = await super()._handle_pending_state(agent_data, sampling_params)
        self._prefill_empty_thinking(agent_data)
        return state

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        # veRL copies the rollout weight versions only while extra_fields is empty.
        if _GROUNDED_REWARD and "grounded_observations" not in agent_data.extra_fields:
            agent_data.extra_fields.update(
                grounded_observations=[], grounded_terminal=None, grounded_policy_violations=0,
            )
        response = self.tokenizer.decode(agent_data.response_ids)
        if len(agent_data.response_mask) >= self.response_length:
            return state
        reached_turn_limit = (
            self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns
        ) or (self.max_user_turns and agent_data.user_turns >= self.max_user_turns)

        if multiple_tool_requests(response) or (
            state == AgentState.PROCESSING_TOOLS and len(agent_data.tool_calls) > 1
        ):
            if _GROUNDED_REWARD:
                agent_data.extra_fields["grounded_policy_violations"] += 1
            # Reuse veRL's tool-response formatting and bypass real tool dispatch.
            first = next(iter(agent_data.tool_calls), FunctionCall(name="", arguments="{}"))
            agent_data.tool_calls = [first.model_copy(update={"name": _REJECTED_TOOL, "arguments": encode_tool_result({"error": SINGLE_TOOL_ERROR})})]
            agent_data.shopping_stop_after_tool = reached_turn_limit
            return AgentState.PROCESSING_TOOLS
        if reached_turn_limit:
            # veRL stops before parsing the last allowed turn. Terminal tools may
            # still complete on that turn without another model generation.
            parser_args = []
            if hasattr(agent_data, "_active_tools"):
                parser_args.append([tool.tool_schema for tool in agent_data._active_tools.values()])
            content, calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids, *parser_args)
            if len(calls) != 1 or calls[0].name not in TERMINAL_TOOL_PARAMETERS:
                return state
            agent_data.tool_calls = calls
            if getattr(self, "enable_continuous_token", False):
                agent_data.messages.append(self._build_assistant_message(content, agent_data))
            state = AgentState.PROCESSING_TOOLS
        if state == AgentState.PROCESSING_TOOLS:
            call = agent_data.tool_calls[0]
            schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
            if "<tool_call>" not in response or "</tool_call>" not in response or (
                "<function=" in response and "</function>" not in response
            ) or (
                call.name in SEARCH_TOOLS and response.count("<parameter=query>") > 1
            ) or (
                call.name == "product_view" and response.count("<parameter=product_id>") > 1
            ) or response.count("<parameter=") != response.count("</parameter>") or (
                validated_tool_arguments(call.name, call.arguments, schemas) is None
            ):
                if _GROUNDED_REWARD:
                    agent_data.extra_fields["grounded_policy_violations"] += 1
                return AgentState.TERMINATED
        elif _GROUNDED_REWARD:
            last_turn = response.rsplit("<|im_start|>assistant\n", 1)[-1]
            if "<tool_call" in last_turn:
                agent_data.extra_fields["grounded_policy_violations"] += 1
        if reached_turn_limit:
            agent_data.shopping_stop_after_tool = True
        return state

    async def _handle_processing_tools_state(self, agent_data):
        call = agent_data.tool_calls[0]
        name = call.name
        if not hasattr(agent_data, "shopping_evidence"):
            agent_data.shopping_evidence = ProductEvidence()
        blocked_feedback = None
        if name in TERMINAL_TOOL_PARAMETERS:
            output, _, outcome = await self.tools[name].execute(
                agent_data.request_id, json.loads(call.arguments), evidence=agent_data.shopping_evidence,
            )
            agent_data.shopping_stop_after_tool = outcome["accepted"] or getattr(
                agent_data, "shopping_stop_after_tool", False,
            )
            blocked_feedback = output.text
            if _GROUNDED_REWARD:
                if outcome["accepted"]:
                    agent_data.extra_fields["grounded_terminal"] = (name, output.text)
                else:
                    agent_data.extra_fields["grounded_policy_violations"] += 1
        elif name == "product_search":
            rejection = agent_data.shopping_evidence.product_search_rejection()
            if rejection is not None:
                blocked_feedback = encode_tool_result({"error": rejection})
                if _GROUNDED_REWARD:
                    agent_data.extra_fields["grounded_policy_violations"] += 1
                    agent_data.extra_fields["grounded_observations"].append((name, blocked_feedback))
        if blocked_feedback is not None:
            agent_data.tool_calls = [call.model_copy(update={"name": _REJECTED_TOOL, "arguments": blocked_feedback})]
        previous_length = len(agent_data.messages)
        state = await super()._handle_processing_tools_state(agent_data)
        if getattr(agent_data, "shopping_stop_after_tool", False):
            return AgentState.TERMINATED
        if blocked_feedback is None and name in MEMORY_TOOLS | {"product_search", "product_view"}:
            for message in agent_data.messages[previous_length:]:
                if message["role"] == "tool" and isinstance(message["content"], str):
                    agent_data.shopping_evidence.observe(name, message["content"], json.loads(call.arguments))
                    if _GROUNDED_REWARD:
                        agent_data.extra_fields["grounded_observations"].append((name, message["content"]))
        if state == AgentState.GENERATING and not self._prefill_empty_thinking(agent_data, after_tool=True):
            return AgentState.TERMINATED
        return state

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        if tool_call.name == _REJECTED_TOOL:
            return ToolResponse(text=tool_call.arguments), None, {}
        agent_data.shopping_tool_response_limit = self.max_tool_response_length
        result, reward, metadata = await super()._call_tool(tool_call, tools_kwargs, agent_data)
        if result.text and decode_tool_result(result.text) is None:
            result.text = encode_tool_result({"error": result.text})
        return result, reward, metadata
