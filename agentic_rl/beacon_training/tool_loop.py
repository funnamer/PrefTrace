"""Capture BEACON turn spans and observations in the native tool loop."""

from contextvars import ContextVar
from itertools import groupby

from agentic_rl.shopping_tool_loop import ShoppingToolAgentLoop
from util.shopping_rules import MEMORY_TOOLS

_BEACON_TOKENS = ContextVar("shopping_beacon_tokens")
_OBSERVED_TOOLS = MEMORY_TOOLS | {"product_search", "product_view"}


class BeaconToolAgentLoop(ShoppingToolAgentLoop):
    async def run(self, *args, **kwargs):
        tracking = {"turn": 0, "tokens": []}
        reset = _BEACON_TOKENS.set(tracking)
        try:
            output = await super().run(*args, **kwargs)
        finally:
            _BEACON_TOKENS.reset(reset)
        if output is None:
            return None
        turns = tracking["tokens"][:self.response_length]
        if len(turns) != len(output.response_mask) or any(
            bool(turn) != bool(mask) for turn, mask in zip(turns, output.response_mask, strict=True)
        ):
            raise ValueError("BEACON turn metadata does not match the rollout response mask.")
        start = 0
        spans = {}
        for turn, tokens in groupby(turns):
            end = start + sum(1 for _ in tokens)
            if turn:
                spans[turn] = (start, end)
            start = end
        output.extra_fields.setdefault("beacon_observations", [])
        output.extra_fields["beacon_spans"] = spans
        return output

    def _track_beacon_merge(self, result, mask):
        tracking = _BEACON_TOKENS.get()
        tokens, _ = self.continuous_token_builder.align_response_metadata(result, tracking["tokens"])
        if result.kind == "assistant":
            tracking["turn"] += 1
            if result.appended_token_count:
                tokens[-result.appended_token_count:] = [tracking["turn"]] * result.appended_token_count
        if len(tokens) != len(mask):
            raise ValueError("BEACON metadata does not match the merged response.")
        tracking["tokens"] = tokens

    async def ct_merge_assistant_token(self, *args, **kwargs):
        result, mask, logprobs = await super().ct_merge_assistant_token(*args, **kwargs)
        self._track_beacon_merge(result, mask)
        return result, mask, logprobs

    async def ct_merge_context_msg(self, *args, **kwargs):
        result, mask, logprobs = await super().ct_merge_context_msg(*args, **kwargs)
        if len(mask) < self.response_length:
            self._track_beacon_merge(result, mask)
        return result, mask, logprobs

    def _prefill_empty_thinking(self, agent_data, *, after_tool=False):
        before = len(agent_data.response_mask)
        accepted = super()._prefill_empty_thinking(agent_data, after_tool=after_tool)
        _BEACON_TOKENS.get()["tokens"].extend([0] * (len(agent_data.response_mask) - before))
        return accepted

    async def _handle_processing_tools_state(self, agent_data):
        tool = agent_data.tool_calls[0].name
        before = len(agent_data.messages)
        previous_mask = agent_data.response_mask
        state = await super()._handle_processing_tools_state(agent_data)
        if tool in _OBSERVED_TOOLS and agent_data.response_mask is not previous_mask:
            turn = _BEACON_TOKENS.get()["turn"]
            observations = agent_data.extra_fields.setdefault("beacon_observations", [])
            observations.extend(
                (turn, tool, message["content"]) for message in agent_data.messages[before:]
                if message["role"] == "tool" and isinstance(message["content"], str)
            )
        return state
