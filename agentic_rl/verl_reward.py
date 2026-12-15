"""Score native tool rollouts while preserving chat turn boundaries."""

import asyncio
from collections import defaultdict
from importlib.util import find_spec
import os
from pathlib import Path
import sys

legacy_reward_loop = find_spec("verl.experimental.reward_loop") is None
if legacy_reward_loop:
    from verl.experimental.reward.reward_loop import NaiveRewardLoopManager
    from verl.experimental.reward.reward_loop import register as register_reward_loop
    from verl.workers.reward_manager import register as register_reward_manager
    from verl.workers.reward_manager.naive import NaiveRewardManager
else:
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as NaiveRewardLoopManager

sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.getenv("GRPO_REWARD_PROFILE") == "grounded_single_product":
    from grounded_reward import compute_score
else:
    from reward_async import compute_score


async def _score_item(item, tokenizer, scorer):
    response_ids = item.batch["responses"]
    response_mask = item.batch["attention_mask"][-len(response_ids):].bool()
    prompt_ids = item.batch["prompts"]
    prompt_mask = item.batch["attention_mask"][:len(prompt_ids)].bool()
    response = tokenizer.decode(response_ids[response_mask], skip_special_tokens=False)
    prompt_tail = tokenizer.decode(prompt_ids[prompt_mask][-12:], skip_special_tokens=False)
    if not response.startswith("<|im_start|>assistant"):
        prefix = "<|im_start|>assistant\n"
        if prompt_tail.rstrip().endswith("<think>") and not response.lstrip().startswith("<think>"):
            prefix += "<think>\n"
        response = prefix + response

    metadata = item.non_tensor_batch
    extra_info = dict(metadata.get("extra_info") or {})
    extra_info.update(metadata.get("tool_extra_fields") or {})
    scores = await scorer(
        data_source=metadata["data_source"],
        solution_str=response,
        ground_truth=metadata["reward_model"]["ground_truth"],
        extra_info=extra_info,
    )
    return scores, int(response_mask.sum())


class ShoppingCompanionRewardLoop(NaiveRewardLoopManager):
    async def run_single(self, data):
        scores, _ = await _score_item(data[0], self.tokenizer, self.compute_score)
        return {"reward_score": scores["score"], "reward_extra_info": scores}


if legacy_reward_loop:
    import torch

    @register_reward_manager("shopping_companion")
    class ShoppingCompanionRewardManager(NaiveRewardManager):
        def __call__(self, data, return_dict=False):
            if "rm_scores" in data.batch:
                return super().__call__(data, return_dict=return_dict)

            async def score_batch():
                return await asyncio.gather(*(
                    _score_item(data[index], self.tokenizer, self.compute_score) for index in range(len(data))
                ))

            results = asyncio.run(score_batch())
            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            reward_extra_info = defaultdict(list)
            for index, (scores, response_length) in enumerate(results):
                if response_length:
                    reward_tensor[index, response_length - 1] = scores["score"]
                for key, value in scores.items():
                    reward_extra_info[key].append(value)
            if return_dict:
                return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
            return reward_tensor

    register_reward_loop("shopping_companion")(ShoppingCompanionRewardLoop)
