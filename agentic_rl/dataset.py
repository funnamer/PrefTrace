import sys
from pathlib import Path

from verl.utils.dataset.rl_dataset import RLHFDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt.agent import one_stage_prompt


class ShoppingCompanionDataset(RLHFDataset):
    def _build_messages(self, example, *args, **kwargs):
        if example.get("ability") in {"stage_1", "stage_2"}:
            raise ValueError("GRPO requires one_stage examples. Rebuild this split with agentic_rl/data_preprocess.py.")
        messages = super()._build_messages(example, *args, **kwargs)
        if example.get("ability") == "one_stage":
            messages[0] = {**messages[0], "content": one_stage_prompt}
        return messages

    def __getitem__(self, index):
        row = super().__getitem__(index)
        tools = dict(row.get("tools_kwargs") or {})
        legacy_semantic = tools.pop("mem_search", None)
        if legacy_semantic and not tools.get("mem_semantic_search"):
            tools["mem_semantic_search"] = legacy_semantic
        if tools.get("mem_semantic_search") and not tools.get("mem_keyword_search"):
            tools["mem_keyword_search"] = tools["mem_semantic_search"]
        row["tools_kwargs"] = tools
        return row
