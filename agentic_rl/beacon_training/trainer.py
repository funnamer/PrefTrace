"""Add per-turn BEACON advantages to veRL's synchronous GRPO trainer."""

import math
import os

import hydra
import ray
import torch
import transfer_queue as tq
from tensordict import TensorDict

from agentic_rl.beacon_training.advantages import group_local_advantages
from agentic_rl.scheduled_grpo import ScheduledPPOTrainer, _TaskRunner
from verl.trainer import main_ppo
from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer


class BeaconPPOTrainer(ScheduledPPOTrainer):
    def __init__(self, config):
        self.beacon_weight = float(os.getenv("GRPO_BEACON_WEIGHT", "1"))
        gamma = float(os.getenv("GRPO_BEACON_GAMMA", "0.95"))
        if not 0 < gamma <= 1 or not math.isfinite(self.beacon_weight) or self.beacon_weight < 0:
            raise ValueError("BEACON requires 0 < gamma <= 1 and a finite nonnegative weight.")
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError("Shopping BEACON requires the GRPO global advantage estimator.")
        super().__init__(config)

    def _save_checkpoint(self):
        schedule = self.config.trainer.get("checkpoint_steps")
        if schedule is None:
            return PPOTrainerSync._save_checkpoint(self)
        return super()._save_checkpoint()

    def _compute_advantage(self, batch, metrics):
        batch = super()._compute_advantage(batch, metrics)
        if not self.beacon_weight:
            return batch

        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["extra_fields", "response_mask", "advantages", "returns"],
        )
        metadata = data.pop("extra_fields").tolist()
        # ShoppingToolAgentLoop emits one response per sampled session.
        uids = []
        sessions = set()
        for key in batch.keys:
            uid, session, output_index = key.rsplit("_", 2)
            if output_index != "0" or (uid, session) in sessions:
                raise ValueError("Shopping BEACON expects one response per rollout.")
            uids.append(uid)
            sessions.add((uid, session))
        # veRL pads incomplete batches with zero-mask rows that copy real rollout metadata.
        padding = [tag.get("is_padding", False) for tag in batch.tags]
        phases = [
            {} if is_padding else item["reward_extra_info"]["beacon_phases"]
            for item, is_padding in zip(metadata, padding, strict=True)
        ]
        local, groups = group_local_advantages(uids, phases)
        prompt_count = len({uid for uid, is_padding in zip(uids, padding, strict=True) if not is_padding})

        for phase in ("memory", "product"):
            phase_groups = [values for (_, name), values in groups.items() if name == phase]
            values = [value for group in phase_groups for value in group]
            prefix = f"beacon/{phase}"
            metrics[f"{prefix}/eligible_rollouts"] = len(values)
            metrics[f"{prefix}/zero_rollouts"] = sum(value == 0.0 for value in values)
            metrics[f"{prefix}/eligible_per_group"] = len(values) / max(1, prompt_count)
            metrics[f"{prefix}/mean_shaped_reward"] = math.fsum(values) / max(1, len(values))
            metrics[f"{prefix}/min_shaped_reward"] = min(values, default=0.0)
            metrics[f"{prefix}/max_shaped_reward"] = max(values, default=0.0)

        deltas = []
        for mask, turns, item in zip(data["response_mask"].unbind(), local, metadata, strict=True):
            delta = torch.zeros_like(mask, dtype=torch.float32)
            for turn, advantage in turns.items():
                start, end = item["beacon_spans"][turn]
                if not 0 <= start < end <= mask.numel():
                    raise ValueError("BEACON turn span is outside the response.")
                delta[start:end] = self.beacon_weight * advantage
            deltas.append(delta * mask)
        updated = {}
        for name in ("advantages", "returns"):
            rows = [row + delta for row, delta in zip(data[name].unbind(), deltas, strict=True)]
            updated[name] = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
        return tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict(updated, batch_size=len(batch)),
        )


@ray.remote
class BeaconTaskRunner(_TaskRunner):
    def run(self, config):
        # Trainer registration is process-local. Ray runs this method in a fresh worker.
        register_trainer("shopping_beacon_sync")(BeaconPPOTrainer)
        config.trainer.v1.trainer_mode = "shopping_beacon_sync"
        return super().run(config)


@hydra.main(config_path=None, config_name="agentic_multiturn_grpo", version_base=None)
def main(config):
    main_ppo.auto_set_device(config)
    main_ppo.validate_config(
        config=config,
        use_reference_policy=main_ppo.need_reference_policy(config),
        use_critic=main_ppo.need_critic(config),
    )
    main_ppo.run_ppo(config, task_runner_class=BeaconTaskRunner)


if __name__ == "__main__":
    main()
