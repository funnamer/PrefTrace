"""Use ordinary token positions for text-only Shopping Companion rollouts."""

import ray
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ
from verl.utils.model import compute_position_id_with_mask


# The veRL worker is already decorated with ray.remote. Extend its original class.
_AgentLoopWorker = AgentLoopWorkerTQ.__ray_metadata__.modified_class.__ray_actor_class__


@ray.remote
class ShoppingCompanionAgentLoopWorker(_AgentLoopWorker):
    def _compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs=None):
        if multi_modal_inputs.get("image_grid_thw") is None and multi_modal_inputs.get("video_grid_thw") is None:
            multi_modal_inputs.pop("mm_token_type_ids", None)
            return compute_position_id_with_mask(attention_mask)
        return super()._compute_position_ids(input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs)


class ShoppingCompanionAgentLoopManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ShoppingCompanionAgentLoopWorker
