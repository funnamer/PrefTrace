"""Weight reload compatibility for the Qwen3.5 veRL worker."""

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from vllm.model_executor.model_loader import reload as weight_reload


def _finish_layerwise_reload(model, model_config, _device):
    weight_reload.finalize_layerwise_reload(model, model_config)


# veRL imports these names inside the worker's weight-sync RPC. vLLM 0.32
# exposes the equivalent layerwise operations with an older signature.
if not hasattr(weight_reload, "start_reload"):
    weight_reload.start_reload = weight_reload.initialize_layerwise_reload
    weight_reload.finish_reload = _finish_layerwise_reload


__all__ = ["vLLMColocateWorkerExtension"]
