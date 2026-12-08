"""Use veRL's synchronous GRPO trainer with an explicit checkpoint schedule."""

import hydra
import ray

from verl.trainer import main_ppo
from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer


class ScheduledPPOTrainer(PPOTrainerSync):
    def __init__(self, config):
        # veRL uses this field to select synchronous replay and weight sync.
        config.trainer.v1.trainer_mode = "sync"
        super().__init__(config=config)

    def _save_checkpoint(self):
        if self.global_steps in self.config.trainer.checkpoint_steps:
            return super()._save_checkpoint()


_TaskRunner = main_ppo.TaskRunnerV1.__ray_metadata__.modified_class.__ray_actor_class__


@ray.remote
class ScheduledTaskRunner(_TaskRunner):
    def run(self, config):
        # Trainer registration is process-local. Ray runs this method in a fresh worker.
        register_trainer("shopping_scheduled_sync")(ScheduledPPOTrainer)
        config.trainer.v1.trainer_mode = "shopping_scheduled_sync"
        return super().run(config)


@hydra.main(config_path=None, config_name="agentic_multiturn_grpo", version_base=None)
def main(config):
    main_ppo.auto_set_device(config)
    main_ppo.validate_config(
        config=config,
        use_reference_policy=main_ppo.need_reference_policy(config),
        use_critic=main_ppo.need_critic(config),
    )
    main_ppo.run_ppo(config, task_runner_class=ScheduledTaskRunner)


if __name__ == "__main__":
    main()
