"""Entry point for TOLD IGD training (SeqKD + token-level BT).

Usage:
    python3 -m recipe.TOLD_IGD.main \\
        data.train_files="['/path/to/train.parquet']" \\
        ...
"""

import os
import socket

import hydra
import ray
from omegaconf import OmegaConf

from verl.single_controller.ray.base import ResourcePoolManager
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.utils import Role, need_reference_policy

from .trainer import TOLDIGDTrainer
from .utils import validate_config


@hydra.main(config_path="config", config_name="trainer", version_base=None)
def main(config):
    run_training(config)


def run_training(config) -> None:
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = ray.remote(num_cpus=1)(TaskRunner).remote()
    ray.get(runner.run.remote(config))


class TaskRunner:
    def __init__(self):
        self.role_worker_mapping = {}
        self.mapping = {}

    def _add_actor_rollout_and_ref(self):
        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.engine_workers import ActorRolloutRefWorker

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(ActorRolloutRefWorker)
        self.mapping[Role.ActorRollout] = "global_pool"
        self.role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
        self.mapping[Role.RefPolicy] = "global_pool"
        return RayWorkerGroup

    def _init_resource_pool_mgr(self, config):
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def run(self, config):
        from pprint import pprint

        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.fs import copy_to_local

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        ray_worker_group_cls = self._add_actor_rollout_and_ref()

        if config.reward_model.enable:
            raise NotImplementedError("TOLD_IGD does not use a reward model.")

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=False,
        )

        raw_path = config.actor_rollout_ref.model.path
        model_path = os.path.abspath(raw_path) if os.path.exists(raw_path) else raw_path
        local_path = copy_to_local(
            model_path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self._init_resource_pool_mgr(config)

        trainer = TOLDIGDTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=None,
            val_reward_fn=None,
        )

        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
