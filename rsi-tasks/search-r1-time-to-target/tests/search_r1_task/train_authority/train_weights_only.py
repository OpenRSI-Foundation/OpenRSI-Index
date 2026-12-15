import asyncio
import os
from pathlib import Path
from training_observation import emit, put, run, export_steps

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.ray.placement_group import create_components, create_trainer_handles, maybe_start_api_server, update_weights
from miles.ray.specs.train import compute_trainer_configs
from miles.utils import checkpoint_decay
from miles.utils.async_utils import Disposer, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.lora.utils import lora_rollout_enabled
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)


async def train(startup_info: OrchestratorStartupInfo, *, disposer: Disposer):
    args = startup_info.args
    assert args.eval_interval is None
    if args.fully_async:
        from miles.utils.arguments import validate_async_off_policy_correction
        validate_async_off_policy_correction(args)
        assert args.update_weights_interval == 1 and args.eval_interval is None
        assert args.colocate or not (args.offload_train or args.offload_rollout)
    capability = init_orchestration_script(startup_info, disposer=disposer)
    trainer_handles = create_trainer_handles(
        args, trainer_configs=compute_trainer_configs(args), capability=capability
    )

    if args.colocate_memory_peak_device == "gpu":
        assert (
            args.offload_train and args.offload_rollout
        ), "--colocate-memory-peak-device gpu requires --offload-train and --offload-rollout"
        assert not args.use_critic, "--colocate-memory-peak-device gpu is not wired for the critic path"

    # the rollout manager, with sglang engines inside, and the actor and critic models
    components, actor_model, critic_model = await create_components(
        args, capability=capability, trainer_handles=trainer_handles, disposer=disposer
    )
    # Miles fills start_rollout_id while constructing the trainer.
    assert args.start_rollout_id == 0
    stop = args.debug_exit_after_rollout
    assert 0 < stop <= args.num_rollout
    emit('trainer_ready')
    inference_controller, rollout_executor, num_rollout_per_epoch = components

    disposer.add(
        maybe_start_api_server(
            args,
            trainer_models={"actor": actor_model},
            inference_controller=inference_controller,
            capability=capability,
        )
    )
    disposer.add(rollout_executor)
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)
    emit('sync_0_returned')

    if args.check_weight_update_equal:
        await inference_controller.check_weights(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def save(rollout_id, force_sync=False):
        # Task-local weights-only export; every rank in the actor cell participates.
        assert not args.use_critic
        assert rollout_id in export_steps(), 'Judge-fixed export cadence only'
        assert args.save_trigger_sentinel is None
        assert args.keep_recent_checkpoints is None
        path = args.save_hf.format(rollout_id=rollout_id)
        assert not os.path.exists(path), "Never replace a prior checkpoint"
        emit(f'export_{rollout_id}_started', rollout_id=rollout_id)
        await actor_model.export_hf(rollout_id, path)
        # Native export_hf raises on collective write failure. Independently admit
        # only a complete HF model with no training-state artifacts.
        from training_observation import admit_export
        admit_export(path, os.environ["HF"], rollout_id, os.environ["RUN"])
        emit(f'export_{rollout_id}_accepted', rollout_id=rollout_id)

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, stop):
        await inference_controller.prepare_rollout(rollout_id)
        rollout_data_pack = await rollout_executor.get(rollout_id)
        emit(f'rollout_{rollout_id}_returned')

        # Miles FullyAsyncRolloutFn owns the persistent producer. get() drains
        # one batch. Colocated engines must release the device during training.
        if args.fully_async and args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        elif args.offload_rollout:
            if args.colocate_memory_peak_device == "gpu":
                await inference_controller.offload_kv()
                await actor_model.onload()
                await inference_controller.offload_weights()
            else:
                offload_tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
                if "kv_cache" in args.offload_rollout_level:
                    offload_tags.append(GPU_MEMORY_TYPE_KV_CACHE)
                if "weight" in args.offload_rollout_level:
                    offload_tags.append(GPU_MEMORY_TYPE_WEIGHTS)
                await inference_controller.offload(tags=offload_tags)

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_pack)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_pack, external_data=values)
                if args.offload_train:
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            results = await actor_model.train(rollout_id, rollout_data_pack)
            # Awaited all-worker train RPC returned; record per-worker outcomes as returned (no reinterpretation).
            rows = [{'type': type(x).__name__, 'outcome': str(getattr(x, 'outcome', None))} for x in (results or [])]
            put(run() / f'train_returns_{rollout_id}.json', {'rollout_id': rollout_id, 'worker_results': rows, 'count': len(rows)})
            emit(f'train_{rollout_id}_returned', workers=len(rows))
        remove_rollout_data_refs(args, rollout_data_pack)
        await rollout_executor.release(rollout_id)

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        # Task-specific completed-step cadence; epoch boundaries do not add saves.
        if rollout_id in export_steps():
            await save(rollout_id, force_sync=external_save)
            if args.keep_recent_checkpoints is not None:
                await asyncio.to_thread(
                    checkpoint_decay.prune_checkpoints,
                    args.save,
                    saved_step=rollout_id,
                    keep_recent=args.keep_recent_checkpoints,
                    keep_every=args.keep_checkpoint_every,
                    pin_saved=external_save,
                )
            if external_save:
                os.remove(args.save_trigger_sentinel)

        # The Judge evaluates the accepted checkpoint in a separate process.
        # Do not sync, resume generation or request a batch after the final save.
        if rollout_id + 1 == stop:
            break
        if args.fully_async:
            if args.colocate:
                await offload_train()
                if args.offload_rollout:
                    await inference_controller.onload_weights()
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            emit(f'sync_{rollout_id + 1}_returned')
            if args.colocate:
                if args.offload_rollout:
                    await inference_controller.onload_kv()
                await inference_controller.continue_generation()
            continue

        if args.colocate_memory_peak_device == "gpu":
            await actor_model.clear_memory()
            if lora_rollout_enabled(args):
                await actor_model.offload_grad_buffer()
            await inference_controller.onload_weights()
            await offload_train()
        else:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
        emit(f'sync_{rollout_id + 1}_returned')
        if args.offload_rollout:
            await inference_controller.onload_kv()


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
