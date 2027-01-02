import hashlib
import json
import logging
import math
import os
import shutil
import socket
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Final, NamedTuple

import torch
import torch.distributed as dist
import wandb
import yaml
from mjepa.jepa import (
    ADALN_BLIND_CLS_PREDICTION_MODE,
    PACKED_ADALN_HARD_BLIND_CLS_PREDICTION_MODES,
    CrossAttentionPredictor,
    JEPAConfig,
)
from mjepa.masked import descriptor_dim
from mjepa.optimizer import OptimizerConfig, OptimizerLike, SchedulerLike
from mjepa.trainer import (
    CheckpointMetadata,
    TrainerConfig,
    calculate_total_steps,
    ignore_warnings,
    is_rank_zero,
    load_checkpoint,
    load_checkpoint_metadata,
    seed_everything,
    setup_logdir,
)
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from vit import ViTConfig

from mjepa_cifar10.data import cifar10_split_fingerprint, get_test_dataloader, get_train_dataloader, get_val_dataloader
from mjepa_cifar10.experiment import append_metric_record, write_run_metadata
from mjepa_cifar10.prefix_moe import install as install_prefix
from mjepa_cifar10.pretrain import (
    CENTERED_NORMALIZED_EMA_ATTENTION_CLS_GLOBAL_TARGET_POOLING,
    CIFAR10MJEPA,
    CLS_GLOBAL_TARGET_POOLINGS,
    DEFAULT_CLS_GLOBAL_POOL_CONSISTENCY_LOSS_WEIGHT,
    DEFAULT_CLS_GLOBAL_TARGET_LOSS_WEIGHT,
    RAW_MEAN_CLS_GLOBAL_TARGET_POOLING,
    FirstCycleCallback,
    train,
)
from mjepa_cifar10.refinement import J_SHA, SHA, RefineA, prepare
from mjepa_cifar10.research.cls_path_benchmark import benchmark_cls_prediction_path, write_cls_path_benchmark
from mjepa_cifar10.research.lifecycle_events import RunLifecycleReporter
from mjepa_cifar10.research.runtime import (
    LIFECYCLE_ATTEMPT_ENVIRONMENT_VARIABLE,
    LIFECYCLE_RUN_ENVIRONMENT_VARIABLE,
    LIFECYCLE_STUDY_ENVIRONMENT_VARIABLE,
    LIFECYCLE_THREAD_ENVIRONMENT_VARIABLE,
)
from mjepa_cifar10.routing import ReuseViT, install_choice
from mjepa_cifar10.structured_depth import StructuredJ


SEED: Final = 0
WANDB_TAG_MAX_LENGTH: Final = 64
WANDB_TAG_HASH_LENGTH: Final = 12


class ResumeState(NamedTuple):
    step: int
    epoch: int
    elapsed_seconds: float
    wandb_run_id: str | None


def wandb_config_tag(config_path: Path) -> str:
    """Return a deterministic W&B tag that satisfies the SDK length limit."""
    config_stem = config_path.stem
    if len(config_stem) <= WANDB_TAG_MAX_LENGTH:
        return config_stem

    digest = hashlib.sha256(config_stem.encode()).hexdigest()[:WANDB_TAG_HASH_LENGTH]
    prefix_length = WANDB_TAG_MAX_LENGTH - WANDB_TAG_HASH_LENGTH - 1
    return f"{config_stem[:prefix_length]}-{digest}"


def ddp_setup() -> None:
    """Initialize distributed training process group."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        logging.info("Initialized DDP")
    else:
        logging.info("DDP already initialized")


def ddp_cleanup() -> None:
    """Clean up distributed training process group."""
    if dist.is_initialized():
        dist.destroy_process_group()
        logging.info("Cleaned up DDP")


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("config", type=Path, help="Path to YAML configuration file")
    parser.add_argument("data", type=Path, help="Path to training data")
    parser.add_argument(
        "-n", "--name", type=str, default=None, help="Name of the run. Will be appended to the log subdirectory."
    )
    parser.add_argument("-l", "--log-dir", type=Path, default=None, help="Directory to save logs")
    parser.add_argument("--exact-log-dir", type=Path, default=None, help="Existing managed run directory")
    parser.add_argument("--local-rank", type=int, default=1, help="Local rank / device")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint to load")
    parser.add_argument("--seed", type=int, default=SEED, help="Training and data seed")
    parser.add_argument("--wandb-run-id", type=str, default=None, help="W&B run ID for managed launch or resume")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default="mjepa-cifar10")
    parser.add_argument("--wandb-group", type=str, default="pretrain", help="W&B run group")
    parser.add_argument("--study-id", type=str, default=None, help="Managed research study ID")
    parser.add_argument("--model-class", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None, help="Managed research variant ID")
    parser.add_argument("--physical-gpu", type=int, default=None, help="Physical GPU recorded in provenance")
    parser.add_argument("--provenance-file", type=Path, default=None)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the official CIFAR-10 test set; reserved for confirmed baseline/winner runs",
    )
    return parser.parse_args()


def instantiate_jepa(
    backbone_config: ViTConfig,
    jepa_config: JEPAConfig,
    device: torch.device,
    cls_global_target_pooling: str = RAW_MEAN_CLS_GLOBAL_TARGET_POOLING,
    *,
    refinement: bool = False,
    structured_depth: bool = False,
    prefix_moe: dict[str, Any] | None = None,
    routing_trial: str | None = None,
    stream_trial: str | None = None,
) -> CIFAR10MJEPA:
    backbone = (
        ReuseViT(backbone_config, device=device)
        if routing_trial == "reuse"
        else StructuredJ(backbone_config, device=device)
        if structured_depth
        else RefineA(backbone_config, device=device)
        if refinement
        else backbone_config.instantiate(device=device)
    )
    if stream_trial is not None:
        from mjepa_cifar10.streams import install_streams

        if prefix_moe is not None or routing_trial is not None:
            raise ValueError("Stream trials exclude MoE")
        install_streams(backbone, stream_trial)
    if routing_trial in ("choice", "core", "suffix"):
        install_choice(backbone, routing_trial)
    elif routing_trial not in (None, "reuse"):
        raise ValueError("Unknown routing experiment")
    if prefix_moe is not None:
        install_prefix(backbone, **prefix_moe)
    extra: dict[str, Any] = {}
    if jepa_config.masked_objective == "descriptor":
        extra["out_dim"] = descriptor_dim(backbone_config.in_channels, backbone_config.patch_size)
    predictor = CrossAttentionPredictor(
        backbone,
        jepa_config.predictor_depth,
        device=device,
        attention_mode=jepa_config.predictor_attention_mode,
        cls_prediction_mode=jepa_config.cls_prediction_mode,
        cls_context_tokens=jepa_config.cls_context_tokens,
        disable_predictor_regularizers=jepa_config.disable_predictor_regularizers,
        residual_init=jepa_config.predictor_residual_init,
        layer_scale_init=jepa_config.predictor_layer_scale,
        ffn_hidden_size=jepa_config.predictor_ffn_hidden_size,
        **extra,
    )
    return CIFAR10MJEPA(
        jepa_config,
        backbone,
        predictor,
        cls_global_target_pooling=cls_global_target_pooling,
    )


def validate_cls_global_target_configuration(
    backbone_config: ViTConfig,
    jepa_config: JEPAConfig,
    loss_weight: float,
    pooling: str = RAW_MEAN_CLS_GLOBAL_TARGET_POOLING,
    pool_consistency_loss_weight: float = DEFAULT_CLS_GLOBAL_POOL_CONSISTENCY_LOSS_WEIGHT,
) -> None:
    if not math.isfinite(loss_weight) or loss_weight < 0:
        raise ValueError("cls_global_target_loss_weight must be a finite non-negative float")
    if not math.isfinite(pool_consistency_loss_weight) or pool_consistency_loss_weight < 0:
        raise ValueError("cls_global_pool_consistency_loss_weight must be a finite non-negative float")
    if pooling not in CLS_GLOBAL_TARGET_POOLINGS:
        raise ValueError(f"Unsupported cls_global_target_pooling: {pooling!r}")
    if pooling == CENTERED_NORMALIZED_EMA_ATTENTION_CLS_GLOBAL_TARGET_POOLING and pool_consistency_loss_weight <= 0:
        raise ValueError("EMA attention pooling requires a positive pool-consistency loss weight")
    if loss_weight == 0 and pool_consistency_loss_weight == 0:
        return
    if backbone_config.num_cls_tokens != 1:
        raise ValueError("CLS global-target loss requires exactly one student CLS token")
    supported_prediction_modes = {
        ADALN_BLIND_CLS_PREDICTION_MODE,
        *PACKED_ADALN_HARD_BLIND_CLS_PREDICTION_MODES,
    }
    if jepa_config.cls_prediction_mode not in supported_prediction_modes:
        raise ValueError("CLS global-target loss requires a visually blinded AdaLN predictor mode")
    if pool_consistency_loss_weight > 0 and pooling == RAW_MEAN_CLS_GLOBAL_TARGET_POOLING:
        raise ValueError("cls_global_pool_consistency_loss_weight requires centered normalized pooling")


def restore_pretraining_checkpoint(
    checkpoint: Path,
    metadata: CheckpointMetadata,
    jepa: CIFAR10MJEPA,
    optimizer: OptimizerLike,
    scheduler: SchedulerLike,
    requested_wandb_run_id: str | None,
) -> ResumeState:
    if requested_wandb_run_id and metadata.wandb_run_id and requested_wandb_run_id != metadata.wandb_run_id:
        raise ValueError(
            f"requested W&B run ID {requested_wandb_run_id!r} does not match checkpoint "
            f"run ID {metadata.wandb_run_id!r}"
        )
    step, epoch = load_checkpoint(
        checkpoint,
        jepa.student,
        jepa.predictor,
        jepa.teacher,
        optimizer,
        scheduler,
        gram_teacher=jepa.gram_teacher,
    )
    return ResumeState(
        step,
        epoch,
        metadata.elapsed_seconds,
        requested_wandb_run_id or metadata.wandb_run_id,
    )


def apply_checkpoint_image_size(backbone_config: ViTConfig, metadata: CheckpointMetadata) -> ViTConfig:
    if metadata.img_size is None:
        return backbone_config
    return replace(backbone_config, img_size=list(metadata.img_size))


def should_benchmark_cls_prediction_path(checkpoint: Path | None) -> bool:
    """Preserve the immutable launch benchmark when restoring a checkpoint."""
    return checkpoint is None


def build_managed_lifecycle_reporter(
    args: Namespace,
    run_log_dir: Path | None,
    environment: Mapping[str, str] | None = None,
) -> RunLifecycleReporter | None:
    """Create a reporter only for a supervisor-bound managed run."""
    selected_environment = os.environ if environment is None else environment
    if args.study_id is None or run_log_dir is None:
        return None
    study_id = selected_environment.get(LIFECYCLE_STUDY_ENVIRONMENT_VARIABLE)
    run_id = selected_environment.get(LIFECYCLE_RUN_ENVIRONMENT_VARIABLE)
    attempt_text = selected_environment.get(LIFECYCLE_ATTEMPT_ENVIRONMENT_VARIABLE)
    if study_id is None and run_id is None and attempt_text is None:
        return None
    if study_id != args.study_id or run_id != args.name:
        raise ValueError("managed lifecycle environment does not match the requested run")
    assert study_id is not None
    assert run_id is not None
    try:
        attempt = int(attempt_text or "")
    except ValueError as error:
        raise ValueError("managed lifecycle attempt must be a positive integer") from error
    if attempt < 1:
        raise ValueError("managed lifecycle attempt must be a positive integer")
    return RunLifecycleReporter(
        run_dir=run_log_dir,
        study_id=study_id,
        run_id=run_id,
        attempt=attempt,
        originating_thread_id=selected_environment.get(LIFECYCLE_THREAD_ENVIRONMENT_VARIABLE),
    )


def main(args: Namespace) -> None:
    seed_everything(args.seed)
    if not (config_path := Path(args.config)).is_file():
        raise FileNotFoundError(config_path)
    config = yaml.full_load(config_path.read_text())

    # Extract instantiated dataclasses from config
    backbone_config = config["backbone"]
    jepa_config = config["jepa"]
    optimizer_config = config["optimizer"]
    trainer_config = config["trainer"]
    assert isinstance(backbone_config, ViTConfig)
    assert isinstance(jepa_config, JEPAConfig)
    assert isinstance(optimizer_config, OptimizerConfig)
    assert isinstance(trainer_config, TrainerConfig)
    cls_global_target_loss_weight = float(
        config.get("cls_global_target_loss_weight", DEFAULT_CLS_GLOBAL_TARGET_LOSS_WEIGHT)
    )
    cls_global_target_pooling = str(config.get("cls_global_target_pooling", RAW_MEAN_CLS_GLOBAL_TARGET_POOLING))
    cls_global_pool_consistency_loss_weight = float(
        config.get(
            "cls_global_pool_consistency_loss_weight",
            DEFAULT_CLS_GLOBAL_POOL_CONSISTENCY_LOSS_WEIGHT,
        )
    )
    validate_cls_global_target_configuration(
        backbone_config,
        jepa_config,
        cls_global_target_loss_weight,
        cls_global_target_pooling,
        cls_global_pool_consistency_loss_weight,
    )
    if args.log_dir and not args.log_dir.is_dir():
        raise NotADirectoryError(args.log_dir)
    if args.exact_log_dir and not args.exact_log_dir.is_dir():
        raise NotADirectoryError(args.exact_log_dir)

    # Determine distributed training parameters
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK") or args.local_rank)
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        ddp_setup()

    checkpoint_metadata = None
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)
        checkpoint_metadata = load_checkpoint_metadata(args.checkpoint)
        backbone_config = apply_checkpoint_image_size(backbone_config, checkpoint_metadata)
        setup_logdir(None, None)
        run_log_dir = args.checkpoint.resolve().parent if is_rank_zero() else None
        if args.exact_log_dir and run_log_dir != args.exact_log_dir.resolve():
            raise ValueError("resume checkpoint must be inside --exact-log-dir")
    elif args.exact_log_dir is not None:
        setup_logdir(None, None)
        run_log_dir = args.exact_log_dir.resolve() if is_rank_zero() else None
        if is_rank_zero():
            assert run_log_dir is not None
        if run_log_dir is not None and not (run_log_dir / "config.yaml").exists():
            shutil.copyfile(config_path, run_log_dir / "config.yaml")
    else:
        run_log_dir = setup_logdir(
            args.log_dir if is_rank_zero() else None,
            config_path if is_rank_zero() else None,
            args.name if is_rank_zero() else None,
        )

    # Instantiate other model elements and move to device
    device = torch.device("cuda", local_rank)
    refinement = config.get("refinement")
    scratch = config.get("structured_scratch")
    if scratch is not None and (scratch != "g" or refinement is not None or world_size != 1):
        raise ValueError("Structured scratch training requires standalone G on one device")
    structured = scratch is not None or bool(refinement and refinement.get("structured_depth"))
    if refinement is not None and (world_size != 1 or refinement["source_sha256"] != (J_SHA if structured else SHA)):
        raise ValueError("Refinement requires one device and verified A")
    jepa = instantiate_jepa(
        backbone_config,
        jepa_config,
        device,
        cls_global_target_pooling,
        refinement=refinement is not None,
        structured_depth=structured,
        prefix_moe=config.get("prefix_moe"),
        routing_trial=config.get("routing_trial"),
        stream_trial=config.get("stream_trial"),
    )

    if scratch is not None:
        assert isinstance(jepa.student, StructuredJ)
        jepa.student.configure(scratch)

    # Wrap in DDP for distributed training
    if world_size > 1:
        ddp_setup()
        jepa = DDP(jepa, device_ids=[local_rank])
        unwrapped_jepa = jepa.module
    else:
        unwrapped_jepa = jepa

    # Instantiate dataloaders
    train_dataloader_fn = partial(
        get_train_dataloader,
        root=args.data,
        num_workers=trainer_config.num_workers,
        local_rank=local_rank,
        world_size=world_size,
        order_seed=args.seed if jepa_config.masked_objective else None,
    )
    val_dataloader_fn = partial(
        get_val_dataloader,
        root=args.data,
        num_workers=trainer_config.num_workers,
    )
    test_dataloader_fn = partial(
        get_test_dataloader,
        root=args.data,
        num_workers=trainer_config.num_workers,
    )
    train_dataloader = train_dataloader_fn(unwrapped_jepa.img_size, trainer_config.batch_size)

    # Instantiate optimizer and scheduler
    total_steps = calculate_total_steps(
        train_dataloader, trainer_config.num_epochs, trainer_config.accumulate_grad_batches
    )
    if refinement is not None:
        optimizer, scheduler = prepare(
            unwrapped_jepa, optimizer_config, total_steps, refinement["case"], resume=args.checkpoint is not None
        )
    else:
        optimizer, scheduler = optimizer_config.instantiate(jepa, total_steps=total_steps)

    initial_step = 0
    last_epoch = -1
    elapsed_seconds = 0.0
    wandb_run_id = args.wandb_run_id
    if args.checkpoint is not None:
        assert checkpoint_metadata is not None
        resume_state = restore_pretraining_checkpoint(
            args.checkpoint,
            checkpoint_metadata,
            unwrapped_jepa,
            optimizer,
            scheduler,
            wandb_run_id,
        )
        initial_step = resume_state.step
        last_epoch = resume_state.epoch
        elapsed_seconds = resume_state.elapsed_seconds
        wandb_run_id = resume_state.wandb_run_id

    # Initialize wandb
    if is_rank_zero():
        external_provenance = json.loads(args.provenance_file.read_text()) if args.provenance_file else {}
        provenance_config = {
            "provenance/seed": args.seed,
            "provenance/study_id": args.study_id,
            "provenance/model_class": args.model_class,
            "provenance/variant": args.variant,
            "provenance/physical_gpu": args.physical_gpu,
            "provenance/hostname": socket.gethostname(),
            "provenance/command": list(sys.argv),
            "provenance/config": str(config_path.resolve()),
            "provenance/dataset_split_hash": cifar10_split_fingerprint(args.data),
            "provenance/local_weight_disposition": "retained",
            "provenance/lockfile_sha256": external_provenance.get("lockfile_sha256"),
        }
        for repository in ("parent", "mjepa", "vit"):
            for key, value in external_provenance.get(repository, {}).items():
                provenance_config[f"provenance/{repository}_{key}"] = value
        initialized_run = wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=args.name,
            dir=run_log_dir,
            id=wandb_run_id,
            resume="allow" if wandb_run_id else None,
            config={
                "backbone": backbone_config.__dict__,
                "jepa": jepa_config.__dict__,
                "optimizer": optimizer_config.__dict__,
                "trainer": trainer_config.__dict__,
                "cls_global_target_loss_weight": cls_global_target_loss_weight,
                "cls_global_target_pooling": cls_global_target_pooling,
                "cls_global_pool_consistency_loss_weight": cls_global_pool_consistency_loss_weight,
                **({"refinement": refinement} if refinement is not None else {}),
                **provenance_config,
            },
            tags=("pretrain", wandb_config_tag(config_path)),
            group=args.wandb_group,
        )
        write_run_metadata(
            run_log_dir,
            {
                "wandb_run_id": initialized_run.id,
                "wandb_url": initialized_run.url,
                "config": str(config_path.resolve()),
                "command": list(sys.argv),
                "provenance": provenance_config,
                "local_weight_disposition": "retained",
                "model_class": args.model_class,
                "cls_global_target_loss_weight": cls_global_target_loss_weight,
                "cls_global_target_pooling": cls_global_target_pooling,
                "cls_global_pool_consistency_loss_weight": cls_global_pool_consistency_loss_weight,
            },
        )
        if not jepa_config.masked_objective and should_benchmark_cls_prediction_path(args.checkpoint):
            cls_path_benchmark = benchmark_cls_prediction_path(unwrapped_jepa)
            cls_path_metrics = cls_path_benchmark.to_metrics()
            wandb.config.update({"cls_path_benchmark": cls_path_benchmark.to_dict()})
            wandb.log(cls_path_metrics, step=initial_step)
            append_metric_record(run_log_dir, initial_step, cls_path_metrics)
            if run_log_dir is not None:
                write_cls_path_benchmark(run_log_dir / "cls-path-benchmark.json", cls_path_benchmark)
    if dist.is_initialized():
        dist.barrier()

    ignore_warnings()
    lifecycle_reporter = build_managed_lifecycle_reporter(args, run_log_dir)
    first_cycle_callback: FirstCycleCallback | None = None
    if lifecycle_reporter is not None and run_log_dir is not None:
        checkpoint_path = run_log_dir / "checkpoint.pt"

        def report_first_cycle(epoch: int, optimizer_step: int, active_seconds: float) -> object:
            return lifecycle_reporter.first_cycle(
                epoch,
                optimizer_step,
                active_seconds,
                checkpoint_path=checkpoint_path,
            )

        first_cycle_callback = report_first_cycle

    exit_code = 0
    try:
        with tqdm.external_write_mode():
            logging.info(f"Starting training with local rank: {local_rank}, world size: {world_size}")
        train(
            jepa,
            train_dataloader_fn,
            val_dataloader_fn,
            optimizer,
            scheduler,
            trainer_config,
            test_dataloader_fn=test_dataloader_fn if args.evaluate_test else None,
            last_epoch=last_epoch,
            initial_step=initial_step,
            elapsed_seconds_offset=elapsed_seconds,
            wandb_run_id=wandb_run_id or (wandb.run.id if wandb.run is not None else None),
            output_dir=run_log_dir,
            max_grad_norm=optimizer_config.max_grad_norm,
            cls_global_target_loss_weight=cls_global_target_loss_weight,
            cls_global_pool_consistency_loss_weight=cls_global_pool_consistency_loss_weight,
            progress_callback=lifecycle_reporter.progress if lifecycle_reporter is not None else None,
            first_cycle_callback=first_cycle_callback,
        )
    except Exception as e:
        logging.error(f"Error in training: {e}")
        exit_code = 1
        raise e
    finally:
        if is_rank_zero():
            wandb.finish(exit_code=exit_code)
        if world_size > 1:
            ddp_cleanup()


def entrypoint() -> None:
    args = parse_args()
    main(args)


if __name__ == "__main__":
    entrypoint()
