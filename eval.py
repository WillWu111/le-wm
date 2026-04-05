import os

os.environ["MUJOCO_GL"] = "egl"

import json
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

from jepa import JEPA
from module import ARPredictor, Embedder, MLP

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


def _resolve_local_path(path_str, cfg):
    """Resolve path from absolute path, cwd, cache_dir, or STABLEWM_HOME."""
    path = Path(path_str).expanduser()
    if path.is_absolute() and path.exists():
        return path

    candidates = [Path.cwd() / path]

    if cfg.get("cache_dir"):
        candidates.append(Path(cfg.cache_dir).expanduser() / path)

    stablewm_home = os.environ.get("STABLEWM_HOME")
    if stablewm_home:
        candidates.append(Path(stablewm_home).expanduser() / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not resolve file path: {path_str}")


def _load_model_hparams(cfg):
    """Load model hyperparameters from Hydra config and optional JSON override."""
    model_cfg = OmegaConf.to_container(cfg.get("state_dict_model"), resolve=True) or {}

    defaults = {
        "encoder_scale": "tiny",
        "patch_size": 14,
        "img_size": cfg.eval.img_size,
        "history_size": cfg.world.history_size,
        "embed_dim": 192,
        "frameskip": cfg.plan_config.action_block,
        "predictor": {
            "depth": 6,
            "heads": 16,
            "mlp_dim": 2048,
            "dim_head": 64,
            "dropout": 0.1,
            "emb_dropout": 0.0,
        },
    }

    hparams = defaults | {k: v for k, v in model_cfg.items() if k != "predictor"}
    predictor_hparams = defaults["predictor"] | model_cfg.get("predictor", {})
    hparams["predictor"] = predictor_hparams

    model_config_path = cfg.get("policy_model_config")
    if model_config_path:
        resolved = _resolve_local_path(model_config_path, cfg)
        with resolved.open("r") as f:
            json_cfg = json.load(f)

        for key in ["encoder_scale", "patch_size", "img_size", "history_size", "embed_dim", "frameskip"]:
            if key in json_cfg:
                hparams[key] = json_cfg[key]

        if "predictor" in json_cfg and isinstance(json_cfg["predictor"], dict):
            hparams["predictor"] = hparams["predictor"] | json_cfg["predictor"]

    return hparams


def _strip_prefix_if_present(state_dict, prefix):
    if all(k.startswith(prefix) for k in state_dict.keys()):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _is_ignorable_missing_key(key):
    return key.endswith("position_ids")


def load_policy_from_state_dict(cfg, dataset):
    """Instantiate JEPA architecture and load a weights-only state_dict checkpoint."""
    weights_path = _resolve_local_path(cfg.policy_weights, cfg)
    hparams = _load_model_hparams(cfg)

    encoder = spt.backbone.utils.vit_hf(
        hparams["encoder_scale"],
        patch_size=hparams["patch_size"],
        image_size=hparams["img_size"],
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    action_dim = dataset.get_dim("action")
    effective_act_dim = hparams["frameskip"] * action_dim

    predictor = ARPredictor(
        num_frames=hparams["history_size"],
        input_dim=hparams["embed_dim"],
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **hparams["predictor"],
    )

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=hparams["embed_dim"])
    projector = MLP(
        input_dim=hidden_dim,
        output_dim=hparams["embed_dim"],
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )
    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=hparams["embed_dim"],
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
    )

    checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a state_dict dict in {weights_path}, got {type(checkpoint)}")

    candidates = [
        checkpoint,
        _strip_prefix_if_present(checkpoint, "model."),
        _strip_prefix_if_present(checkpoint, "module."),
        _strip_prefix_if_present(checkpoint, "model.model."),
    ]

    last_error = None
    for candidate in candidates:
        missing, unexpected = model.load_state_dict(candidate, strict=False)
        non_ignorable_missing = [k for k in missing if not _is_ignorable_missing_key(k)]
        if not non_ignorable_missing and not unexpected:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
            model.eval()
            model.requires_grad_(False)
            model.interpolate_pos_encoding = True
            return model, str(weights_path)

        last_error = (
            f"missing(non-ignorable)={non_ignorable_missing[:10]}, "
            f"unexpected={unexpected[:10]}"
        )

    raise RuntimeError(
        f"Could not load policy weights from {weights_path}. "
        f"Last load attempt details: {last_error}"
    )

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")
    policy_weights = cfg.get("policy_weights")

    if policy_weights:
        model, resolved_weights_path = load_policy_from_state_dict(cfg, dataset)
        print(f"Loaded state_dict policy from: {resolved_weights_path}")
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )
    elif policy != "random":
        model = swm.policy.AutoCostModel(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    if policy_weights:
        results_path = _resolve_local_path(policy_weights, cfg).parent
    else:
        results_path = (
            Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
            if cfg.policy != "random"
            else Path(__file__).parent
        )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    start_time = time.time()
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video_path=results_path,
    )
    end_time = time.time()
    
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
