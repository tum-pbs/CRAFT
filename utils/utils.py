"""Configuration and output paths for the legacy CRAFT entry point."""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf

from craft.results import plot_acc_loss as plot_acc_loss

CRAFT_ALG = "craft"


def load_cfg(arg):
    """Load and merge configuration from multiple sources with hierarchical priority."""
    arg_cmd = vars(arg)

    def _normalize_dataset_name(raw_dataset):
        """Normalize dataset names used in this codebase."""
        if raw_dataset is None:
            return None
        return str(raw_dataset).lower()

    def _parse_alg_name(raw_alg):
        """Normalize algorithm names for config lookup."""
        if not raw_alg:
            return ""
        alg = str(raw_alg).lower()
        return alg

    utils_dir = os.path.dirname(os.path.abspath(__file__))
    base_cfg_path = os.path.join(utils_dir, "config.yaml")
    cfg = OmegaConf.load(base_cfg_path)

    user_cfg = OmegaConf.load(arg.cfg)

    cfg = OmegaConf.merge(cfg, user_cfg)

    arg_cmd = {k: v for k, v in arg_cmd.items() if v is not None}
    cfg = OmegaConf.merge(cfg, OmegaConf.create(arg_cmd))

    if getattr(cfg, "dataset", None) is not None:
        cfg.dataset = _normalize_dataset_name(cfg.dataset)

    supported_datasets = {"cifar10", "cifar100", "femnist"}
    if str(getattr(cfg, "dataset", "")).lower() not in supported_datasets:
        raise ValueError(
            f"Unsupported dataset: {cfg.dataset}. Supported datasets: cifar10, cifar100, femnist."
        )

    model_lower = str(getattr(cfg, "model", "")).lower()
    if model_lower not in {"cnn", "mlp"} and not model_lower.startswith("resnet"):
        raise ValueError(
            f"Unsupported model: {cfg.model}. Supported models: cnn, mlp, resnet*."
        )

    cfg_alg = str(getattr(cfg, "alg", "")).lower()

    cfg_alg_base = _parse_alg_name(cfg_alg)

    if cfg_alg_base != CRAFT_ALG:
        raise ValueError(
            f"Unsupported algorithm: {cfg.alg}. Supported algorithm: craft."
        )

    cfg.alg = cfg_alg_base

    return cfg


def create_folder(cfg, dir_parent="results", prefix="test"):
    """Create a results directory for the experiment with a descriptive name."""
    if hasattr(cfg, "dir_results"):
        dir_parent = os.path.join(dir_parent, cfg.dir_results)

    results_root = getattr(cfg, "results_root", None)
    if results_root:
        if os.path.isabs(dir_parent):
            base_dir = dir_parent
        else:
            base_dir = os.path.join(results_root, dir_parent)
    else:
        base_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), dir_parent
        )

    cfg.tag = cfg.get("tag") or get_label(cfg)
    test_time = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y%m%d-%H%M%S-%f")
    path_folder = f"{prefix}_{cfg.tag}_{test_time}"

    dir_results = os.path.join(base_dir, path_folder)
    os.makedirs(dir_results, exist_ok=False)
    return dir_results


def get_label(cfg):
    """Generate a descriptive label string encoding key experiment parameters."""
    lr = "{:.0e}".format(cfg.lr).replace("e-0", "e-")

    partition = getattr(cfg, "partition", "iid")
    if partition == "dir":
        split_tag = f"dir{getattr(cfg, 'dir_alpha', 'na')}"
    else:
        split_tag = "iid"

    label = (
        f"{cfg.dataset}_{cfg.model}_{cfg.alg}_m-{cfg.m}_T-{cfg.T}_"
        f"{split_tag}_fr-{cfg.frac}_"
        f"E-{cfg.E}_bs-{cfg.bs}_lr-{lr}"
    )
    return label
