"""Launch the Flower simulation using CRAFT's original YAML interface."""

import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import tomli_w
import torch
from omegaconf import OmegaConf

from utils.args import args_parser
from utils.utils import create_folder, load_cfg

APP_ROOT = Path(__file__).resolve().parent


def main(cfg):
    """Translate the resolved YAML configuration and wait for Flower to finish."""
    count = int(cfg.m)
    if count < 1:
        raise ValueError("m must be positive.")
    frac = float(cfg.frac)
    active = max(1, min(math.ceil(frac if frac > 1 else frac * count), count))
    partition = str(cfg.get("partition") or "iid").lower()
    if partition == "dirichlet":
        partition = "dir"
    if partition not in {"dir", "iid"}:
        raise ValueError(f"Unknown partition: {partition}.")
    if cfg.get("loss", "cn") != "cn":
        raise ValueError("Only cross-entropy loss ('cn') is supported.")

    device = str(cfg.device).lower()
    if device in {"auto", "cuda"} or device.startswith("cuda:"):
        # The historical CUDA default also runs on CPU-only machines.
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cuda, cpu, or mps.")
    dataset_root = cfg.get("dataset_root") or cfg.get("data_root")
    if dataset_root:
        dataset_root = APP_ROOT / os.path.expandvars(
            os.path.expanduser(str(dataset_root))
        )

    # The same client count configures Flower's topology and the app's partitions.
    federation = {
        "num-supernodes": count,
        "client-resources-num-cpus": int(cfg.get("client_resources_num_cpus", 2)),
        "client-resources-num-gpus": float(
            cfg.get("client_resources_num_gpus", 0.0999 if device == "cuda" else 0.0)
        ),
    }
    if cfg.get("simulation_num_cpus") is not None:
        federation["init-args-num-cpus"] = int(cfg.simulation_num_cpus)

    flwr = Path(sys.executable).with_name("flwr")
    if not flwr.is_file():
        raise RuntimeError(
            "Flower is missing from this Python environment. Run pip install -e ."
        )
    cfg.dir_res = str(Path(create_folder(cfg)).resolve())
    output = Path(cfg.dir_res)
    run = {
        "dataset": str(cfg.dataset).lower(),
        "model": str(cfg.model).lower(),
        "device": device,
        "seed": int(cfg.seed),
        "num-clients": count,
        "active-clients": active,
        "num-server-rounds": int(cfg.T),
        "partition": partition,
        "balance": bool(cfg.balance),
        "alpha": float(cfg.dir_alpha),
        "client-lr": float(cfg.lr),
        "server-lr": float(cfg.server_lr),
        "lr-decay": float(cfg.lr_decay or 1.0),
        "local-epochs": int(cfg.E),
        "batch-size": int(cfg.bs or 0),
        "eval-every": int(cfg.save_freq),
        "eval-merged-batch-size": int(cfg.get("eval_merged_batch_size", 1024)),
        "dataset-root": str(dataset_root.resolve()) if dataset_root else "",
        "femnist-min-samples": int(
            cfg.get("min_samples_per_user", cfg.get("min_samples", 0))
        ),
        "femnist-max-samples": int(
            cfg.get("max_samples_per_user", cfg.get("max_samples", 500))
        ),
        "input-shape": ",".join(map(str, cfg.get("input_shape") or [])),
        "input-dim": int(cfg.get("input_dim") or 0),
        "hidden-dim": int(cfg.get("hidden_dim", 200)),
        "ignore-head": bool(cfg.get("ignore_head", False)),
        "output-dir": str(output),
        "plot": bool(cfg.plot),
    }
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    print(f"Flower results: {output}", flush=True)

    # SuperLink and the simulation workers must use this Python environment too.
    env = dict(os.environ)
    env["PATH"] = str(flwr.parent) + os.pathsep + env.get("PATH", "")
    with TemporaryDirectory(prefix="craft-config-") as temp:
        run_config = Path(temp) / "run.toml"
        federation_config = Path(temp) / "simulation.toml"
        run_config.write_text(tomli_w.dumps(run), encoding="utf-8")
        federation_config.write_text(tomli_w.dumps(federation), encoding="utf-8")
        subprocess.run(
            [
                str(flwr),
                "run",
                ".",
                "local",
                "--stream",
                "--run-config",
                str(run_config),
                "--federation-config",
                str(federation_config),
            ],
            cwd=APP_ROOT,
            env=env,
            check=True,
        )

    # Flower's log stream can finish successfully even if the ServerApp failed.
    log = output / "0_log.txt"
    if not log.exists() or not log.read_text(encoding="utf-8").rstrip().endswith(
        "-----End training-----"
    ):
        raise RuntimeError(
            f"The Flower run did not complete. See the run logs and {output}."
        )


if __name__ == "__main__":
    main(load_cfg(args_parser()))
