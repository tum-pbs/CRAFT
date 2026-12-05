"""Write CRAFT metrics and plots in the legacy result format."""

import os
import time
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import yaml

CRAFT_ALG = "craft"


class RunResults:
    """Persist each evaluation from the Flower ServerApp to its own directory."""

    def __init__(self, path: str, cfg, device):
        self.path = Path(path).expanduser().resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.log_path = self.path / "0_log.txt"
        self.log_path.touch(exist_ok=False)
        self.config_path = self.path / "config.yaml"
        saved = {}
        if self.config_path.exists():
            saved = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        saved.update({"flower": dict(cfg), "device": str(device)})
        self.config = saved
        self.plot = bool(cfg["plot"])
        self.stats = defaultdict(list)
        self.started = time.monotonic()
        self.config_path.write_text(
            yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8"
        )
        self.write(f"-----Start training ({device})-----")

    def set_split_sizes(self, train: int, test: int) -> None:
        """Record the sample totals after the partitioner has loaded the data."""
        self.config.update({"data_train": train, "data_test": test})
        self.config_path.write_text(
            yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8"
        )

    def write(self, text: str) -> None:
        """Append a line to the experiment log."""
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(text + "\n")

    def evaluate(self, server_round: int, loss: float, accuracies: list[float]) -> None:
        """Save the global model's loss and its accuracy on every client holdout."""
        clients = np.asarray(accuracies, dtype=float)
        self.stats["round"].append(server_round)
        self.stats["loss"].append(loss)
        self.stats["accu_clients_test"].append(clients)
        self.stats["accu_test"].append(float(clients.mean()))
        self.stats["accu_test_std"].append(float(clients.std()))
        elapsed = (time.monotonic() - self.started) / 60
        self.write(
            f"Round: {server_round:>4d} | Loss: {loss:>7.3f} | "
            f"Accu: {clients.mean():>7.3f} | Std: {clients.std():>7.3f} | "
            f"Total time: {elapsed:>6.1f} min"
        )
        # Readers always see a complete NumPy file, even during a long run.
        results = self.path / "0_results.npy"
        with NamedTemporaryFile(dir=self.path, delete=False) as pending:
            np.save(pending, dict(self.stats))
        Path(pending.name).replace(results)
        if self.plot and server_round:
            plot_acc_loss(SimpleNamespace(alg=CRAFT_ALG), results)


def plot_acc_loss(cfg, data_path):
    """Generate and save training loss and test accuracy plots."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    label_font = FontProperties(family="sans-serif", weight="normal", size=12)
    tick_font = FontProperties(family="sans-serif", weight="normal", size=11)
    data_dir = os.path.split(data_path)[0]

    data = np.load(data_path, allow_pickle=True).tolist()

    data["loss"] = [1e2 if x == float("inf") else x for x in data["loss"]]
    data["loss"] = [
        1e2 if isinstance(x, float) and (x != x) else x for x in data["loss"]
    ]

    alg = str(getattr(cfg, "alg", "exp")).lower()
    line_color = "magenta" if alg == CRAFT_ALG else "tab:blue"
    marker = "o" if alg == CRAFT_ALG else "s"
    marker_size = 10
    linewidth = 1.5

    def _markevery_by_rounds(x_vals, round_step=50, include_rounds=(1,)):
        """Return marker indices aligned with communication rounds."""
        x_arr = np.asarray(x_vals)
        if x_arr.size == 0:
            return None
        try:
            x_float = x_arr.astype(float)
        except (TypeError, ValueError):
            return None

        indices = []
        include = tuple(float(v) for v in (include_rounds or ()))
        for idx, x_val in enumerate(x_float):
            mark = any(np.isclose(x_val, inc) for inc in include)
            if not mark and round_step:
                mark = x_val > 0 and np.isclose(np.mod(x_val, float(round_step)), 0.0)
            if mark:
                indices.append(idx)
        return indices or None

    def _plot_curve(y_values, ylabel, title, save_name, yticks=None, grid=False):
        y_plot = np.asarray(y_values[start:stop], dtype=float)
        x_plot = np.asarray(xaxis[start:stop], dtype=float)
        if y_plot.size == 0 or x_plot.size == 0:
            return

        fig, ax = plt.subplots(1, 1, figsize=(6, 5), dpi=80)
        ax.plot(
            x_plot,
            y_plot,
            color=line_color,
            marker=marker,
            markerfacecolor="none",
            markeredgecolor=line_color,
            markersize=marker_size,
            markevery=_markevery_by_rounds(x_plot),
            linestyle="-",
            linewidth=linewidth,
            clip_on=False,
        )
        ax.set_xlabel("Communication rounds", fontproperties=label_font, fontsize=12)
        ax.set_ylabel(ylabel, fontproperties=label_font, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.tick_params(axis="both", labelsize=11)
        if yticks is not None:
            ax.set_yticks(yticks)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontproperties(tick_font)
        if grid:
            ax.grid(linestyle="--", linewidth=0.5, alpha=0.7)
        ax.set_xlim(x_plot[0], x_plot[-1] + 1.0)
        fig.set_facecolor("white")
        plt.savefig(f"{data_dir}/{save_name}", bbox_inches="tight", dpi=300)
        plt.close(fig)

    start = 1
    rounds = None
    for key in ("round", "rounds", "round_list", "rounds_list"):
        if key in data and data[key] is not None:
            rounds = np.asarray(data[key])
            break
    if rounds is None or rounds.size == 0:
        xaxis = np.arange(len(data["loss"]))
    else:
        xaxis = rounds
    stop = min(len(xaxis), len(data["loss"]), len(data["accu_test"]))

    _plot_curve(data["loss"], "Loss", "Training loss", "res_loss.jpg")
    _plot_curve(
        data["accu_test"],
        "Test accuracy",
        "Test accuracy",
        "res_accu.jpg",
        grid=True,
    )
