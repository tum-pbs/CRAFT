<h1 align="center">CRAFT: Conflict-Resolved Aggregation for <br/> Federated Training</h1>

<h4 align="center"><a href="https://iziqi.github.io/">Ziqi Wang</a>, <a href="https://qiauil.github.io/">Qiang Liu</a>, and <a href="https://ge.in.tum.de/about/n-thuerey/">Nils Thuerey</a></h4>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/paris/poster/152651"><img src="https://img.shields.io/badge/NeurIPS-2026-5B3F91" alt="CRAFT at NeurIPS 2026"/></a>
  <a href="https://iziqi.github.io/assets/images/publications/poster_CRAFT.pdf"><img src="https://img.shields.io/badge/Poster-PDF-6C757D" alt="CRAFT poster PDF"/></a>
  <a href="https://arxiv.org/abs/2605.21317"><img src="https://img.shields.io/badge/arXiv-2605.21317-b31b1b?logo=arxiv" alt="Read on arXiv"/></a>
</p>

This repository contains the official implementation of the NeurIPS 2026 paper [*CRAFT: Conflict-Resolved Aggregation for Federated Training*](https://arxiv.org/abs/2605.21317). The implementation is built on <a href="https://github.com/flwrlabs/flower"><img src="assets/logo_Flower.png" height="16" alt=""/>&nbsp;Flower</a> and comes with experiment configurations.

## Overview

In federated learning, clients train a shared model on their own data. When their updates conflict, averaging them can produce a global update that works against some clients. CRAFT addresses this by projecting a reference derived from the previous round's aggregate onto a conflict-free set defined by alignment constraints for the current client updates.

<p align="center">
  <a href="assets/poster-01-federated-learning.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-01-federated-learning-stacked.svg"/>
      <img src="assets/poster-01-federated-learning.svg" alt="1. Federated / distributed learning. A server broadcasts a model, clients train on local data and upload updates, and the server applies the aggregate." width="760"/>
    </picture>
  </a>
</p>

In each round, the server broadcasts the global model to the selected clients. Each client trains locally and sends back an update. The question is how to combine those updates when they disagree.

<p align="center">
  <a href="assets/poster-02-update-conflict.svg"><img src="assets/poster-02-update-conflict.svg" alt="2. When updates conflict. A two-client example where the average has negative alignment with client 1. The cone contains directions that align positively with both clients." width="560"/></a>
</p>

In this two-client example, the average has a negative inner product with client 1's update. Every direction inside the shaded cone has a positive inner product with both client updates. This gives a geometric criterion for choosing an aggregate that aligns with both clients.

<p align="center">
  <a href="assets/poster-03-conflict-free-formulation.svg"><img src="assets/poster-03-conflict-free-formulation.svg" alt="3. Conflict-free formulation. The normalized client updates form the rows of U_t. The equation U_t g = rho_t imposes positive alignment targets on the aggregate." width="560"/></a>
</p>

To impose positive alignment, CRAFT stacks the normalized client updates as the rows of $\mathbf{U}_t$ and collects the positive alignment targets in $\boldsymbol{\rho}_t$. When these targets are jointly feasible, $\mathbf{U}_t\mathbf{g}=\boldsymbol{\rho}_t$ defines an affine set inside the conflict-free cone. The aggregation rule then selects one update from this set.

<p align="center">
  <a href="assets/poster-04-projection-choices.svg"><img src="assets/poster-04-projection-choices.svg" alt="4. Projection choices. ConFIG selects the minimum-norm feasible update, and CRAFT selects the feasible update closest to its reference." width="460"/></a>
</p>

CRAFT selects the feasible update closest to its reference. With a zero reference, that projection gives the minimum-norm solution used by [ConFIG (Liu et al., ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94e85561a342de88b559b72c9b29f638-Abstract-Conference.html).

<p align="center">
  <a href="assets/craft-geometry.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/craft-geometry-stacked.svg"/>
      <img src="assets/craft-geometry.svg" alt="5. CRAFT geometry. Two client updates in three dimensions. The correction and decomposition views show how CRAFT projects its reference onto the feasible line." width="920"/>
    </picture>
  </a>
</p>

In this three-dimensional example, the two alignment constraints define a feasible line. The correction view shows how CRAFT moves the reference to the nearest point on that line. The decomposition view shows the same point as the sum of the ConFIG solution and the component of the reference orthogonal to the plane spanned by the client updates.

<p align="center">
  <a href="assets/poster-06-craft-features.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-06-craft-features-stacked.svg"/>
      <img src="assets/poster-06-craft-features.svg" alt="6. CRAFT features. A momentum-like reference, a separate projection for each parameter group, and an O(T^(-1/2)) stationarity rate under feasible targets and scheduled step sizes." width="920"/>
    </picture>
  </a>
</p>

CRAFT applies this projection independently to each layer group and concatenates the resulting updates. Each group starts with a zero reference and uses its normalized aggregate from the previous round as the reference thereafter. The stationarity rate shown in the figure applies under the paper's assumptions.

<p align="center">
  <a href="assets/poster-07-training-results.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-07-training-results-stacked.svg"/>
      <img src="assets/poster-07-training-results.svg" alt="7. Training dynamics and client accuracy. Test accuracy over communication rounds, per-client accuracy histograms, and mean accuracy for all clients and for the top and bottom 10%." width="920"/>
    </picture>
  </a>
</p>

The experiments track both convergence and variation in accuracy across clients. The top panels show mean test accuracy over communication rounds on FEMNIST and CIFAR-10. The bottom panels compare the distribution of client test accuracies on CIFAR-10 and CIFAR-100, including the mean accuracy of the top and bottom 10% of clients.

<p align="center">
  <a href="assets/poster-08-ablation.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-08-ablation-stacked.svg"/>
      <img src="assets/poster-08-ablation.svg" alt="8. Ablation of CRAFT components. CIFAR-10 and CIFAR-100 ablations for the reference and layer-wise adaptation, at three participation levels." width="790"/>
    </picture>
  </a>
</p>

To assess the contribution of the reference and layer-wise adaptation, the ablation study compares CRAFT with versions that omit one or both components. The study covers CIFAR-10 and CIFAR-100, with 10, 50, or 100 of the 1,000 clients participating per round. CRAFT with both components achieves the highest mean test accuracy in all six settings shown.

<p align="center">
  <a href="assets/poster-09-personalized-fl.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-09-personalized-fl-stacked.svg"/>
      <img src="assets/poster-09-personalized-fl.svg" alt="9. Personalized federated learning. Learning-rate heatmaps for Ditto and Ditto with CRAFT on CIFAR-100 with ResNet-20, with a 32% mean relative gain in test accuracy." width="790"/>
    </picture>
  </a>
</p>

CRAFT can also replace the averaging step used to update the shared model in personalized federated learning. Across the tested client and server learning-rate combinations on CIFAR-100 with ResNet-20, this change yielded a 32% average relative gain in test accuracy over [Ditto (Li et al., ICML 2021)](https://proceedings.mlr.press/v139/li21h.html).

<p align="center">
  <a href="assets/poster-10-broader-perspective.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/poster-10-broader-perspective-stacked.svg"/>
      <img src="assets/poster-10-broader-perspective.svg" alt="10. Broader perspective. Potential applications include PINN training, multimodal LLM training, domain generalization, multi-task learning, multi-objective reinforcement learning, and continual learning." width="790"/>
    </picture>
  </a>
</p>

The same reference-guided projection could be explored in other settings where training objectives or data sources produce conflicting updates, such as physics-informed neural networks and multi-task learning.

## Installation

Create and activate a Python 3.12 virtual environment. For local Flower simulations, choose an environment path without spaces. [Python virtual environment guide](https://docs.python.org/3.12/library/venv.html#creating-virtual-environments)

With the environment active, install CRAFT from the repository root.

```bash
python -m pip install -e .
```

## Usage

Run the YAML launcher from the repository root. You can use the configuration shown below, pass another YAML file with `--cfg`, or override settings on the command line.

```bash
python main_train.py --cfg utils/config.yaml
```

With the default YAML settings, training and evaluation use CUDA if available and CPU otherwise. Use `--device mps` to run training and evaluation on Apple GPUs via MPS.

### Native Flower

To run CRAFT directly through Flower, use one of the following commands from the repository root. Set `num-supernodes` to match `num-clients` in the selected experiment configuration.

#### CIFAR-10 / ResNet-20

```bash
flwr run . --stream \
  --federation-config \
    "num-supernodes=1000 \
     client-resources-num-cpus=2 \
     client-resources-num-gpus=0.0" \
  --run-config conf/cifar10_paper.toml
```

#### FEMNIST / MLP

```bash
flwr run . --stream \
  --federation-config \
    "num-supernodes=1000 \
     client-resources-num-cpus=2 \
     client-resources-num-gpus=0.0" \
  --run-config conf/femnist_paper.toml
```

For a CUDA simulation, set `client-resources-num-gpus` to a positive value. In YAML, use `client_resources_num_cpus` and `client_resources_num_gpus` to set the resources per client, and `simulation_num_cpus` to set the simulation's total CPU budget.

The YAML launcher saves the resolved configuration, logs, metrics, and optional plots under `results/`. To save these files when running directly through Flower, set `output-dir` to a fresh directory.

## Repository structure

- `main_train.py` and `utils/config.yaml` provide the YAML experiment interface.
- `craft/` contains the Flower apps, CRAFT strategy, models, and data pipeline.
- `conf/` contains native Flower experiment configurations.

## Citation

If this code is useful for your research, please cite the paper:

```bibtex
@inproceedings{wang2026CRAFT,
  title     = {{CRAFT}: Conflict-Resolved Aggregation for Federated Training},
  author    = {Ziqi Wang and Qiang Liu and Nils Thuerey},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

Funded by the European Union's Horizon Europe MSCA project [ModConFlex](https://modconflex.uni-wuppertal.de/en/) (grant number 101073558)

<img src="assets/logo_ModConFlex.jpg" alt="ModConFlex" height="63"/> <img src="assets/logo_EU.png" alt="Funded by the EU" height="64"/>
