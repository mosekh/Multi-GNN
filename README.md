# Multi-GNN — Revised Implementation for Anti-Money Laundering

This repository is an independent, unofficial revision of [IBM Multi-GNN](https://github.com/IBM-Labs/Multi-GNN), the implementation that accompanies the following two papers:

- Egressy et al., [Provably Powerful Graph Neural Networks for Directed Multigraphs](https://arxiv.org/abs/2306.11586) (AAAI 2024)
- Altman et al., [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424) (NeurIPS 2023)

I am grateful to the authors for making their code and datasets publicly available. My work builds directly on theirs. This repository is not affiliated with or endorsed by the authors or IBM, and I am responsible for any errors in the changes.

The repository contains four Graph Neural Network model classes ([GIN](https://arxiv.org/abs/1810.00826), [GAT](https://arxiv.org/abs/1710.10903), [PNA](https://arxiv.org/abs/2004.05718), [RGCN](https://arxiv.org/abs/1703.06103)) and the model adaptations of [Egressy et al.](https://arxiv.org/abs/2306.11586) for financial crime detection. It focuses on the Anti-Money Laundering (AML) use case.

**Contents:** [About this version](#about-this-version) · [Changes](#changes-from-the-original-version) · [Setup](#setup) · [Usage](#usage) · [Evaluation metrics](#evaluation-metrics) · [Notes for follow-up research](#notes-for-follow-up-research) · [Citation](#citation) · [License](#license)

## About this version
While studying the code, I found several implementation details that could be refined, and I adapted the code to recent library versions. I share the result here in the hope that it is useful for follow-up research.

- **What stays the same:** the model architectures, the hyperparameters, the data split and the experimental design.
- **What changes:** details of evaluation, sampling, preprocessing and model saving. Every change is documented in an issue and a pull request (see the table below).

The changes do not affect the ideas or the theoretical results of the original papers. I also do not know which version of the code was used for the published experiments, so the changes should not be read as a statement about the published results.

Several changes influence the measured scores, for example because they change which transactions are evaluated. Scores obtained with this version are therefore not directly comparable with scores obtained with the original code. For a fair comparison, please run all methods with the same version.

### Tags
| Tag | Description |
| --- | --- |
| `upstream-original` | The original IBM version (commit `252b025`), without any changes. |
| `upstream-original-pyg27` | The original version plus the one-line change that is needed to run it with PyTorch Geometric 2.7 and later. Use this tag to reproduce the behavior of the original code. |
| `v1-fixed` | The original version plus all changes listed below. |
| `v1.1` | `v1-fixed` plus license notices, this README and pinned package versions in `env.yml`. The behavior of the code is the same as in `v1-fixed`. |

To work with the original and the revised version side by side:
```
git worktree add ../Multi-GNN-original upstream-original-pyg27
```

## Changes from the original version

**Changes that can influence the scores**

| Change | Affected experiments | Issue | Pull request |
| --- | --- | --- | --- |
| The model is switched to evaluation mode for validation and testing. | All | [#5](https://github.com/mosekh/Multi-GNN/issues/5) | [#6](https://github.com/mosekh/Multi-GNN/pull/6) |
| Transaction IDs are stored as integers, so that they stay unique in large datasets. | Medium and Large datasets | [#7](https://github.com/mosekh/Multi-GNN/issues/7) | [#8](https://github.com/mosekh/Multi-GNN/pull/8) |
| All seed transactions are included in training and evaluation, also when the receiving account has more transactions than are sampled. | All | [#9](https://github.com/mosekh/Multi-GNN/issues/9) | [#10](https://github.com/mosekh/Multi-GNN/pull/10) |
| Epoch 0 is considered when the best model is selected. | Mainly fine-tuning with few epochs | [#13](https://github.com/mosekh/Multi-GNN/issues/13) | [#14](https://github.com/mosekh/Multi-GNN/pull/14) |
| All features except the timestamp are normalized with the statistics of the training data. | All | [#19](https://github.com/mosekh/Multi-GNN/issues/19) | [#20](https://github.com/mosekh/Multi-GNN/pull/20) |
| RGCN reads the payment format as the edge type, also when port numbers or time deltas are added. | RGCN with `--ports` or `--tds` | [#21](https://github.com/mosekh/Multi-GNN/issues/21) | [#22](https://github.com/mosekh/Multi-GNN/pull/22) |
| Forward and reverse edges have separate feature tensors, so that port numbers and time deltas are swapped for the reverse edges only. | `--reverse_mp` with `--ports` or `--tds` | [#23](https://github.com/mosekh/Multi-GNN/issues/23) | [#24](https://github.com/mosekh/Multi-GNN/pull/24) |
| Port numbers of simultaneous transactions are assigned in a stable order. | `--ports`, `--tds` | [#25](https://github.com/mosekh/Multi-GNN/issues/25) | [#26](https://github.com/mosekh/Multi-GNN/pull/26) |
| Currencies and payment formats have the same IDs in all datasets. | All, most relevant for transfer learning | [#27](https://github.com/mosekh/Multi-GNN/issues/27) | [#28](https://github.com/mosekh/Multi-GNN/pull/28) |

**Compatibility, usability and additional reporting**

| Change | Issue | Pull request |
| --- | --- | --- |
| PyTorch Geometric 2.7 and later is supported. | [#2](https://github.com/mosekh/Multi-GNN/issues/2) | [#3](https://github.com/mosekh/Multi-GNN/pull/3) |
| `--num_neighs` accepts values on the command line. | [#1](https://github.com/mosekh/Multi-GNN/issues/1) | [#4](https://github.com/mosekh/Multi-GNN/pull/4) |
| `--unique_name` accepts a name, so that several models can be saved. | [#11](https://github.com/mosekh/Multi-GNN/issues/11) | [#12](https://github.com/mosekh/Multi-GNN/pull/12) |
| `--inference` works with saved models and reports precision and recall. | [#15](https://github.com/mosekh/Multi-GNN/issues/15) | [#16](https://github.com/mosekh/Multi-GNN/pull/16) |
| The additional metric `f1_main` is reported. | [#17](https://github.com/mosekh/Multi-GNN/issues/17) | [#18](https://github.com/mosekh/Multi-GNN/pull/18) |

## Setup
**1. Install the environment.** `env.yml` contains the versions that I use: Python 3.10, PyTorch 2.12.0 with CUDA 13.0 and PyTorch Geometric 2.8.1 on Linux with NVIDIA A100 GPUs. For another CUDA version, follow the comment in the file. PyTorch Geometric 2.4 or later is required.
```
conda env create -f env.yml
conda activate multignn
```

**2. Download the data** from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/data) and store each dataset in its own folder. The folder name is used for `--data` and should start with `Small`, `Medium` or `Large`:
```
aml_data/
├── Small_HI/HI-Small_Trans.csv
└── Small_LI/LI-Small_Trans.csv
```

**3. Preprocess the transaction files.** This creates `formatted_transactions.csv` in the same folder:
```
python format_kaggle_files.py /path/to/aml_data/Small_HI/HI-Small_Trans.csv
```
Files that were preprocessed with the original version have to be preprocessed again, because the category IDs have changed ([#27](https://github.com/mosekh/Multi-GNN/issues/27)).

**4. Set the paths** in `data_config.json`. `aml_data` is the folder that contains the dataset folders. `model_to_save` and `model_to_load` are the folders for saved models. Make sure the `model_to_save` directory exists before running with `--save_model`.

**5. Set up logging.** Results are logged to [Weights & Biases](https://wandb.ai). Run `wandb login` once and replace `your_proj_name` in `training.py` and `inference.py` with your project name. Use `--testing` to run the code without it. In both cases, the scores of every epoch are also written to `logs/logs.log`.

## Usage
Two arguments are required: `--data` (the name of the dataset folder) and `--model` (`gin`, `gat`, `pna` or `rgcn`). For example, to train a standard GIN:
```
python main.py --data Small_HI --model gin
```

The model adaptations are selected with the following arguments:

| Argument | Description |
| --- | --- |
| `--emlps` | Edge updates via MLPs |
| `--reverse_mp` | Reverse message passing |
| `--ego` | Ego IDs for the center nodes |
| `--ports` | Port numberings for edges |
| `--tds` | Time deltas between subsequent transactions |

Thus, to run Multi-GIN with edge updates:
```
python main.py --data Small_HI --model gin --emlps --reverse_mp --ego --ports
```

### Further arguments
| Argument | Default | Description |
| --- | --- | --- |
| `--seed` | `1` | Random seed. |
| `--n_epochs` | `100` | Number of training epochs. |
| `--batch_size` | `8192` | Number of seed transactions per batch. |
| `--num_neighs` | `100 100` | Number of neighbors sampled per hop, e.g. `--num_neighs 50 50`. |
| `--main_days` | From the dataset name | Length of the regular period in days, used for `f1_main` (see [Evaluation metrics](#evaluation-metrics)). |
| `--save_model` | Off | Saves the best model to `model_to_save`. **Requires `--unique_name`.** |
| `--finetune` | Off | Loads a trained model from `model_to_load` and continues training. **Requires `--unique_name`.** |
| `--inference` | Off | Loads a trained model from `model_to_load` and only evaluates it. **Requires `--unique_name`.** |
| `--unique_name` | None | Name of the saved model. |
| `--testing` | Off | Disables logging to Weights & Biases. |
| `--tqdm` | Off | Displays a progress bar. |

### Saving, loading and transfer learning
`--unique_name` takes a name and is required whenever a model is saved or loaded. The model is stored as `checkpoint_<name>.tar`. Please use a different name for each run, since a model with the same name is overwritten:
```
python main.py --data Small_HI --model gin --seed 1 --save_model --unique_name gin_hi_s1
python main.py --data Small_HI --model gin --inference --unique_name gin_hi_s1
```

To fine-tune this model on another dataset, set `model_to_load` and `model_to_save` to the same folder and run:
```
python main.py --data Small_LI --model gin --n_epochs 5 --finetune --save_model --unique_name gin_hi_s1
python main.py --data Small_LI --model gin --inference --unique_name gin_hi_s1_finetuned
```
The fine-tuned model is stored as `checkpoint_<name>_finetuned.tar`. Always pass the same model and adaptation arguments with which the model was trained.

## Evaluation metrics
The task is to classify each transaction as licit or illicit. All scores refer to the illicit class.

| Metric | Name in Weights & Biases | Description |
| --- | --- | --- |
| F1 | `f1/test` | F1 score of the whole test set, as in the original version. |
| `f1_main` | `f1_main/test` | F1 score of the test transactions in the regular period only. |
| Best F1 | `best_test_f1`, `best_test_f1_main` | Test scores of the epoch with the best validation F1 score. |

**Why `f1_main`?** In the simulated data, normal activity stops after a fixed number of days, while laundering chains continue. The last days therefore contain few transactions, most of which are illicit. Since the data is split by time, this segment belongs to the test set. For HI-Small, [Relvas and Bernardo (2026)](https://arxiv.org/abs/2611.18914) (Section 7.6.2) report that this segment consists of 1,108 transactions, that 59% of them are illicit, and that it holds 41% of the illicit transactions in the test set. `f1_main` leaves this segment out and shows how well a model performs during the regular period.

**How is the regular period defined?** `--main_days N` keeps the transactions of the first `N` days after the first transaction in the dataset. By default, `N` follows Table 4 of [Altman et al.](https://arxiv.org/abs/2306.16424): 10 days for `Small`, 16 days for `Medium` and 97 days for `Large`. For folder names that start differently, please set `--main_days` explicitly. `N` must be large enough to include at least the first day of the test set.

## Notes for follow-up research
I kept the following properties of the original implementation to stay close to the original experiments. They may be relevant if you build on this code.

- **Ego IDs:** Many seed transactions are processed in one batch, and the end points of all of them are marked. A node can therefore also see the marks of other seed transactions.
- **Dropout:** For GIN, PNA and RGCN, the value `dropout` in `model_settings.json` has no effect. `final_dropout` is used by all models.
- **PNA:** With `--reverse_mp`, the degree statistics are computed from incoming and outgoing edges together.
- **Hyperparameters:** `model_settings.json` contains one set of values per model, which is used for all datasets.
- **Temporal setting:** As described in the papers, all transactions of a split are available when it is evaluated. The neighborhood of a transaction can therefore contain later transactions of the same period.

Please report the mean and standard deviation over several seeds, since the scores can vary noticeably between runs.

## Citation
If you use this code, please cite the original papers:
```bibtex
@inproceedings{egressy2024provably,
  title     = {Provably Powerful Graph Neural Networks for Directed Multigraphs},
  author    = {Egressy, B{\'e}ni and von Niederh{\"a}usern, Luc and Blanu{\v{s}}a, Jovan and Altman, Erik and Wattenhofer, Roger and Atasu, Kubilay},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {38},
  number    = {10},
  pages     = {11838--11846},
  year      = {2024},
  doi       = {10.1609/aaai.v38i10.29069}
}

@inproceedings{altman2023realistic,
  title     = {Realistic Synthetic Financial Transactions for Anti-Money Laundering Models},
  author    = {Altman, Erik and Blanu{\v{s}}a, Jovan and von Niederh{\"a}usern, Luc and Egressy, B{\'e}ni and Anghel, Andreea and Atasu, Kubilay},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {29851--29874},
  year      = {2023}
}
```

The figures in [Evaluation metrics](#evaluation-metrics) are taken from the following preprint:
- C. E. M. Relvas and G. di Giovanni Bernardo. *How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences?* [arXiv:2611.18914](https://arxiv.org/abs/2611.18914), 2026.

## License
This project is licensed under the [Apache License 2.0](LICENSE), like the original work. Files that differ from the original version carry a notice that describes the changes. This README has been rewritten for the revised version.
