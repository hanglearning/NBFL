# Third-party notices

The [MIT License](LICENSE) covers the code written by Hang Chen in this repository. It does not cover code from other projects, or the MNIST and CIFAR-10 data.

The projects below have no license, so their code stays under their authors' copyright and is **not** covered by the MIT License here.

## charleslipku/LotteryFL

Source: https://github.com/charleslipku/LotteryFL. Files that are copied or adapted from it:

- everything in `baseline_codebases/LotteryFL/`
- parts of `dataset/cifar10_noniid.py` and `dataset/mnist_noniid.py`

## lotteryFL_cell (Parth Jindal and Animesh Jha)

Sources: https://github.com/parthjindal/lotteryFL_cell and https://github.com/anime-sh/lotteryFL_cell. Files that contain code from it:

- `baseline_codebases/CELL_FedAvg_Standalone_PoIS/` (`baseline_utils.py`, `client.py`, `server.py`, `main.py`)
- `util.py` (model, training and pruning helper functions)
- `model/cifar10/mlp.py` and `model/mnist/mlp.py`
- parts of `dataset/cifar10_noniid.py` and `dataset/mnist_noniid.py`

`main.py` and `dataset/datasource.py` were written for NBFL but contain a few lines from it.

## harshkasyap/DecFL

Source: https://github.com/harshkasyap/DecFL. Short sections of `main.py` and `server.py` in `baseline_codebases/CELL_FedAvg_Standalone_PoIS/` are adapted from it.
