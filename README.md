# FedRE-PD: Parallel and Communication-Efficient FedRE

## Credit
This project is based on the paper "FedRE: A Representation Entanglement Framework
for Model-Heterogeneous Federated Learning" (Yao et al., CVPR 2026, arXiv 2511.22265).
The original code is by the authors: https://github.com/AIResearch-Group/FedRE
Their README is in README_original.md. The first commit is their code, unchanged.

## What we changed
Files: PFLlib/system/main.py and PFLlib/system/flcore/servers/serverre.py

- `-seed`: choose the random seed
- `-bb 32|16|8`: send the server broadcast in 32, 16 or 8 bits
- `-sched True`: switch on the server learning-rate schedule the original never uses
- `-workers P`: train clients in P parallel threads
- Prints the bytes broadcast and uploaded in every round

## Results (CIFAR-10, final round, 3 seeds, laptop CPU)
FedRE-PD here means the schedule plus 16-bit broadcast.

| Split | Paper | FedRE (our run) | FedRE-PD |
| --- | --- | --- | --- |
| PRA | 86.99% | 67.30 ± 3.22% | 72.55 ± 2.76% |
| PAT | 91.06% | 86.25 ± 1.97% | 89.84 ± 0.62% |

- Broadcast per round: 205.2 KB to 102.6 KB in 16-bit (2x smaller), or 51.4 KB in 8-bit (4x smaller, PRA 72.34 ± 3.15%)
- Time per round: 51.0 s to 22.2 s with 4 workers (2.3x faster, separate 5-round test)

Our results stay below the paper's reported numbers. The improvement is over our own
run of the public code. All logs are in our_results/logs.

## How to run
    cd PFLlib/dataset
    python generate_cifar10.py noniid - dir
    cd ../system
    python main.py -data Cifar10 -nb 10 -algo FedRE -m cnn -gr 100 -lr 0.007 -lbs 32 -sbs 10 -slr 0.01 -dev cpu -eg 10 -sched True -bb 16 -seed 0

For the PAT split, use `pat` instead of `dir` and `-lr 0.008`.
