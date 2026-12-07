# Q-Learning and REINFORCE

## Overview

Tabular Q-learning with discretized CartPole states, constant and decaying exploration schedules, and policy-gradient variants with baseline and normalization.

## Selected experimental result

![Q-learning training with GLIE](figures/training_GLIE.png)

## Further reading

- [Experimental analysis](analysis.md)
- [All result figures](figures/)
- [Original dependency versions](requirements.txt)

## Source files

- [`q-learning/comparison_task_3.3.py`](q-learning/comparison_task_3.3.py)
- [`q-learning/qlearning.py`](q-learning/qlearning.py)
- [`q-learning/value_function.py`](q-learning/value_function.py)
- [`reinforce/agent.py`](reinforce/agent.py)
- [`reinforce/cartpole.py`](reinforce/cartpole.py)
- [`reinforce/cp_cont.py`](reinforce/cp_cont.py)
- [`reinforce/multiple_cartpoles.py`](reinforce/multiple_cartpoles.py)
- [`reinforce/utils.py`](reinforce/utils.py)

## Scope and reproducibility

The source files are the original laboratory implementations, including course-provided scaffolding and third-party components where applicable. Existing attribution is retained; not all code is claimed as original student work. Assignment sheets, lecture slides, original notebook templates and trained checkpoints are excluded. Some scripts require additional generated data, models or environment setup; execution and reproduction have not been independently verified. Redistribution of course-provided and third-party code is subject to the relevant permissions and licenses.
