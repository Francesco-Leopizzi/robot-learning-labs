# Robot Learning Labs

An engineering portfolio of source code and experimental results documenting four Robot Learning laboratories completed in the context of the MSc in Mechatronics Engineering at Politecnico di Torino.

## Laboratory overview

| Laboratory | Experimental focus |
| --- | --- |
| [Reinforcement Learning Fundamentals](lab-01-rl-fundamentals/) | CartPole stabilization using LQR and reinforcement learning; learning-rate sensitivity, reward shaping and repeatability. |
| [Q-Learning and REINFORCE](lab-02-q-learning-and-reinforce/) | Tabular Q-learning with discretized CartPole states, constant and decaying exploration schedules, and policy-gradient variants with baseline and normalization. |
| [PPO and SAC](lab-03-ppo-and-sac/) | Stable-Baselines3 experiments on ContinuousCartPole and LunarLander, comparing sample efficiency, runtime, random seeds and hyperparameter sensitivity. |
| [Imitation Learning](lab-04-imitation-learning/) | PointMaze behavioral cloning from scripted and keyboard demonstrations, visual observations, proprioception and comparison with PPO. |

## Selected results

### Reinforcement learning: PPO vs. SAC

![PPO and SAC training curves](lab-03-ppo-and-sac/figures/Learning_Curves_PPO_SAC_task1.png)

### Imitation learning: policy evaluation

![Policy success-rate comparison](lab-04-imitation-learning/figures/task6_success_comparison.png)

## Technical skills

Python, PyTorch, Stable-Baselines3, Jupyter, reinforcement learning, feedback control, experimental evaluation and data visualization.

## Scope and reproducibility

The source files are the original laboratory implementations, including course-provided scaffolding and third-party components where applicable. Existing attribution is retained; not all code is claimed as original student work. Assignment sheets, lecture slides, original notebook templates and trained checkpoints are excluded. Some scripts require additional generated data, models or environment setup; execution and reproduction have not been independently verified. Redistribution of course-provided and third-party code is subject to the relevant permissions and licenses.

Each laboratory includes its original dependency specification.

## Academic context

Robot Learning, Politecnico di Torino.
