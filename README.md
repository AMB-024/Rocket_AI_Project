# 🚀 Training an AI to Land a Rocket with Reward Shaping

## Project Overview

This project uses **Reinforcement Learning (RL)** to train an AI agent to land a spacecraft safely in the Gymnasium `LunarLander-v3` environment.

The agent is trained using **Proximal Policy Optimization (PPO)** from Stable-Baselines3.

The main objective is to explore how different reward functions affect the agent's behaviour and landing performance.

## Technologies Used

- Python 3.13
- Gymnasium
- Stable-Baselines3
- PyTorch
- PPO (Proximal Policy Optimization)
- VS Code

## Experiments

Four experiments were conducted:

1. **Baseline Model:** PPO trained using the original LunarLander reward function.
2. **Time Penalty:** A small penalty of `-0.01` was added at every frame to encourage faster landings.
3. **Reward Hacking:** A reward of `+1` was added at every frame, demonstrating how an AI can maximize reward without achieving the intended objective.
4. **Corrected Reward:** A reward based on improvement in the rocket's state was introduced, together with a small time penalty.

## Evaluation Results

Each model was evaluated over 100 episodes using the original environment without the reward wrapper.

| Model            | Training Steps | Average Score | Successful Landings |
| ---------------- | -------------: | ------------: | ------------------: |
| Baseline         |      1,000,000 |        221.36 |              88/100 |
| Time Penalty     |        300,000 |    **237.22** |          **94/100** |
| Reward Hacking   |      1,000,000 |       -110.90 |               0/100 |
| Corrected Reward |        300,000 |        217.58 |              87/100 |

A successful landing is defined as an episode with a score of at least 200.

**Important:** The experiments used different training budgets, so the results are not a perfectly controlled comparison.

## Key Findings

- The baseline model achieved successful landings with the original reward function.
- The time penalty model achieved the highest average evaluation score.
- The reward hacking experiment showed that maximizing reward does not necessarily mean completing the intended task.
- The corrected reward model achieved an average score above 200.

## Project Structure

```text
Rocket_AI_Project/
│
├── FINAL_PROJECT_REPORT.docx
├── train_lander.py
├── test_lander.py
├── random_lander.py
├── record_lander.py
│
├── ppo_lunar_lander_seed0.zip
├── ppo_lunar_lander_time_fee_seed0.zip
├── ppo_lunar_lander_hack_seed0.zip
├── ppo_lunar_lander_fixed_seed0.zip
│
├── evaluation_results.txt
├── time_fee_results.txt
├── hack_results.txt
├── fixed_results.txt
│
└── videos/
    ├── reward_lander.py
    ├── reward_hack_lander.py
    ├── reward_fixed_lander.py
    ├── rl-video-episode-0.mp4
    └── hack/
        └── rl-video-episode-0.mp4
```

## Installation

Install the required Python libraries:

```bash
pip install gymnasium[box2d] stable-baselines3
```

Run the baseline training script:

```bash
python train_lander.py
```

## Conclusion

This project demonstrates how reward design influences reinforcement learning behaviour. A poorly designed reward function can encourage unwanted behaviour, even when the agent appears to achieve a high reward.

The experiments highlight the importance of evaluating an AI agent based on its actual performance and objectives, rather than reward values alone.

---

**Project:** LunarLander PPO Reward Shaping  
**Author:** AMB-024
