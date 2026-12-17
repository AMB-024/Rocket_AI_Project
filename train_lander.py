
import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")

model = PPO(
    "MlpPolicy",
    env,
    gamma=0.999,
    verbose=1,
    seed=0
)

model.learn(total_timesteps=1_000_000)

model.save("ppo_lunar_lander_seed0")

env.close()
