
import gymnasium as gym
from stable_baselines3 import PPO


class HackRewardWrapper(gym.Wrapper):
    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(
            action)

        x, y, vx, vy, angle, spin, left, right = observation

        reward += 1

        return observation, reward, terminated, truncated, info


env = gym.make("LunarLander-v3")
env = HackRewardWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    gamma=0.999,
    verbose=1,
    seed=0
)

model.learn(total_timesteps=1_000_000)

model.save("ppo_lunar_lander_hack_seed0")

env.close()
