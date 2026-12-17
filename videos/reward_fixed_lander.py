import gymnasium as gym
from stable_baselines3 import PPO


class ImprovedRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.previous_quality = 0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_quality = self.get_quality(observation)
        return observation, info

    def get_quality(self, observation):
        x, y, vx, vy, angle, spin, left, right = observation

        return -(
            abs(x) +
            abs(vx) +
            abs(vy) +
            abs(angle) +
            abs(spin)
        )

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(
            action)

        quality = self.get_quality(observation)
        reward += quality - self.previous_quality
        reward -= 0.01

        self.previous_quality = quality

        return observation, reward, terminated, truncated, info


env = gym.make("LunarLander-v3")
env = ImprovedRewardWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    gamma=0.999,
    verbose=1,
    seed=0
)

model.learn(total_timesteps=300_000)

model.save("ppo_lunar_lander_fixed_seed0")

env.close()
