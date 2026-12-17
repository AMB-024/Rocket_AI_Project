
import gymnasium as gym
from stable_baselines3 import PPO


class TimePenaltyWrapper(gym.Wrapper):
    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(
            action)

        reward -= 0.01

        return observation, reward, terminated, truncated, info


env = gym.make("LunarLander-v3")
env = TimePenaltyWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    gamma=0.999,
    verbose=1,
    seed=0
)

model.learn(total_timesteps=300_000)

model.save("ppo_lunar_lander_time_fee_seed0")

env.close()
