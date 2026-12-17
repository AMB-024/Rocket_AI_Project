import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3", render_mode="rgb_array")

env = RecordVideo(
    env,
    video_folder="videos/hack",
    episode_trigger=lambda episode: True
)

model = PPO.load("ppo_lunar_lander_hack_seed0")

observation, info = env.reset()

terminated = False
truncated = False

while not terminated and not truncated:
    action, _states = model.predict(observation, deterministic=True)
    observation, reward, terminated, truncated, info = env.step(action)

env.close()
