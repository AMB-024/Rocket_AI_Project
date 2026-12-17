
import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")
model = PPO.load("ppo_lunar_lander_fixed_seed0")

scores = []
successes = 0
crashes = 0
timeouts = 0

for episode in range(100):
    observation, info = env.reset()
    terminated = False
    truncated = False
    total_reward = 0

    while not terminated and not truncated:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

    scores.append(total_reward)

    if total_reward >= 200:
        successes += 1
    if terminated and total_reward < 0:
        crashes += 1
    if truncated:
        timeouts += 1

    print(f"Episode {episode + 1}: {total_reward:.2f}")

average_score = sum(scores) / len(scores)

print("\n---------- FINAL RESULTS ----------")
print(f"Average score: {average_score:.2f}")
print(f"Successful episodes (>=200): {successes}")
print(f"Crashes: {crashes}")
print(f"Timeouts: {timeouts}")

env.close()
