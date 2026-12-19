import numpy as np
from env_5bots import FormationEnv

env = FormationEnv(
    screen=None,
    enable_obstacles=False,
    learn_gains=True
)

obs, info = env.reset(seed=42)

action = np.array([0.0, 0.0], dtype=np.float32)

clipped_steps = 0

for step in range(10000):

    obs, reward, terminated, truncated, info = (
        env.step(action)
    )

    if abs(info["raw_reward"]) > 10.0:
        clipped_steps += 1

    if step % 1000 == 0:
        print(
            f"Step: {step}, "
            f"Formation: {env.formation_error:.6f}, "
            f"Tracking: {env.tracking_error:.6f}, "
            f"Raw reward: {info['raw_reward']:.4f}, "
            f"Reward: {reward:.4f}"
        )

    if terminated or truncated:
        break

print("Final gains:", env.fixed_g1, env.fixed_g2)
print("Final formation error:", env.formation_error)
print("Final tracking error:", env.tracking_error)

print(
    "Reward clipping ratio:",
    clipped_steps / (step + 1)
)