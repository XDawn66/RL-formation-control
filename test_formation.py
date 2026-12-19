import numpy as np
from env_5bots import FormationEnv

env = FormationEnv(
    screen=None,
    fixed_gains=(0.96896386, 0.95509970),
    enable_obstacles=False,
    learn_gains=False,
    num_robots=20
)
obs, info = env.reset(seed=42)

actions = np.zeros(
    env.action_space.shape,
    dtype=np.float32
)

print("Observation shape:", obs.shape)
print("Action shape:", actions.shape)
print("Gamma shape:", env.Gamma.shape)

for step in range(15000):

    obs, reward, terminated, truncated, info = (
        env.step(actions)
    )

    if step % 1000 == 0:
        print(
            f"Step: {step}, "
            f"Formation: {env.formation_error:.6f}, "
            f"Tracking: {env.tracking_error:.6f}"
        )

    if terminated or truncated:
        break

print("Final formation error:", env.formation_error)
print("Final tracking error:", env.tracking_error)
print("Obstacle count:", len(env.obstacles))

gain_history = np.array(env.gamma_history)

print(
    "Gains unchanged:",
    np.allclose(
        gain_history,
        [env.fixed_g1, env.fixed_g2]
    )
)

print("Gain standard deviation:",
      np.std(gain_history, axis=0))

print("Initial gains:", gain_history[0])
print("Final gains:", gain_history[-1])