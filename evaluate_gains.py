import numpy as np
from env_5bots import FormationEnv

gain_candidates = {
    "manual": (0.55, 0.55),
    "175k_median": (0.96896386, 0.95509970),
    "upper_bound": (1.0, 1.0)
}

robot_counts = [5, 10, 20]
num_episodes = 20
max_steps = 15000

all_results = {}

for num_robots in robot_counts:

    for name, gains in gain_candidates.items():

        print(f"\n========== {name} ==========")
        print("Fixed gains:", gains)

        env = FormationEnv(
            screen=None,
            fixed_gains=gains,
            enable_obstacles=False,
            learn_gains=False,
            num_robots=num_robots
        )

        results = []

        for seed in range(100, 100 + num_episodes):

            obs, info = env.reset(seed=seed)

            actions = np.zeros(
                env.action_space.shape,
                dtype=np.float32
            )

            stable_steps = 0
            convergence_time = None

            for step in range(max_steps):

                obs, reward, terminated, truncated, info = (
                    env.step(actions)
                )

                if (
                    env.formation_error < 0.05
                    and env.tracking_error < 0.05
                ):
                    stable_steps += 1
                else:
                    stable_steps = 0

                if stable_steps >= 400 and convergence_time is None:
                    convergence_time = (step + 1) * env.dt

                if terminated or truncated:
                    break

            success = stable_steps >= 400

            results.append({
                "seed": seed,
                "success": success,
                "formation_error": env.formation_error,
                "tracking_error": env.tracking_error,
                "convergence_time": convergence_time,
                "mean_formation_error": np.mean(
                    env.formation_error_history
                ),
                "mean_tracking_error": np.mean(
                    env.tracking_error_history
                ),
                "control_effort": np.mean(
                    env.control_effort_history
                )
            })

            print(
                f"Seed: {seed}, "
                f"Success: {success}, "
                f"Formation: {env.formation_error:.6f}, "
                f"Tracking: {env.tracking_error:.6f}, "
                f"Convergence time: {convergence_time}"
            )

        success_rate = np.mean([
            r["success"] for r in results
        ])

        print("\n========== SUMMARY ==========")

        print(f"Success rate: {success_rate * 100:.2f}%")

        print("Average final formation error:",
            np.mean([r["formation_error"] for r in results]))

        print("Average final tracking error:",
            np.mean([r["tracking_error"] for r in results]))

        print("Average control effort:",
            np.mean([r["control_effort"] for r in results]))

        print("Average trajectory formation error:",
            np.mean([
                r["mean_formation_error"]
                for r in results
            ]))

        print("Average trajectory tracking error:",
            np.mean([
                r["mean_tracking_error"]
                for r in results
            ]))

        print("Average convergence time:",
            np.mean([
                r["convergence_time"]
                for r in results
                if r["success"]
                and r["convergence_time"] is not None
            ]))
        all_results[(num_robots, name)] = results
        env.close()

import pandas as pd

summary = []

for (num_robots, name), results in all_results.items():

    times = [
        r["convergence_time"]
        for r in results
        if r["success"]
        and r["convergence_time"] is not None
    ]

    summary.append({
        "Robots": num_robots,
        "Controller": name,
        "g1": gain_candidates[name][0],
        "g2": gain_candidates[name][1],
        "Success (%)": np.mean([
            r["success"] for r in results
        ]) * 100,
        "Convergence (s)": np.mean(times) if times else np.nan,
        "Final Formation": np.mean([
            r["formation_error"] for r in results
        ]),
        "Final Tracking": np.mean([
            r["tracking_error"] for r in results
        ]),
        "Mean Formation": np.mean([
            r["mean_formation_error"] for r in results
        ]),
        "Mean Tracking": np.mean([
            r["mean_tracking_error"] for r in results
        ]),
        "Control Effort": np.mean([
            r["control_effort"] for r in results
        ])
    })

        

df = pd.DataFrame(summary)

print("\n========== FINAL COMPARISON ==========")
print(df.to_string(index=False))

df.to_csv("gain_comparison.csv", index=False)
