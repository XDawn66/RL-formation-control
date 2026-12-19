import numpy as np
import pandas as pd

from stable_baselines3 import SAC
from env_5bots import FormationEnv

from custom_sac_policy import PerTokenSACPolicy
from transformer_extractor_2 import RobotTransformerExtractor
from stable_baselines3.common.torch_layers import FlattenExtractor

MODEL_PATH = "models/ctde_tran_critic_5bot_inner_III/test_400k.zip"

NUM_EPISODES = 30
NUM_ROBOTS = 5

FORMATION_THRESHOLD = 0.05
STABLE_STEPS = 400


def evaluate_episode(model, env, seed):

    obs, info = env.reset(seed=seed)

    formation_errors = []
    tracking_errors = []
    control_efforts = []

    min_clearance = np.inf
    min_robot_clearance = np.inf

    collided = False
    robot_collided = False

    obstacle_encountered = False
    obstacle_cleared = False

    convergence_time = None
    avoidance_start_time = None
    clearance_time = None
    recovery_time = None

    stable_steps = 0
    recovery_steps = 0

    robot_collision_events = 0
    robot_collision_duration = 0.0
    robot_pair_collision_duration = 0.0

    previous_collision_pairs = set()

    initial_collision_events = 0
    avoidance_collision_events = 0
    recovery_collision_events = 0
    normal_collision_events = 0

    robot_clearance_history = []

    travel_dir = (
        env.FORMATION_VELOCITY
        / np.linalg.norm(env.FORMATION_VELOCITY)
    )

    for step in range(env.max_episode_steps):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        t = (step + 1) * env.dt

        formation_error = info["formation_error"]
        tracking_error = info["tracking_error"]

        formation_errors.append(formation_error)
        tracking_errors.append(tracking_error)

        control_efforts.append(
            np.mean(env.applied_controls ** 2)
        )

        positions = np.array([
            robot.state[[0, 2]]
            for robot in env.robots
        ])

        # ====================================
        # Initial formation convergence
        # ====================================

        if convergence_time is None:

            if (
                formation_error < FORMATION_THRESHOLD
                and tracking_error < FORMATION_THRESHOLD
            ):
                stable_steps += 1
            else:
                stable_steps = 0

            if stable_steps >= STABLE_STEPS:

                convergence_time = t

       # ====================================
        # Robot-to-robot clearance
        # ====================================

        current_collision_pairs = set()
        step_min_clearance = np.inf

        for i in range(env.num_of_bots):

            for j in range(i + 1, env.num_of_bots):

                distance = np.linalg.norm(
                    positions[i] - positions[j]
                )

                clearance = distance - 2 * env.robot_radius

                min_robot_clearance = min(
                    min_robot_clearance,
                    clearance
                )

                step_min_clearance = min(
                    step_min_clearance,
                    clearance
                )

                if clearance <= 0:

                    robot_collided = True

                    current_collision_pairs.add((i, j))

        if np.isfinite(step_min_clearance):
            robot_clearance_history.append(step_min_clearance)

        # Count only newly occurring collisions
        new_collisions = (
            current_collision_pairs - previous_collision_pairs
        )

        num_new_collisions = len(new_collisions)

        robot_collision_events += num_new_collisions

        # Duration when at least one pair is colliding
        if current_collision_pairs:
            robot_collision_duration += env.dt

        # Cumulative duration across all colliding pairs
        robot_pair_collision_duration += (
            len(current_collision_pairs) * env.dt
        )

        # Identify when collisions happen
        if obstacle_cleared:

            recovery_collision_events += num_new_collisions

        elif avoidance_start_time is not None:

            avoidance_collision_events += num_new_collisions

        elif convergence_time is None:

            initial_collision_events += num_new_collisions

        else:

            normal_collision_events += num_new_collisions

        previous_collision_pairs = current_collision_pairs

        # ====================================
        # Obstacle avoidance
        # ====================================

        if len(env.obstacles) > 0:

            obstacle_encountered = True

            obstacle = np.asarray(
                env.obstacles[0]
            )

            relative_positions = positions - obstacle

            distances = np.linalg.norm(
                relative_positions,
                axis=1
            )

            collision_distance = (
                env.obstacles_radius
                + env.robot_radius
            )

            clearances = (
                distances - collision_distance
            )

            min_clearance = min(
                min_clearance,
                np.min(clearances)
            )

            if np.any(clearances <= 0):
                collided = True

            # First entry into avoidance region

            if (
                avoidance_start_time is None
                and np.min(distances)
                < env.avoidance_distance
            ):
                avoidance_start_time = t

            # Check whether ALL robots have passed
            # the obstacle along the travel direction

            longitudinal_positions = (
                relative_positions @ travel_dir
            )

            if (
                not obstacle_cleared
                and avoidance_start_time is not None
                and np.all(
                    longitudinal_positions
                    > collision_distance + env.safe_distance
                )
            ):

                obstacle_cleared = True
                clearance_time = t

            # ====================================
            # Formation recovery
            # ====================================

            if obstacle_cleared:

                if (
                    formation_error < FORMATION_THRESHOLD
                    and tracking_error < FORMATION_THRESHOLD
                ):
                    recovery_steps += 1
                else:
                    recovery_steps = 0

                if recovery_steps >= STABLE_STEPS:

                    recovery_time = (
                        t - clearance_time
                    )

                    break

        if terminated or truncated:
            break

    success = (
        obstacle_encountered
        and obstacle_cleared
        and not collided
    )

    return {
        "seed": seed,
        "num_robots": env.num_of_bots,
        "avoidance_distance": env.avoidance_distance,

        "obstacle_encountered": obstacle_encountered,
        "obstacle_cleared": obstacle_cleared,
        "success": success,

        "obstacle_collision": collided,
        "robot_collision": robot_collided,

        "min_obstacle_clearance": (
            min_clearance
            if np.isfinite(min_clearance)
            else np.nan
        ),

        "min_robot_clearance": min_robot_clearance,

        "convergence_time": convergence_time,
        "avoidance_start_time": avoidance_start_time,
        "recovery_time": recovery_time,

        "mean_formation_error": np.mean(
            formation_errors
        ),

        "mean_tracking_error": np.mean(
            tracking_errors
        ),

        "mean_control_effort": np.mean(
            control_efforts
        ),
        "robot_collision_events": robot_collision_events,

        "robot_collision_duration": robot_collision_duration,

        "robot_pair_collision_duration": robot_pair_collision_duration,

        "initial_collision_events": initial_collision_events,

        "avoidance_collision_events": avoidance_collision_events,

        "recovery_collision_events": recovery_collision_events,

        "normal_collision_events": normal_collision_events,

        "mean_robot_clearance": (
            np.mean(robot_clearance_history)
            if robot_clearance_history else np.nan
        ),
    }


if __name__ == "__main__":

    env = FormationEnv(
        screen=None,
        fixed_gains=(0.96896386, 0.95509970),
        enable_obstacles=True,
        learn_gains=False,
        num_robots=NUM_ROBOTS
    )

    # Evaluate only one obstacle per episode
    env.max_obstacle_spawns = 1

    model = SAC.load(
        MODEL_PATH,
        env=env
    )

    results = []

    for distance in [350.0]:

        env.avoidance_distance = distance

        for seed in range(NUM_EPISODES):

            result = evaluate_episode(
                model,
                env,
                seed
            )

            results.append(result)

            print(
                f"Distance: {distance}, "
                f"Seed: {seed}, "
                f"Success: {result['success']}, "
                f"Clearance: "
                f"{result['min_obstacle_clearance']:.2f}"
            )

    df = pd.DataFrame(results)

    df.to_csv(
        "ctde_evaluation_results.csv",
        index=False
    )

    print("\n========== SUMMARY ==========")

    encountered = df[df["obstacle_encountered"]]

    summary = encountered.groupby(
        "avoidance_distance"
    ).agg(
        trials=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("obstacle_collision", "mean"),
        mean_clearance=("min_obstacle_clearance", "mean"),
        worst_clearance=("min_obstacle_clearance", "min"),
        mean_convergence_time=("convergence_time", "mean"),
        mean_recovery_time=("recovery_time", "mean"),
        mean_formation_error=("mean_formation_error", "mean"),
        mean_tracking_error=("mean_tracking_error", "mean"),
        robot_collision_rate=("robot_collision", "mean"),
        mean_robot_clearance=("mean_robot_clearance", "mean"),

        mean_min_robot_clearance=("min_robot_clearance", "mean"),

        worst_robot_clearance=("min_robot_clearance", "min"),

        mean_robot_collision_events=("robot_collision_events", "mean"),

        mean_robot_collision_duration=("robot_collision_duration", "mean"),

        mean_pair_collision_duration=("robot_pair_collision_duration", "mean"),

        mean_initial_collisions=("initial_collision_events", "mean"),

        mean_avoidance_collisions=("avoidance_collision_events", "mean"),

        mean_recovery_collisions=("recovery_collision_events", "mean"),

        mean_normal_collisions=("normal_collision_events", "mean"),
    )

    print(summary.to_string())

    print("\nEncounter rate:")
    print(
        df.groupby("avoidance_distance")[
            "obstacle_encountered"
        ].mean()
    )

    summary.to_csv("ctde_evaluation_summary.csv")

    env.close()