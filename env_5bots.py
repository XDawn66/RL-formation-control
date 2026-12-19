import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
import Formation_control_A as base
import random
import csv
import os


def make_ring_adjacency(n):

    A = np.zeros((n, n))

    for i in range(n):
        A[i, (i - 1) % n] = 1
        A[i, (i + 1) % n] = 1

    return A


def make_circle_offsets(n, spacing=30.0):

    radius = spacing / (2.0 * np.sin(np.pi / n))

    theta = np.linspace(
        0,
        2 * np.pi,
        n,
        endpoint=False
    )

    return np.column_stack([
        radius * np.cos(theta),
        radius * np.sin(theta)
    ])

class FormationEnv(gym.Env):
    def __init__(
        self,
        screen,
        fixed_gains=(0.5, 0.5),
        enable_obstacles=False,
        learn_gains=False,
        num_robots=5
    ):
        super().__init__()

        # switches for different stage training
        self.enable_obstacles = enable_obstacles
        self.learn_gains = learn_gains

        self.WIDTH = 1980
        self.HEIGHT = 1080
        self.screen = screen
        self.dt = 0.005

        self.robots = []
        self.num_of_bots = num_robots

        self.max_robots = max(20, num_robots)
        self.robot_feature_dim = 12
        
        # self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2* self.num_of_bots,), dtype=np.float32)
        # self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(48,), dtype=np.float32)

        if self.learn_gains:
            action_dim = 2
        else:
            action_dim = 2 * self.num_of_bots

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(action_dim,),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.max_robots, self.robot_feature_dim),  # 5 robots * (4 states + 4 errors + 4 neighbors * 4 states) = 5 * (4 + 4 + 16) = 5 * 24 = 120, but we have only 5 robots and each has 4 states and 4 errors, plus neighbor info   
            dtype=np.float32,
        )

        self.FORMATION_VELOCITY = np.array([40, 20])
        # try to make a triangle
        self.FORMATION_OFFSET = make_circle_offsets(
            self.num_of_bots
        )
        # adjacency matrix for a directed graph
        # self.A = np.array([
        #     [0, 1, 0],
        #     [0, 0, 1],
        #   
        #   [1, 0, 0]
        # ])
        
        # [a, b, c, d, e] where a,b,c,d,e are the robots and the value is 1 if they are neighbors
        self.A = make_ring_adjacency(self.num_of_bots)

        self.Degree_matrix = np.diag(
            np.sum(self.A, axis=1)
        )

        self.I = np.eye(self.num_of_bots)

        D_inv = np.linalg.inv(self.Degree_matrix)

        self.L = self.I - D_inv @ self.A

        self.I_m = np.eye(self.num_of_bots)

        print("Laplacian Matrix L:\n", self.L)
  
        # Sytem dynamics matrices for a double integrator model
        # A0 is the state transition(from current state to next state x->dx) matrix for a single robot
        # B0 is the input matrix for a single robot
        # Each robot has a state of [x, dx, y, dy] (position and velocity in 2D)
        self.A0 = np.array([
            [0, 1, 0, 0],  # dx = vx
            [0, 0, 0, 0],  # dvx = ux (handled by B0)
            [0, 0, 0, 1],  # dy = vy
            [0, 0, 0, 0]   # dvy = uy (handled by B0)
        ])

        self.B0 = np.array([
            [0, 0],  # input doesn't affect position directly
            [1, 0],  # u_x affects dvx/dt
            [0, 0],  # input doesn't affect position directly
            [0, 1]   # u_y affects dvy/dt
        ])

        # fix the formation anchor point to a specific location in the environment
        self.formation_anchor = 0
        #simple double integrator where only consider postion and velocity
        #we want to make sure robot's dynmics are indenpendent from each other,
        # since each robot has 4 states, we need to create a block diagonal matrix (3x3) x(4x4) for multiple robots
        #Av is the whole picture of the system dynamics
        #Bv is the input matrix for the whole system
        self.A_v = np.kron(np.eye(self.num_of_bots), self.A0) # This will create a 12x12 matrix 

        # For multiple robots (3 robots in this case), use the correct identity matrix for the number of states
        self.B_v = np.kron(np.eye(self.num_of_bots), self.B0)  # This will create a 12x6 matrix

        self.I_2m = np.eye(2 * 2)

        # Turning the Laplacian matrix into a 12x12 matrix to allow further calculations
        self.L1 = np.kron(self.L, np.eye(4))

        # we only have 2 g since our sytem is 2D
        # Gamma_1 = [
        #     [-g₁, -g₂,  0,    0   ],
        #     [ 0,    0,  -g₁, -g₂ ]
        # ]

        self.set_gains(
            fixed_gains[0],
            fixed_gains[1]
        )

        self.current_step = 0
        self.target = None
        self.desired_states = None
        self.last_action = 0
        self.prev_error = 0.0
        self.prev_target_dist = None
        
        # for improvement bonus

        self.formation_error = 999
        self.tracking_error = None
        self.control_effort = None
        
        # for divergence detection
        self.best_convergence_error = np.inf
        self.divergence_counter = 0
        self.control_effort = 0

        self.divergence_patience = 200   # 200 steps = 1 simulated second at dt=0.005
        self.divergence_margin = 0.32    # must be 20% worse than best error
        self.warmup_steps = 200          # do not terminate immediately after reset
        self.max_episode_steps = 30000


        # for logging
        self.gamma_history = []
        self.formation_error_history = []
        self.tracking_error_history = []
        self.control_effort_history = []

        # for stable formation bonus
        self.stable_steps = 0

        # for avoidance mode
        self.safe_distance = 30.0  # safe distance for avoidance mode
        self.robot_radius = 5.0  # radius of the robot for avoidance mode
        self.sensing_radius = 500.0

        self.obstacle_spawned = False
        self.obstacles = []
        self.obstacles_radius = 40

        self.obstacle_spawn_count = 0
        self.max_obstacle_spawns = 10

        self.last_obstacle_spawn_step = -999999
        self.obstacle_spawn_cooldown = 15000

        self.FORMATION_READY_THRESHOLD = 0.05
        self.OBSTACLE_SPAWN_DISTANCE = 1500.0


        self.avoidance_distance = 350.0
        self.early_avoidance_distance = 350.0

        # self.robot_avoidance_distance = 60.0
        
        self.robot_avoidance_distance = 25.0
        self.robot_safe_distance = 25.0
        self.robot_sensing_radius = 150.0

        self.robot_collision_weight = 5.0
        self.robot_proximity_weight = 30.0
        self.robot_collision_epsilon = 5.0

        self.nearest_robot_dist = np.full(self.num_of_bots,self.robot_sensing_radius)

        self.nearest_obstacle_dist = np.full(
            self.num_of_bots,
            self.sensing_radius
        )

        # fixed obstacle parameters
        self.fixed_obstacle_radius = 60.0
        self.fixed_obstacle_offset = 700.0

        self.formation_stable_steps = 0
        self.required_stable_steps = 400

        self.log_file = "dodge_log.csv"

        # if not os.path.exists(self.log_file):
        #     with open(self.log_file, "w", newline="") as f:
        #         writer = csv.writer(f)
        #         writer.writerow([
        #             "episode",
        #             "robot_id",
        #             "obs_dist",
        #             "lateral_avoid",
        #             "u_avoid_x",
        #             "u_avoid_y"
        #         ])

        self.episode_count = 0
        self.dodge_started = np.zeros(self.num_of_bots, dtype=bool)
        self.dodge_start_dist = np.full(self.num_of_bots, np.nan)

        self.episode_count = 0
        self.log_file = "dodge_log.csv"

        self.detail_log_file = "avoid_detail.csv"

        # if not os.path.exists(self.detail_log_file):
        #     with open(self.detail_log_file, "w", newline="") as f:
        #         writer = csv.writer(f)
        #         writer.writerow([
        #             "episode",
        #             "robot_id",
        #             "obs_dist",
        #             "avoid_lat",
        #             "formation_lat",
        #             "track_lat",
        #             "total_lat"
        #         ])

        self.prev_obs_dist = np.full(self.num_of_bots, np.inf)

        self.applied_controls = np.zeros(
        (self.num_of_bots, 2)
        )

        self.prev_lateral_offset = np.full(
            self.num_of_bots,
            np.nan
        )


    def step(self, actions):

        self.current_step += 1
        velocity = np.array([40, 20])
        self.FORMATION_VELOCITY = velocity
            
        self.desired_states = np.array([
        [self.formation_anchor[0] + offset[0], self.FORMATION_VELOCITY[0], self.formation_anchor[1] + offset[1], self.FORMATION_VELOCITY[1]]
            for offset in self.FORMATION_OFFSET
        ])


        if self.learn_gains:

            # SAC learns shared adaptive gains
            gains = 0.1 + 0.9 * (actions + 1.0) / 2.0

            self.set_gains(
                gains[0],
                gains[1]
            )

            # Disable RL avoidance during gain learning
            avoid_actions = np.zeros(
                (self.num_of_bots, 2),
                dtype=np.float32
            )

        else:

            # Fixed formation gains, RL avoidance
            avoid_actions = actions.reshape(
                self.num_of_bots, 2
            )

        
        Kp_track = 0.3
        Kd_track = 0.5

        for i in range(self.num_of_bots):
            # it will be [dx,dy] from [dx1, dy1, dx2, dy2, dx3, dy3]
            # self.robots[i].action = actions[2*i : 2*i+2]
            # self.robots[i].action = actions

            # each robot stores avoid_x, avoid_y 
            self.robots[i].action = avoid_actions[i]
        # print(f"Robot actions:")
        # print(actions.reshape(3, 2))



        g1 = self.fixed_g1
        g2 = self.fixed_g2

        normal_desired_states = np.array([
        [
            self.formation_anchor[0] + offset[0],
            self.FORMATION_VELOCITY[0],
            self.formation_anchor[1] + offset[1],
            self.FORMATION_VELOCITY[1]
        ] for offset in self.FORMATION_OFFSET])

        self.desired_states = normal_desired_states.copy()

        error = np.array([r.state for r in self.robots]).flatten() - self.desired_states.flatten()

        rho = self.L1 @ error

        r = self.Gamma @ rho

        r = np.clip(r, -10.0, 10.0)

        #print(f"self.Gamma_1: {self.Gamma_1}")


    # =========================================
    # SPAWN OBSTACLE AFTER FORMATION CONVERGES
    # =========================================

        can_spawn_again = (
            self.current_step - self.last_obstacle_spawn_step
            >= self.obstacle_spawn_cooldown
        )

        if self.formation_error < self.FORMATION_READY_THRESHOLD:
            self.formation_stable_steps += 1
        else:
            self.formation_stable_steps = 0

        if (
            self.enable_obstacles
            and
            self.formation_stable_steps >= self.required_stable_steps
            and can_spawn_again
            and self.obstacle_spawn_count < self.max_obstacle_spawns
        ):
            self.spawn_fixed_obstacle()

            self.formation_stable_steps = 0
                
        for i, robot in enumerate(self.robots):
            r_i = r[2*i:2*i+2].copy()

            # Decentralized tracking
            own_pos = robot.state[[0, 2]]
            own_vel = robot.state[[1, 3]]

            desired_pos = self.desired_states[i][[0, 2]]
            desired_vel = self.desired_states[i][[1, 3]]

            u_track = (
                Kp_track * (desired_pos - own_pos)
                + Kd_track * (desired_vel - own_vel)
            )

            AVOID_SCALE = 7.0

            formation_scale = 1.0
            tracking_scale = 1.0

            u_avoid = np.zeros(2)

            obstacle_close = self.nearest_obstacle_dist[i] < self.avoidance_distance

            robot_close = (
            not self.learn_gains and 
            self.nearest_robot_dist[i]
            < self.robot_avoidance_distance
        )

            if obstacle_close:
                formation_scale = 0.1
                tracking_scale = 0.1
                u_avoid = AVOID_SCALE * avoid_actions[i]

            elif robot_close:
                formation_scale = 1.0
                tracking_scale = 1.0
                u_avoid = AVOID_SCALE * avoid_actions[i]
            
            elif self.nearest_obstacle_dist[i] < self.avoidance_distance + 45.0:
                formation_scale = 0.6
                tracking_scale = 0.6
                u_avoid = np.zeros(2)
            else:
                formation_scale = 1
                tracking_scale = 1

            #deBUG
            # travel_dir = self.FORMATION_VELOCITY / np.linalg.norm(self.FORMATION_VELOCITY)
            # lateral_dir = np.array([-travel_dir[1], travel_dir[0]])

            # avoid_lat = np.dot(u_avoid, lateral_dir)
            # formation_lat = np.dot(formation_scale * r[2*i:2*i+2], lateral_dir)
            # track_lat = np.dot(u_track, lateral_dir)

            # total_before_clip = (
            #     formation_scale * r[2*i:2*i+2]
            #     + u_avoid
            #     + u_track
            # )

            # total_lat = np.dot(total_before_clip, lateral_dir)

            # if obstacle_close:
            #     with open("avoid_detail.csv", "a", newline="") as f:
            #         writer = csv.writer(f)
            #         writer.writerow([
            #             self.episode_count,
            #             i,
            #             self.nearest_obstacle_dist[i],
            #             avoid_lat,
            #             formation_lat,
            #             track_lat,
            #             total_lat
            #         ])



            # if obstacle_close:
            #     formation_scale = 0.2
            # elif robot_close:
            #     formation_scale = 0.5

            r_i = formation_scale * r[2*i:2*i+2].copy()
            r_i += u_avoid
            r_i += tracking_scale * u_track

            # # avoidance control
            # r_i += u_avoid

            # # tracking control
            # r_i += u_track

            # final actuator limit
            r_i_before_clip = r_i.copy()
            r_i = np.clip(r_i, -10.0, 10.0)

            self.applied_controls[i] = r_i

            dq = (
                self.A0 @ robot.state.reshape(4, 1)
                + self.B0 @ r_i.reshape(2, 1)
            )

            robot.state += dq.flatten() * self.dt
                    # print(f"dq for robot {i}: {dq.flatten() * self.dt}")
            
            # print(
            #     f"robot {i}: "
            #     f"formation={r[2*i:2*i+2]}, "
            #     f"track={u_track}, "
            #     f"avoid={u_avoid}, "
            #     f"obs_dist={self.nearest_obstacle_dist[i]}, "
            #     f"robot_dist={self.nearest_robot_dist[i]},"
            #     f"before_clip={r_i_before_clip}, "
            #     f"after_clip={r_i}, "
            # )

            obs_dist = self.nearest_obstacle_dist[i]
            travel_dir = self.FORMATION_VELOCITY / np.linalg.norm(self.FORMATION_VELOCITY)
            lateral_dir = np.array([-travel_dir[1], travel_dir[0]])

            lateral_avoid = abs(np.dot(u_avoid, lateral_dir))

            if obs_dist >= self.avoidance_distance:
                self.dodge_started[i] = False

            if lateral_avoid > 1.0 and not self.dodge_started[i]:
                self.dodge_started[i] = True
                self.dodge_start_dist[i] = obs_dist

            #     with open(self.log_file, "a", newline="") as f:
            #         writer = csv.writer(f)
            #         writer.writerow([
            #             self.episode_count,
            #             i,
            #             obs_dist,
            #             lateral_avoid,
            #             u_avoid[0],
            #             u_avoid[1]
            #         ])

            # approaching = obs_dist < self.prev_obs_dist[i]

            # if 75.0 <= obs_dist <= self.avoidance_distance and approaching:

            #     travel_dir = (
            #         self.FORMATION_VELOCITY
            #         / np.linalg.norm(self.FORMATION_VELOCITY)
            #     )
            #     lateral_dir = np.array([
            #         -travel_dir[1],
            #         travel_dir[0]
            #     ])

            #     avoid_lat = np.dot(u_avoid, lateral_dir)

            #     formation_control = (
            #         formation_scale * r[2*i:2*i+2]
            #     )
            #     formation_lat = np.dot(
            #         formation_control,
            #         lateral_dir
            #     )

            #     track_lat = np.dot(
            #         u_track,
            #         lateral_dir
            #     )

            #     total_control = (
            #         formation_control
            #         + u_avoid
            #         + u_track
            #     )

            #     total_lat = np.dot(
            #         total_control,
            #         lateral_dir
            #     )

            #     with open(
            #         "approach_detail.csv",
            #         "a",
            #         newline=""
            #     ) as f:

            #         writer = csv.writer(f)

            #         writer.writerow([
            #             self.episode_count,
            #             i,
            #             obs_dist,
            #             avoid_lat,
            #             formation_lat,
            #             track_lat,
            #             total_lat
            #         ])
            #         self.prev_obs_dist[i] = obs_dist

        # r_i += FORMATION_VELOCITY
        # dq = A0 @ self.state.reshape(4, 1) + B0 @ r_i.reshape(2, 1)
        # self.state += dq.flatten() * DT


        self.formation_anchor += self.FORMATION_VELOCITY * self.dt

        self.desired_states[:, 0] = (
            self.formation_anchor[0]
            + self.FORMATION_OFFSET[:, 0]
        )

        self.desired_states[:, 2] = (
            self.formation_anchor[1]
            + self.FORMATION_OFFSET[:, 1]
        )

        self.last_action = actions


        # self.desired_states = np.array([
        # [self.formation_anchor[0] + offset[0], self.FORMATION_VELOCITY[0], self.formation_anchor[1] + offset[1], self.FORMATION_VELOCITY[1]]
        #     for offset in self.FORMATION_OFFSET
        # ])


        reward = self.get_reward()

        raw_reward = reward

        reward = float(reward)

        # only after initial training
        # if not self.learn_gains:
        #     reward = float(np.clip(reward, -10.0, 10.0))
        # else:
        #     reward = float(reward)

        # print(
        #     f"collisions={self.collision_penalty}, "
        #     f"raw_reward={raw_reward:.2f}, "
        #     f"final_reward={reward:.2f}"
        # )

        self.gamma_history.append([g1, g2])
        self.formation_error_history.append(self.formation_error)  

        self.tracking_error_history.append(
            self.tracking_error
)

        self.control_effort_history.append(
            np.mean(np.square(self.applied_controls))
        )

        failure = False


        if self.current_step > self.warmup_steps:

            # Update best result seen during this episode
            if self.convergence_error < self.best_convergence_error:
                self.best_convergence_error = self.convergence_error
                self.divergence_counter = 0

            # Significantly worse than the best state reached so far
            elif self.convergence_error > (
                self.best_convergence_error * (1.0 + self.divergence_margin)
            ):
                self.divergence_counter += 1

            # Slightly worse, but not enough to call it divergence
            else:
                self.divergence_counter = max(0, self.divergence_counter - 1)

            if self.divergence_counter >= self.divergence_patience:
                failure = True
        
        obs = self._get_observation()
        info = {}

        #terminated = failure
        terminated = False
    

        # if reward < -100.0:
        #     terminated = True
        truncated = self.current_step >= self.max_episode_steps

        # if failure:
        #     reward = -10.0

        info = {
            "convergence_error": float(self.convergence_error),
            "best_convergence_error": float(self.best_convergence_error),
            "divergence_counter": self.divergence_counter,
            "failure": failure,
            "raw_reward": float(raw_reward),

            "obstacle_collisions": self.collision_penalty,
            "robot_collisions": self.robot_collision_penalty,
            "near_obstacle_penalty": self.near_obstacle_penalty,
            "obstacle_spawn_count": self.obstacle_spawn_count,

            "formation_error": self.formation_error,
            "tracking_error": self.tracking_error
        }

        return obs, reward, terminated, truncated, info
    
    def get_reward(self):
        w1 = 9.4
        w2 = 6.0
        w3 = 0.01
        # w1 = 4.7
        # w2 = 0.3
        # w3 = 0.01
        #dist_to_target = np.linalg.norm(self.formation_anchor - self.target)


        desired_positions = np.array([s[[0, 2]] for s in self.desired_states])
        error = self.robots[0].get_obs(self.robots, self.desired_states)
        
        normalization = 1000.0 * np.sqrt(
            self.num_of_bots / 5.0
        )

        self.formation_error = np.linalg.norm(
            self.L1 @ error
        ) / normalization

        self.tracking_error = np.linalg.norm(
            error
        ) / normalization

        # to not accidently penalize SAC during gain training
        if self.learn_gains:
            self.control_effort = np.mean(
                np.square(self.applied_controls)
            ) / 100.0
        else:
            self.control_effort = np.mean(
                np.square(self.last_action)
            )


        # self.prev_target_dist = dist_to_target

        # panaializing individual robot errors to see if we can get better reward design
        pos_errors = []

        
        base_reward = (-w1 * (self.formation_error)**2  - w2 * (self.tracking_error)**2 - w3 * (self.control_effort)**2)    
         
        stable_bonus = np.exp(-4 * self.formation_error)

        pos_errors = []

        for i, r in enumerate(self.robots):
            pos_i = r.state[[0, 2]]
            desired_i = self.desired_states[i][[0, 2]]
            pos_errors.append(np.linalg.norm(pos_i - desired_i))

        avg_robot_error = np.mean(pos_errors) / 1000.0
        worst_robot_error = np.max(pos_errors) / 1000.0

        self.convergence_error = (avg_robot_error + 2.0 * worst_robot_error)

        reward = base_reward + stable_bonus -2.0 * avg_robot_error**2 -5.0 * worst_robot_error**2

        good_formation = (
            self.formation_error < 0.05
            and self.tracking_error < 0.05
        )

        if good_formation:
            self.stable_steps += 1
        else:
            self.stable_steps = 0

        stay_bonus = (self.stable_steps / 500.0) * max(0.0, 1.0 - self.formation_error)

        reward += min(stay_bonus, 1.0)

        # =====================================================
        # collision avoidance
        # =====================================================

        self.collision_penalty = 0.0
        self.robot_collision_penalty = 0.0
        self.near_obstacle_penalty = 0.0

        #inner collision
        self.near_robot_penalty = 0.0

        collision_distance = self.robot_radius + self.obstacles_radius

        safe_center_distance = (
            collision_distance + self.safe_distance
        )

        # reward for robot to objects
        # direction of formation travel
        travel_dir = self.FORMATION_VELOCITY / np.linalg.norm(self.FORMATION_VELOCITY)
        lateral_dir = np.array([-travel_dir[1], travel_dir[0]])

        k_lat = 0.06

        # reward for robot to obstacles
        for i, robot in enumerate(self.robots):
            robot_pos = robot.state[[0, 2]]

            if len(self.obstacles) > 0:
                obstacle_array = np.asarray(self.obstacles, dtype=float)

                distances = np.linalg.norm(
                    obstacle_array - robot_pos,
                    axis=1
                )

                nearest_idx = np.argmin(distances)
                min_dist = distances[nearest_idx]

                nearest_obstacle_pos = obstacle_array[nearest_idx]

                # collision / near obstacle penalty
                if min_dist < collision_distance:
                    self.collision_penalty += 1.0

                elif min_dist < safe_center_distance:
                    self.near_obstacle_penalty += (
                        safe_center_distance - min_dist
                    ) / self.safe_distance

                # lateral avoidance progress
                if min_dist < self.avoidance_distance:

                    rel_obs = nearest_obstacle_pos - robot_pos

                    lateral_offset = abs(
                        np.dot(rel_obs, lateral_dir)
                    )

                    if np.isfinite(self.prev_lateral_offset[i]):

                        lateral_progress = (
                            lateral_offset
                            - self.prev_lateral_offset[i]
                        )

                        reward += k_lat * lateral_progress

                    self.prev_lateral_offset[i] = lateral_offset

                else:
                    self.prev_lateral_offset[i] = np.nan

        # =====================================================
        # Inter-robot collision avoidance
        # =====================================================

        positions = np.array([
            robot.state[[0, 2]]
            for robot in self.robots
        ])

        robot_collision_distance = 2.0 * self.robot_radius

        # -----------------------------------------------------
        # Reciprocal nearest-robot proximity penalty
        # -----------------------------------------------------

        for i in range(self.num_of_bots):

            distances = np.linalg.norm(
                positions - positions[i],
                axis=1
            )

            # Exclude the robot itself
            distances[i] = np.inf

            min_dist = np.min(distances)

            # Apply nonlinear penalty inside safety region
            if min_dist < self.robot_safe_distance:

                penalty = (
                    1.0 / (
                        min_dist + self.robot_collision_epsilon
                    )
                    - 1.0 / (
                        self.robot_safe_distance
                        + self.robot_collision_epsilon
                    )
                )

                self.near_robot_penalty += penalty


        # -----------------------------------------------------
        # Actual robot-to-robot collisions
        # -----------------------------------------------------

        for i in range(self.num_of_bots):

            for j in range(i + 1, self.num_of_bots):

                distance = np.linalg.norm(
                    positions[i] - positions[j]
                )

                if distance <= robot_collision_distance:

                    self.robot_collision_penalty += 1.0

      

        reward -= 10.0 * self.collision_penalty
        # reward -= 5.0 * self.robot_collision_penalty
        reward -= 2.0 * self.near_obstacle_penalty


        # New inter-robot collision penalties
        reward -= (
            self.robot_collision_weight
            * self.robot_collision_penalty
        )

        reward -= (
            self.robot_proximity_weight
            * self.near_robot_penalty
        )


        # add reward for commiting to one side
    
        return reward
    
    def reset(self, seed = None, options = None):

        super().reset(seed=seed)
        self.robots = []
        self.current_step = 0
        self.prev_error = 0.0
        self.best_convergence_error = np.inf
        self.divergence_counter = 0

        self.obstacles = []
        self.obstacle_spawned = False
        

        for i in range(self.num_of_bots):
            # robot = base.Robot(i, (np.random.uniform(10, self.WIDTH - 100),   # random x within (10, 100)
            #                        np.random.uniform(10, self.HEIGHT - 100)))   # random y within bounds
            # robot = base.Robot(i, (  self.np_random.uniform(400, 1100),   # random x within (10, 100)
            #                          self.np_random.uniform(200, 900)))   # random y within bounds
            robot = base.Robot(i, (  self.np_random.uniform(100, 1100),   # random x within (10, 100)
                                                 self.np_random.uniform(50, 1050)))   # random y within bounds
            # robot = base.Robot(i, (np.random.uniform(900, 950),   # random x within (10, 100)
            #                        np.random.uniform(600, 650)))   # random y within bounds
            robot.neighbor_indexs = np.where(self.A[i] == 1)[0].tolist()  # Get indices of neighbors from adjacency matrix
            # print(f"Robot {i} neighbors: {robot.neighbor_indexs}")
            self.robots.append(robot)

        self.formation_anchor = self.robots[0].state[[0, 2]]

        self.desired_states = np.array([
            [
                self.formation_anchor[0] + offset[0],
                self.FORMATION_VELOCITY[0],
                self.formation_anchor[1] + offset[1],
                self.FORMATION_VELOCITY[1]
            ]
            for offset in self.FORMATION_OFFSET
        ])

        self.gamma_history.clear()
        self.formation_error_history.clear()
        self.tracking_error_history.clear()
        self.control_effort_history.clear()
        
        # self.target = np.array([random.uniform(100, self.WIDTH - 100), random.uniform(100, self.HEIGHT - 100)]) 
        self.target = np.array([1040, 640]) 

        self.stable_steps = 0
        self.formation_stable_steps = 0

        self.formation_error = 999.0
        self.tracking_error = None
        self.control_effort = 0.0

        self.last_action = np.zeros(
            self.action_space.shape,
            dtype=np.float32
        )

        self.obstacle_spawn_count = 0
        self.last_obstacle_spawn_step = -999999
        self.obstacles_radius = 40

        self.nearest_robot_dist.fill(
            self.robot_sensing_radius
        )

        self.nearest_obstacle_dist.fill(
            self.sensing_radius
        )

        self.prev_obs_dist.fill(np.inf)

        # DEBUG
        self.episode_count += 1

        self.dodge_started[:] = False
        self.dodge_start_dist[:] = np.nan

        self.prev_lateral_offset.fill(np.nan)

        # self.prev_obs_dist[:] = np.inf
        self.applied_controls.fill(0.0)

        obs = self._get_observation()
        info = {}


        return obs, info

    def _get_observation(self):
    
        
        obs = np.zeros(
            (self.max_robots, self.robot_feature_dim),
            dtype=np.float32
        )

        for i in range(self.num_of_bots):
            if self.desired_states is None:
                continue
            own_state = self.robots[i].state
            own_error = own_state - self.desired_states[i]

            own_pos = own_state[[0, 2]]
            own_vel = own_state[[1, 3]]

            # -------------------------
            # sensing initialization
            # -------------------------

            rel_obs = np.array([0.0, 0.0])
            dist_obs = self.sensing_radius

            rel_robot = np.array([0.0, 0.0])
            rel_robot_vel = np.array([0.0, 0.0])

            dist_robot = self.robot_sensing_radius

            # -------------------------
            # nearest robot sensing
            # -------------------------

            for j in range(self.num_of_bots):

                if j == i:
                    continue

                other_state = self.robots[j].state
                other_pos = self.robots[j].state[[0, 2]]
                other_vel = other_state[[1, 3]]
                d = np.linalg.norm(other_pos - own_pos)

                if d < dist_robot:
                    dist_robot = d
                    rel_robot = other_pos - own_pos
                    rel_robot_vel = other_vel - own_vel
            
            # -------------------------
            # nearest obstacle sensing
            # -------------------------

            if len(self.obstacles) > 0:

                obstacle_array = np.asarray(
                    self.obstacles,
                    dtype=float
                )

                distances = np.linalg.norm(
                    obstacle_array - own_pos,
                    axis=1
                )

                nearest_idx = np.argmin(distances)
                nearest_dist = distances[nearest_idx]

                if nearest_dist <= self.sensing_radius:

                    nearest_obstacle = obstacle_array[nearest_idx]

                    rel_obs = nearest_obstacle - own_pos
                    dist_obs = nearest_dist

            self.nearest_robot_dist[i] = dist_robot
            self.nearest_obstacle_dist[i] = dist_obs

            x_normalize = 100.0
            y_normalize = 50.0

            obs[i] = np.array([
            own_error[0] / x_normalize,  # x position error
            own_error[1] / y_normalize,   # x velocity error
            own_error[2] / x_normalize,  # y position error
            own_error[3] / y_normalize,    # y velocity error

            rel_obs[0] / self.sensing_radius,
            rel_obs[1] / self.sensing_radius,
            dist_obs / self.sensing_radius,

            rel_robot[0] / self.robot_sensing_radius,
            rel_robot[1] / self.robot_sensing_radius,
            dist_robot / self.robot_sensing_radius,

            # NEW: Nearest robot motion information
            rel_robot_vel[0] / y_normalize,
            rel_robot_vel[1] / y_normalize
            ], dtype=np.float32)

        return obs
    
    def render(self, camera_x=0.0, camera_y=0.0):
        for r in self.robots:
            r.draw(self.screen, camera_x, camera_y)

        pygame.display.flip()
    def close(self):
        pygame.quit()

    def spawn_test_wall(self):

        travel_dir = (
            self.FORMATION_VELOCITY.astype(float)
            / np.linalg.norm(self.FORMATION_VELOCITY)
        )

        # -----------------------------
        # RANDOM WALL PARAMETERS
        # -----------------------------

        half_length = np.random.uniform(60.0, 180.0)

        angle_offset_deg = np.random.uniform(-35.0, 35.0)
        angle_offset = np.deg2rad(angle_offset_deg)

        num_points = np.random.randint(7, 16)

        # -----------------------------
        # BASE WALL DIRECTION
        # perpendicular to travel
        # -----------------------------

        base_wall_dir = np.array([
            -travel_dir[1],
            travel_dir[0]
        ])

        # -----------------------------
        # ROTATE WALL
        # -----------------------------

        c = np.cos(angle_offset)
        s = np.sin(angle_offset)

        R = np.array([
            [c, -s],
            [s,  c]
        ])

        wall_dir = R @ base_wall_dir

        self.current_wall_dir = wall_dir.copy()
        self.current_wall_angle = angle_offset_deg
        self.current_wall_half_length = half_length

        # -----------------------------
        # PLACE WALL AHEAD
        # -----------------------------

        wall_center = (
            self.formation_anchor
            + self.OBSTACLE_SPAWN_DISTANCE * travel_dir
        )

        # remove previous wall
        self.obstacles = []

        for offset in np.linspace(
            -half_length,
            half_length,
            num_points
        ):
            point = wall_center + offset * wall_dir
            self.obstacles.append(point)

        self.obstacle_spawn_count += 1
        self.last_obstacle_spawn_step = self.current_step

    def spawn_fixed_obstacle(self):

        travel_dir = (
            self.FORMATION_VELOCITY.astype(float)
            / np.linalg.norm(self.FORMATION_VELOCITY)
        )

        obstacle_center = (
            self.formation_anchor
            + self.fixed_obstacle_offset * travel_dir
        )

        self.obstacles = [
            obstacle_center
        ]

        self.obstacles_radius = self.fixed_obstacle_radius

        self.obstacle_spawn_count += 1
        self.last_obstacle_spawn_step = self.current_step
        self.prev_lateral_offset.fill(np.nan)

    def set_gains(self, g1, g2):

        self.fixed_g1 = float(g1)
        self.fixed_g2 = float(g2)

        self.Gamma_1 = np.array([
            [-self.fixed_g1, -self.fixed_g2, 0.0, 0.0],
            [0.0, 0.0, -self.fixed_g1, -self.fixed_g2]
        ])

        self.Gamma = np.kron(
            np.eye(self.num_of_bots),
            self.Gamma_1
        )

