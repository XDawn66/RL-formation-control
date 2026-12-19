import torch as th
import torch.nn as nn

from stable_baselines3.sac.policies import (
    SACPolicy,
    Actor,
    LOG_STD_MIN,
    LOG_STD_MAX,
)

from stable_baselines3.common.preprocessing import get_action_dim

from stable_baselines3.common.torch_layers import FlattenExtractor


class DecentralizedActor(Actor):
    """
    Decentralized SAC actor with shared parameters.

    Each robot independently maps its local observation
    to two obstacle avoidance actions:

    local_obs_i -> [avoid_x_i, avoid_y_i]

    Formation gains are fixed during execution.
    """

    def __init__(
        self,
        *args,
        num_active_robots=5,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        if self.use_sde:
            raise NotImplementedError(
                "PerTokenActor currently assumes use_sde=False."
            )

        self.num_active_robots = num_active_robots

        # --------------------------------------------------
        # Dimensions
        # --------------------------------------------------

        action_dim = get_action_dim(self.action_space)

        self.local_action_dim = 2

        expected_action_dim = (
            self.local_action_dim * self.num_active_robots
        )

        assert action_dim == expected_action_dim, (
            f"Action dimension mismatch: "
            f"environment has {action_dim}, "
            f"but PerTokenActor expects {expected_action_dim}"
        )

        del self.latent_pi
        del self.mu
        del self.log_std


        # --------------------------------------------------
        # LOCAL branch
        #
        # SAME head is applied to every robot token
        #
        # token_i -> [avoid_x_i, avoid_y_i]
        # --------------------------------------------------

        # local model per robot
        self.local_action_dim = 2
        self.local_obs_dim = self.observation_space.shape[-1]

        self.local_encoder = nn.Sequential(
            nn.Linear(self.local_obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.local_mu = nn.Linear(64, self.local_action_dim)
        self.local_log_std = nn.Linear(64, self.local_action_dim)

    def get_action_dist_params(self, obs):

        # Select active robot observations
        # [B, max_robots, 10] -> [B, N, 10]

        local_obs = obs[
            :,
            :self.num_active_robots,
            :
        ]

        # Shared local encoder
        # [B, N, 10] -> [B, N, 64]

        local_features = self.local_encoder(local_obs)

        # [B, N, 64] -> [B, N, 2]

        mean_actions = self.local_mu(local_features)
        log_std = self.local_log_std(local_features)

        # Flatten for SB3
        # [B, N, 2] -> [B, 2*N]

        batch_size = obs.shape[0]

        mean_actions = mean_actions.reshape(batch_size, -1)
        log_std = log_std.reshape(batch_size, -1)

        log_std = th.clamp(
            log_std,
            LOG_STD_MIN,
            LOG_STD_MAX
        )

        return mean_actions, log_std, {}


class PerTokenSACPolicy(SACPolicy):
    """
    Standard SACPolicy except that the actor is replaced
    with PerTokenActor.
    """

    def make_actor(
        self,
        features_extractor=None
    ):

        local_extractor = FlattenExtractor(
            self.observation_space
        )

        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs,
            local_extractor
        )

        num_active_robots = (
            self.features_extractor_kwargs[
                "num_active_robots"
            ]
        )

        return DecentralizedActor(
            **actor_kwargs,
            num_active_robots=num_active_robots
        ).to(self.device)