import numpy as np
import torch as th

from stable_baselines3 import SAC
from env_5bots import FormationEnv
from custom_sac_policy import PerTokenSACPolicy
from transformer_extractor_2 import RobotTransformerExtractor

env = FormationEnv(
    screen=None,
    fixed_gains=(0.96896386, 0.95509970),
    enable_obstacles=True,
    learn_gains=False,
    num_robots=5
)

policy_kwargs = dict(
    features_extractor_class=RobotTransformerExtractor,

    features_extractor_kwargs=dict(
        features_dim=64,
        d_model=64,
        nhead=4,
        num_layers=2,
        num_active_robots=env.num_of_bots
    ),

    net_arch=[128, 128],
    share_features_extractor=False
)

model = SAC(
    PerTokenSACPolicy,
    env,
    policy_kwargs=policy_kwargs,
    use_sde=False,
    verbose=1
)

obs, info = env.reset(seed=42)

action1, _ = model.predict(
    obs,
    deterministic=True
)

# Change only robot 0's observation
modified_obs = obs.copy()
modified_obs[0] += 1.0

action2, _ = model.predict(
    modified_obs,
    deterministic=True
)

action1 = action1.reshape(env.num_of_bots, 2)
action2 = action2.reshape(env.num_of_bots, 2)

print("\nOriginal actions:")
print(action1)

print("\nModified actions:")
print(action2)

print("\nAction differences:")
print(np.abs(action2 - action1))

print(
    "\nOther robots unchanged:",
    np.allclose(action1[1:], action2[1:])
)

print(
    "Robot 0 changed:",
    not np.allclose(action1[0], action2[0])
)

print("\n========== CRITIC CHECK ==========")

print(
    "Actor extractor:",
    type(model.actor.features_extractor).__name__
)

print(
    "Critic extractor:",
    type(model.critic.features_extractor).__name__
)

print(
    "Shared extractor:",
    model.actor.features_extractor
    is model.critic.features_extractor
)

obs_tensor, _ = model.policy.obs_to_tensor(obs)

with th.no_grad():

    actions_tensor = model.actor(
        obs_tensor,
        deterministic=True
    )

    q1, q2 = model.critic(
        obs_tensor,
        actions_tensor
    )

print("Observation shape:", obs_tensor.shape)
print("Joint action shape:", actions_tensor.shape)
print("Q1 shape:", q1.shape)
print("Q2 shape:", q2.shape)

print("Q1:", q1)
print("Q2:", q2)

print("\n========== TRAINING SMOKE TEST ==========")

# Save actor parameters before training
actor_before = {
    name: param.detach().clone()
    for name, param in model.actor.named_parameters()
}

# Save critic parameters before training
critic_before = {
    name: param.detach().clone()
    for name, param in model.critic.named_parameters()
}

# Short training test
model.learn(total_timesteps=1000)

# Check actor parameter changes
actor_changed = any(
    not th.equal(actor_before[name], param.detach())
    for name, param in model.actor.named_parameters()
)

# Check critic parameter changes
critic_changed = any(
    not th.equal(critic_before[name], param.detach())
    for name, param in model.critic.named_parameters()
)

print("Actor parameters updated:", actor_changed)
print("Critic parameters updated:", critic_changed)

print("Training updates:", model._n_updates)
print("Training smoke test completed.")
env.close()