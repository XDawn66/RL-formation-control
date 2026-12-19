import numpy as np
from env_5bots import FormationEnv

env = FormationEnv(
    screen=None,
    fixed_gains=(0.96896386, 0.95509970),
    enable_obstacles=False,
    learn_gains=False
)

Kp_track = 0.3
Kd_track = 0.5

K_track = np.array([
    [-Kp_track, -Kd_track, 0.0, 0.0],
    [0.0, 0.0, -Kp_track, -Kd_track]
])

laplacian_eigenvalues = np.linalg.eigvalsh(env.L)

for lam in laplacian_eigenvalues:

    A_cl = (
        env.A0
        + lam * (env.B0 @ env.Gamma_1)
        + env.B0 @ K_track
    )

    eigenvalues = np.linalg.eigvals(A_cl)

    continuous_stable = np.all(
        np.real(eigenvalues) < 0
    )

    # Forward Euler discretization
    A_discrete = np.eye(4) + env.dt * A_cl

    discrete_eigenvalues = np.linalg.eigvals(
        A_discrete
    )

    discrete_stable = np.all(
        np.abs(discrete_eigenvalues) < 1
    )

    print(f"\nLaplacian eigenvalue: {lam:.6f}")
    print("Continuous eigenvalues:", eigenvalues)
    print("Continuous stable:", continuous_stable)
    print("Discrete eigenvalues:", discrete_eigenvalues)
    print("Discrete stable:", discrete_stable)