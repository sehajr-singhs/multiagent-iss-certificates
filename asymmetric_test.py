"""
Stress test: does NON-RECIPROCAL (directed/asymmetric) coupling destabilize
this swarm where symmetric consensus coupling could not? Symmetric coupling
(kappa*(p_j-p_i) with kappa shared) is close to a graph-Laplacian force,
which is structurally energy-redistributing rather than energy-injecting --
consistent with why 800x the certified threshold still didn't break it
(iss_swarm.py results). Non-reciprocal interactions are well documented in
the physics literature (Fruchart, Hanai, Littlewood & Vitelli, "Non-reciprocal
phase transitions", Nature 592, 2021) as capable of destabilizing systems
that are stable under any symmetric/reciprocal coupling of the same strength.

Directed-ring test: agent i is pulled toward agent (i+1) mod N with gain
kappa_fwd, but agent (i+1) is pulled toward agent i with only kappa_back
(possibly 0) -- Newton's third law is violated, breaking the Laplacian
structure. Reuses the SAME trained per-agent models (deterministic seed) as
iss_swarm.py's already-completed 8.8h formal verification -- the per-agent
lambda_i certificates depend only on each agent's own (uncoupled) dynamics,
not on the coupling law, so nothing needs to be re-verified to run this.
"""
import numpy as np
import torch
from iss_swarm import AGENT_PARAMS, train_agent, DOMAIN


def simulate_directed(models, K, T=40.0, dt=0.01, ic=None, seed=0):
    """K[i,j] = coupling gain FROM agent j ONTO agent i (can be asymmetric).
    Fixed (non-switching) topology -- this test isolates the effect of
    asymmetry itself, not switching."""
    rng = np.random.RandomState(seed)
    n = len(models)
    if ic is None:
        p = (rng.rand(n) * 2 - 1) * DOMAIN
        v = (rng.rand(n) * 2 - 1) * DOMAIN
    else:
        p, v = ic
    p, v = p.copy(), v.copy()
    steps = int(T / dt)
    max_p, max_v = 0.0, 0.0

    with torch.no_grad():
        for step in range(steps):
            vdot = np.zeros(n)
            for i in range(n):
                x = torch.tensor([[p[i], v[i]]], dtype=torch.float32)
                nn_out = models[i](x).item()
                coupling = sum(K[i, j] * (p[j] - p[i]) for j in range(n) if K[i, j] != 0)
                vdot[i] = nn_out + coupling
            pdot = v.copy()
            p = p + dt * pdot
            v = v + dt * vdot
            max_p = max(max_p, np.max(np.abs(p)))
            max_v = max(max_v, np.max(np.abs(v)))
            if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)) or max_p > 1e6:
                return dict(diverged=True, max_p=max_p, max_v=max_v,
                            final_energy=np.inf, blowup_step=step)
    return dict(diverged=False, max_p=max_p, max_v=max_v,
                final_energy=float(np.sum(p ** 2 + v ** 2)), blowup_step=None)


def ring_gain_matrix(n, kappa_fwd, kappa_back):
    K = np.zeros((n, n))
    for i in range(n):
        j_fwd = (i + 1) % n
        j_back = (i - 1) % n
        K[i, j_fwd] = kappa_fwd
        K[i, j_back] = kappa_back
    return K


def main():
    print("Retraining the same 4 agent models (deterministic seed)...")
    models = []
    for i, params in enumerate(AGENT_PARAMS):
        model, mse = train_agent(params, n_samples=10000, epochs=3000, lr=1e-3)
        models.append(model)
        print(f"  agent {i}: fit MSE={mse:.5f}")

    print("\n--- Symmetric reference (kappa_fwd == kappa_back), should match iss_swarm.py ---")
    for kappa in [0.01, 0.1, 0.5]:
        K = ring_gain_matrix(4, kappa, kappa)
        divs = sum(simulate_directed(models, K, seed=s)["diverged"] for s in range(5))
        print(f"  symmetric ring kappa={kappa}: {divs}/5 diverged")

    print("\n--- Fully non-reciprocal ring (kappa_back = 0, one-directional 'chase') ---")
    for kappa_fwd in [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
        K = ring_gain_matrix(4, kappa_fwd, 0.0)
        results = [simulate_directed(models, K, seed=s) for s in range(5)]
        divs = sum(r["diverged"] for r in results)
        max_ps = [r["max_p"] for r in results]
        print(f"  kappa_fwd={kappa_fwd:6.2f}, kappa_back=0: {divs}/5 diverged, "
              f"max|p| range [{min(max_ps):.2f}, {max(max_ps):.2f}]")

    print("\n--- Strongly asymmetric ring (kappa_fwd >> kappa_back, both nonzero) ---")
    for kappa_fwd, kappa_back in [(1.0, 0.01), (5.0, 0.05), (20.0, 0.1), (50.0, 0.2)]:
        K = ring_gain_matrix(4, kappa_fwd, kappa_back)
        results = [simulate_directed(models, K, seed=s) for s in range(5)]
        divs = sum(r["diverged"] for r in results)
        max_ps = [r["max_p"] for r in results]
        print(f"  kappa_fwd={kappa_fwd:6.2f}, kappa_back={kappa_back:.2f}: {divs}/5 diverged, "
              f"max|p| range [{min(max_ps):.2f}, {max(max_ps):.2f}]")


if __name__ == "__main__":
    main()
