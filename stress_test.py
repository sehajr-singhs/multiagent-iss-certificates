"""
Follow-up to iss_swarm.py: reuses the SAME trained models (deterministic seed,
same training order -> identical networks, cheap to reproduce vs. the 8.8h
verification step) and pushes coupling strength kappa far beyond the
certified threshold kappa*=0.00954, to find whether/where the "each agent is
locally stable in isolation, so the swarm must be fine" naive assumption
actually breaks -- the real payoff test for why the small-gain certificate
is needed at all.
"""
import numpy as np
from iss_swarm import (AGENT_PARAMS, train_agent, simulate_swarm)

print("Retraining the same 4 agent models (deterministic seed)...")
models = []
for i, params in enumerate(AGENT_PARAMS):
    model, mse = train_agent(params, n_samples=10000, epochs=3000, lr=1e-3)
    models.append(model)
    print(f"  agent {i}: fit MSE={mse:.5f}")

kappa_star = 0.00954
multiples = [4, 10, 20, 30, 50, 80, 120, 200, 400, 800]

print(f"\nkappa* (certified threshold) = {kappa_star}")
print("Sweeping coupling strength far beyond the certified threshold...\n")
for m in multiples:
    kappa = m * kappa_star
    diverged_count = 0
    max_ps = []
    for seed in range(5):
        r = simulate_swarm(models, kappa, seed=seed)
        max_ps.append(r["max_p"])
        if r["diverged"]:
            diverged_count += 1
    print(f"  kappa = {kappa:.4f} ({m}x kappa*): {diverged_count}/5 diverged, "
          f"max|p| range [{min(max_ps):.2f}, {max(max_ps):.2f}]")
