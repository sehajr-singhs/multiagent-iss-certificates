# Formally-Certified ISS Small-Gain Stability for Heterogeneous Swarms with Learned Dynamics

A small, honestly-scoped research prototype, not a finished paper. It targets a gap
identified by a literature check (Aug 2026): no published work formally certifies
Input-to-State Stability (ISS) for a multi-agent swarm where **each agent's dynamics
is a trained neural network** (not a known analytic model), agents are
**heterogeneous**, and the interaction topology **switches** over time — combining
vector-Lyapunov small-gain theory (Dashkovskiy–Rüffer–Wirth), control-theoretic
Lyapunov-equation structure, and from-scratch formal neural-network verification
(interval bound propagation + branch-and-bound).

## What's actually here

- **4 heterogeneous agents**, each a damped nonlinear oscillator
  (`ṗ=v, v̇=-c·v-k·p-b·p³`) with different `(c,k,b)`.
- Each agent's **closed-loop controller is a trained MLP**, not the analytic law —
  the law is only the data source. Verification runs against the actual trained
  network, including its fitting error.
- A **from-scratch interval bound propagation + branch-and-bound verifier**
  (`iss_swarm.py`) formally proves a local exponential ISS decay rate `λᵢ` for each
  agent's trained network, over a bounded domain, with no sampling.
- A **closed-form Lyapunov candidate** `V=p11·p²+2·p12·p·v+p22·v²+(b/2)·p⁴` derived to
  give *exact* cancellation for the analytic system (verified symbolically, see
  `solve_lyapunov_P` docstring). A naive diagonal candidate (`a·p²+v²`) **provably
  fails** for this system class — this was found and fixed during development, not
  assumed away.
- A **small-gain matrix assembled via Young's inequality**, generalized to
  asymmetric/non-reciprocal coupling (`small_gain_check_general`). For symmetric
  switching topologies, the gain matrix is entrywise monotone in active edges, so
  **one verification pass on the complete graph certifies every possible switching
  sequence** — no dwell-time argument required.

## Honest results

**Local verification** (per-agent, IBP + branch-and-bound against the trained
network): `λ = [0.6445, 0.5449, 0.6240, 0.1875]`. Took ~8.8 hours of branch-and-bound
on CPU — verification near the equilibrium requires an interval-arithmetic slack
tolerance (`tol=1e-5`) because bilinear-term interval bounds are structurally loose
at points where the certified inequality is tight (see `verify_lambda` docstring);
this is standard for interval methods, not a hidden violation (confirmed by residual
shrinking from ~1e-6 to ~1e-12 as box size shrinks from 1e-3 to 1e-6).

**Symmetric (consensus-style) coupling is far more forgiving than the certificate
assumes.** The certified threshold is `κ*≈0.0095`, but the real system never
diverged even at **800× that threshold**, with weaker agents, or in either
direction. This traces to a real structural fact, not a tuning artifact:
`κ·(pⱼ−pᵢ)` coupling is close to a graph-Laplacian force — it redistributes state
between agents rather than injecting energy, so it's inherently difficult to
destabilize this way. The certificate is *correct* here, just very conservative.

**Non-reciprocal coupling is a different story.** Motivated by the non-reciprocal
phase-transition literature (Fruchart, Hanai, Littlewood & Vitelli, *Nature* 592,
2021), a directed-ring coupling where each agent is pulled toward the next but not
pulled back (`κ_back=0`) shows a sharp, real instability: **bounded at
`κ_fwd=2.0`, all 5 seeds diverge to state magnitude >10⁶ at `κ_fwd=5.0`.** No
per-agent (isolated) stability test would ever reveal this — each agent alone is
individually, provably stable. The generalized certificate (`small_gain_check_general`,
verified in code to reproduce this exact number) predicts safety only below
`κ_fwd*≈0.0286` — **conservative by ~70–170×, but sound: it never falsely certifies
past the real cliff.** This is the actual payoff case for the whole exercise.

## What this is not

- Not a tight/near-optimal small-gain condition — both the symmetric and
  asymmetric cases show real conservatism (up to ~170×). Tightening this (e.g. via
  SOS-optimized `P` instead of the closed-form linearization-based one) is the
  natural next step.
- Not a delay-based analysis. The "asymmetric/delayed coupling" extension explored
  here only covers non-reciprocal *gain* asymmetry, not communication delay
  (which needs Lyapunov–Krasovskii machinery, not built here).
- Not evaluated beyond N=4 agents, 2D per-agent state, or this coupling family.
- Not submitted or claimed as beating any specific prior work — see
  `LITERATURE_CHECK.md` for what was and wasn't found in the (Aug 2026) search
  that motivated this.

## Files

| file | purpose |
|---|---|
| `iss_swarm.py` | agent dynamics, NN training, IBP+BaB verifier, symmetric/switching small-gain check, closed-loop simulator |
| `stress_test.py` | pushes symmetric coupling far past the certified threshold (reuses trained models, no re-verification) |
| `asymmetric_test.py` | non-reciprocal/directed-ring coupling stress test that finds the real instability |
| `results.json` | full numeric results from the 8.8h verification + simulation run |

## Run

```bash
pip install -r requirements.txt
python iss_swarm.py          # full pipeline: train, formally verify (slow, ~9h), simulate
python stress_test.py        # symmetric coupling stress sweep (fast, reuses trained models)
python asymmetric_test.py    # non-reciprocal coupling stress test (fast)
```

## License

MIT — see `LICENSE`.
