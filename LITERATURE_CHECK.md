# Literature check (August 2026) that motivated this repo

Two targeted searches were run before writing any code.

## 1. Broad survey: generalizations of Lyapunov theory

Covered vector/matrix-valued Lyapunov functions and path-complete/multiple-Lyapunov
theory for switched systems (Ahmadi, Jungers, Parrilo & Roozbehani, SIAM J. Control
Optim. 2014 and 2025 follow-ups), control contraction metrics including Finsler
extensions (Manchester & Slotine, IEEE TAC 2017; arXiv 1803.01034), switched
contraction metrics (arXiv 2512.16338), metriplectic/GENERIC dissipation learning
(Gruber et al., ICLR 2025; N-GINNs, arXiv 2605.09058), and classical
vector-Lyapunov/small-gain ISS theory for networks (Dashkovskiy, Rüffer & Wirth,
~2007–2010).

**Verdict:** a "unify contraction + switching + metriplectic dissipation with formal
certification" framing does **not** hold up as a new theoretical contribution — every
pairwise combination already exists published, by name authors active in the field.
Stacking them is integration, not new mathematics. This framing was **rejected**.

## 2. Narrow follow-up: certified ISS for heterogeneous, learned-dynamics, switching swarms

Checked specifically (2025–2026 literature) for: heterogeneous agents + each agent's
dynamics itself a trained NN + switching/time-varying topology + formal (SOS/BaB/CROWN)
certification, all four together.

Closest hits: "Neural Cooperative Reach-While-Avoid Certificates for Interconnected
Systems" (arXiv 2601.20324) — uses formal NN verifiers and state-dependent topology,
but dynamics are NN-fitted physical models in homogeneous-per-scenario setups, not
heterogeneous black-box learned dynamics. "Neural Vector Lyapunov–Razumikhin
Certificates for Delayed Interconnected Systems" (arXiv 2604.00774) — vector-Lyapunov
+ neural sISS certificates, but homogeneous agents, fixed topology, known dynamics
(only the certificate is neural), grid+Lipschitz verification rather than SOS/BaB/CROWN.

**Verdict:** no paper combines all four elements. Assessed as a real, small,
unoccupied gap — plausibly unexplored (two separate toolchains that haven't been
glued together) rather than blocked by a hard mathematical barrier. This is what
this repo actually builds and honestly tests, including where the resulting
certificate turns out to be very conservative and where it isn't.
