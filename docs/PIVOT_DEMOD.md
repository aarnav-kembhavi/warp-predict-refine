# PIVOT_DEMOD.md: albedo/shading pivot, Gate A (created 2026-11-20 from the plan in the human's message)

Idea: the model's output O (linear colour) is mostly A * S with A = (1 - metallic) * basecolor known exactly from the
G-buffer. If most seed variance and flicker live in the low-frequency shading S_low, S_low alone could be stabilised
temporally while A and the unfiltered residual stay exact.

Gate A decides whether this is worth pursuing. Rules: existing runs only, no new diffusion, no thresholds, masks or
filters changed after seeing results, hard stop 3 days, no push, `main` untouched. The full preregistered protocol and
the data actually available is in `docs/SESSION_LOG.md` ("Gate A PREREGISTRATION").

Pass rule: (1) median over frames at least 50% of BOTH seed variance and flicker lies in low-frequency S; (2) the M3
method dominates colour TAA on fidelity vs flicker on at least 2 of 3 trajectories with R unfiltered. Both must pass.
If either fails, Gate A fails: negative result in CLAIMS.md and stop.
