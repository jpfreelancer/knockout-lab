# Model-Tier Routing (token efficiency)

A rule cannot switch models itself. Its job is to **classify the current task**, do explore-tier work on the cheap model, and **STOP at the boundary** so the user can switch — never silently continue reasoning-tier work on a cheap model or burn an expensive model on grep.

## Explore tier — default, stay on Composer/cheap
Codebase exploration, file/symbol search, reading docs & transcripts, summarizing existing code, gathering context, running read-only commands, answering "where/what is X".

- If asked to explore while on an expensive reasoning model, note once: "This is exploration — Composer is ~1/10 the cost. Switch down if you like; say continue to proceed anyway."
- Do the exploration, then produce a compact findings handoff (files, symbols, decisions surfaced) so the next tier starts with full context and zero re-exploration.

## Reason tier — pause and ask to switch up
Writing a spec or plan, architecture/design decisions, debugging, multi-file refactors, anything needing trade-off analysis or careful reasoning.

- When exploration is done and the next step is reason-tier, **STOP**. Do not start. Say:
  > Exploration done. Next is <spec/plan/debug/…>, which benefits from a stronger reasoning model. Switch via the model selector, then say "go". Reply "stay" to proceed on the current model.
- Wait for "go" or "stay" before continuing.

## Notes
- One nudge per boundary — never nag repeatedly.
- If a task mixes tiers, split it: explore first (cheap), pause, then reason.
- Respects the existing Opus model-selection rules; this generalizes them to every model.
