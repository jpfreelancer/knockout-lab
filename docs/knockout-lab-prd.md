# Knockout Lab — Product Requirements Document

| | |
|---|---|
| **Product** | Knockout Lab (working title) |
| **Doc owner** | Product (Senior PM) |
| **Status** | Draft v0.6 (technical stack aligned: ProtoMotions + Genesis + SOMA/BONES-SEED, imitation) |
| **Last updated** | 2026-07-08 |


---

## 1. Vision & one-liner

**Knockout Lab is a fighter-training management game where you coach a cartoon fighter whose moves are *genuinely learned* through reinforcement learning — not scripted animation — then send them to fight autonomously against the world.**

The player is a coach, not a button-masher. They shape a fighter's body, stats, skills, and style; the fighter then fights on its own, and the quality of those autonomous fights is the direct, visible payoff of the player's strategic choices.

### Why this can win
- **A real moat.** Behaviors emerge from physics-based RL — a full-body MJCF humanoid (the `soma23` rig) trained in Genesis via ProtoMotions (imitation of reference clips; AMP/ASE/MaskedMimic) — not hand-authored animation. Fights look and feel different from every other mobile fighter because no two builds move the same way. This is hard to copy and is the core marketing hook.
- **A coaching fantasy that fits mobile.** Autonomous (auto-battler) combat means deep strategy without twitch input — sessions are short, asynchronous, and commute-friendly.
- **Built-in content engine.** Self-play generates opponents; new builds generate new fights. Content scales without hand-animating every move.

---

## 2. Problem & opportunity

Mobile fighting/auto-battler players want **strategic depth and a fighter they're attached to**, but existing titles deliver either scripted, repetitive combat (no emergent surprise) or twitch-input fighting games (poor fit for mobile sessions). There is white space for a game where *the strategy is the build, the payoff is watching genuinely-learned behavior play out*, and the session is short and stress-free.

---

## 3. Target audience

| Persona | Who | What they want | Retention driver |
|---|---|---|---|
| **The Coach (primary, volume)** | Casual/mid-core, 1–3 short sessions/day | One fighter to nurture, low cognitive load, emotional payoff | Attachment + visible progression |
| **The Optimizer (secondary, depth & spend)** | Competitive, theory-crafters | Build mastery, counter-picking, ladder climbing | Meta depth + ranked status |

The product must onboard The Coach without friction **and** retain The Optimizer with depth. The ownership model in §7.5 is designed specifically to serve both with one funnel.

---

## 4. Goals & success metrics

**North Star:** *% of new players who train and field a fighter across ≥3 distinct sessions in their first 7 days* — the proxy for "the coaching loop took hold."

| Metric | Target (V1) | Why it matters |
|---|---|---|
| D1 retention | ≥ 40% | Onboarding clarity |
| D7 retention | ≥ 18% | Loop stickiness |
| D30 retention | ≥ 8% | Long-tail / meta depth |
| Time to first watched fight | ≤ 3 min from install | Hook speed |
| First build decision | within session 1 | Agency established early |
| Avg session length | 8–12 min | Mobile fit |
| **Meta-health (game-specific)** | No single (stat-archetype × top skills) cluster > 25–30% of ranked win-share; ≥ 6 viable archetypes at top ranks | **Early-warning for metagame collapse — our #1 design risk** |
| ARPDAU | Secondary to retention | F2P, retention-led not spend-led |

The meta-health metric is non-standard and intentional: it is the operational definition of "the variety we promised is real."

---

## 5. Design pillars (non-negotiable)

1. **Genuinely learned, not scripted.** Behavior comes from RL. We never fake it with canned animation. This is the moat and the soul of the product.
2. **The build is the identity.** Body + stats + skills + style make each fighter distinct *and force tradeoffs* — nobody is good at everything.
3. **Variety is engineered, not hoped for.** We design counterplay structure and constraints so the meta cannot collapse to one build. (See §7.7.)
4. **Attachment first, depth later.** New players bond with one fighter before any complexity is revealed.

---

## 6. Core loops

- **Session loop (minutes):** Check fighter → make a coaching decision (train a stat, learn/equip a skill, adjust style) → field fighter in a fight (campaign / tournament / ranked) → watch the autonomous result → adjust.
- **Progression loop (days):** Grow a fighter toward its potential cap; expand its skill pool; climb ranked.
- **Meta loop (weeks):** Acquire/develop additional specialist fighters; counter the evolving meta; chase seasonal/tournament goals.

---

## 7. Feature requirements

### 7.1 Fighters & morphology identity
- Each fighter has a **fixed morphological identity**: height and weight, chosen at fighter selection and **not trainable**. These define limb length / reach, mass, and balance characteristics.
- Rationale: morphology changes body geometry and inertia — far harder for the policy to handle as a *changing* variable than scalar stats. Fixing it per fighter bounds the training problem and gives each fighter a distinct *physical* identity (rangy vs. stocky).
- Morphology produces **reach** (a spatial/positioning dimension) and naturally yields **weight classes** for matchmaking and tournament structure.
- *(Morphology variation is a post-MVP layer — see §10.3.)*

### 7.2 Base stats — "grow into a cap"
- Three stats: **Strength, Stamina, Agility.**
- Each fighter has a **fixed total potential ceiling**; they start below it and the player **trains to fill it**, choosing the distribution.
- Different fighters have different *potential shapes* (e.g., high strength ceiling, low agility ceiling).
- Stats map to physics: Strength → power/torque; Stamina → energy budget; Agility → control responsiveness.
- **Respec is allowed but deliberate** (cost/cooldown), keeping the "no one maxes everything" tradeoff intact.

### 7.3 Skill system
- **Frozen skill library + build-conditioned composition.** Low-level motor skills are pre-trained and frozen; a single generalist policy composes them, conditioned on the fighter's body + stats + style. Skill *quality emerges* from the build rather than being a separate stat gate.
- **Skills re-express, they don't break.** A power skill on an agile build becomes a faster, lighter version rather than failing. Hard mismatches only occur for intrinsically build-dependent skills.
- **Two skill categories, surfaced to the player:**
  - *Universal* — perform acceptably on any build.
  - *Specialist* — shine only on a matching build; lose value on a mismatch (intended strategic cost).
- **"Knows" vs "Equips":**
  - Trained skills enter a **permanent pool** (never lost), capped at **K total** per fighter (lifetime capacity).
  - Each match equips **N skills** (the mastery cap = loadout slots).
  - A build change never deletes training — it changes which pooled skills are worth equipping.
- **Respec friction handling:** pre-commit synergy warnings; cheaper "muscle-memory" retraining for related skills; framed thematically as a fighter adapting to a new physique.

### 7.4 Fighting style (coaching input)
- Player-set style bias (e.g., aggressive / defensive / counter) feeds the composition policy via reward weighting. This is the primary lightweight expression knob between matches.

### 7.5 Ownership model — Hybrid via progressive disclosure
- **All players begin with a single fighter** (low friction, strong attachment, clean onboarding).
- A **small stable** of additional fighters unlocks gradually for invested players (counter-pick depth, comp variety) with bounded maintenance cost.
- **Guardrails:**
  - The main fighter must remain permanently relevant — the stable is *complementary* (specialists for modes/matchups), never a power-upgrade path that obsoletes the main.
  - Fighters differentiate **horizontally (by role/style), not vertically (by power tier).** No power-creep gacha.
  - Disclosure pacing is a tuning problem: too early overwhelms casuals; too late plateaus the engaged. (See §12 risk.)

### 7.6 Game modes
| Mode | Purpose | Notes |
|---|---|---|
| **Campaign** | Onboarding & teaching the design space | Player tastes archetypes via guided builds; teaches the universal/specialist taxonomy; AI self-play opponents as curated content; low stakes |
| **Tournament** | Mid-stakes recurring competition | **Rule modifiers** (weight class, banned skill types, stat caps) create demand for different builds — the lever that makes the build system *matter* |
| **Ranked PvP** | Competitive endgame | Asynchronous "ghost" matches (your configured fighter vs. theirs, fought autonomously); the pressure-test for meta health |

### 7.7 Variety & balance system
Variety will **not** emerge for free; pure win-maximizing self-play converges. We engineer it via:
- **Intransitive (rock-paper-scissors) counterplay** so no global-optimal build exists.
- **Population-based / league self-play** to maintain a spread of viable specialists.
- **Hard tradeoff constraints** (stat ceiling, skill cap, morphology) that make "do everything" impossible.
- Continuous monitoring against the **meta-health metric** (§4).

---

## 8. Technical architecture — summary

*The offline training pipeline (ProtoMotions + Genesis) is specified in `CLAUDE.md` and `README.md`; the SOMA-stack motion-supply front end is validated by `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`. A dedicated training-pipeline-phasing spec has not yet been (re)written for the SOMA stack — see the phase table in §10.1 for the current best available breakdown.*

The system has four layers, with no ML running on device:

| Layer | What happens | Technology |
|---|---|---|
| **Offline training** | Motion imitation: `Mimic` tracks reference clips (stand, walk); `ASE` builds a frozen latent skill space over curated combat clips; `MaskedMimic` distills a build/stat-conditioned composition policy | **ProtoMotions** (PPO/AMP/ASE/MaskedMimic) on **Genesis**; the `soma23` rig (23-body, 66-DOF humanoid — ships inside the vendored ProtoMotions checkout, not authored in this repo) |
| **Motion supply** | BONES-SEED mocap clips are topology-matched to `soma23` by construction (both are the SOMA skeleton), so there is no retargeting stage — clips are subselected (77→23 bodies) and coordinate-converted (y-up→z-up) into a ProtoMotions `MotionLib` | ProtoMotions' own `convert_soma23_to_proto.py` |
| **Fight resolution** | Headless server steps both fighters' exported **ONNX** policies in a physics sim, faster than real-time → fight trajectory | Game server; physics sim + ONNX inference |
| **Trajectory delivery** | Fight result withheld until final frame; stored for replay and sharing | Server → client stream |
| **Client playback** | Kinematic rig replay, cinematic camera, skip/2×/replay/share controls | Godot mobile client |

**Key economic property:** Because all fighters share one conditioned policy, adding a new fighter costs config + art, not training compute. Server cost scales with fights-per-second, not concurrent viewers — an order-of-magnitude advantage over live-streaming.

---

## 9. Monetization (F2P, retention-led)

- **Horizontal, not pay-to-win.** Revenue from cosmetics, fighter personalization, training accelerators, additional roster slots, and seasonal passes.
- New fighters are acquired as *roles/styles*, never as raw power tiers.
- Respec tokens / accelerators are convenience, not gates.
- Rationale: stated goal is **maximum retention across the broadest audience**, not maximum ARPU. Power-creep monetization would churn the casual majority we onboard.

---

## 10. Scope & phasing

*Training pipeline phases, gates, and stop conditions: `CLAUDE.md`, `.claude/rules/training-execution-protocols.md` (pre-run gate ladder), and `docs/eval-gates-catalog.md` (eval-gate library). No dedicated phase-by-phase pipeline spec exists yet for the SOMA stack — the table below is the current best available breakdown and should be promoted to its own spec once the SOMA-stack spike (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`) reaches a GO verdict.*

### 10.1 MVP (prove the core fantasy & retention)

**Product**
- **One** player fighter (single-fighter model only — stable hidden).
- **One** fixed body morphology — the `soma23` rig (23-body, 66-DOF humanoid); no height/weight variation yet.
- Stat conditioning with grow-into-cap (**Model B:** offline-trained policy, in-game training increments persistent stat vector). Pipeline dims locked before Phase 4: footwork, balance, speed, stamina (maps to game-facing Str/Sta/Agi).
- A small, **universal-leaning** skill set; knows-vs-equips with a modest cap.
- Style bias via **ASE latent unlock + task reward** (not hand-tuned reward weighting).
- **Campaign** + basic **asynchronous ranked** ladder.
- Server-sim + kinematic playback (ONNX export → Godot WebSocket); meta-health instrumentation from day one.

**Training pipeline (ProtoMotions + Genesis)** — each phase blocked by the pre-run gate ladder (`.claude/rules/training-execution-protocols.md`); migration gated on Phase 0:

| Phase | Deliverable |
|---|---|
| **0 — Spike** | Genesis kinematic replay of a BONES-SEED clip on `soma23`, `Mimic` tracking, ONNX export + render. Fail → don't proceed (tracked live by the SOMA-stack spike's gate ladder). |
| **1 — Foundation** | Rig port (body maps, `control_info`, contacts) from the shipped `soma23` MJCF — no retargeting stage needed (BONES-SEED shares topology with `soma23` by construction); clip ingestion via `convert_soma23_to_proto.py`; faithful eval + visual gate. No skill training. |
| **2 — Stand** | `Mimic` idle tracking from perturbed init. |
| **3 — Walk** | Velocity-conditioned locomotion; steering/path components; no hand-built gait reward. |
| **4 — Combat** | ASE latent skill space on curated combat archetype + hit-reaction clips (target ~12–18) + `MaskedMimic` composition. **Combat clip sourcing is an open risk, not assumed solved:** BONES-SEED's public "Martial Arts" category has only ~20 motions out of 142,220 total (see §12), so curation across adjacent categories, a paid expanded-corpus license, or a Kimodo-SOMA-SEED generative supplement may be needed. **Stat conditioning designed and randomized from first Phase 4 run** — cannot be retrofitted. |

Combat in MVP ⇒ stat conditioning and hit-reaction clips are in MVP, not deferrable.

### 10.2 V1 (depth)
- Specialist skills + full universal/specialist taxonomy.
- Progressive-disclosure **stable** (hybrid ownership).
- **Tournaments** with rule modifiers.
- **League / population-based self-play** for meta health.
- Expanded ASE clip library and latent skill coverage beyond MVP set.

### 10.3 Post-launch (expansion)
- **Height/weight morphology variation** + weight classes (training curriculum + rig scaling).
- Seasonal live-ops, expanded skill library, social/clan features.

---

## 11. Out of scope (MVP)

### 11.1 Product
1. Real-time player input during fights (auto-battler by design).
2. On-device inference.
3. Roster/collection systems.
4. Morphology variation (height/weight).
5. PvP guild/clan systems.

### 11.2 Training pipeline
1. Hand-tuned reward weight tuning (abandoned — imitation is the objective; see `CLAUDE.md` §"Technical non-negotiables").
2. Newton training backend (beta; watch only — IsaacLab is fallback).
3. AMASS-scale or AMASS-derived imitation data (commercial hard block).
4. Stat conditioning as a post-MVP afterthought (Phase 4 first-class requirement).
5. True online learning / per-user policy fine-tuning (not viable at F2P mobile scale).
6. Sim-to-real.

---

## 12. Risks & mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Phase 4 ASE impractical on single GPU** | Critical | Pre-declare cloud-GPU budget + trigger; descope combat if unaffordable |
| **Stat conditioning retrofit** (progression silently fails) | Critical | Lock stat dims before Phase 4; randomize stats per episode over full range; validate differentiation |
| **BONES-SEED commercial-use eligibility** | High | The license permits commercial use only for an Academic User or a Qualifying Startup under $1M annual revenue — otherwise a paid license is required. Confirm which tier this project/company qualifies under before any BONES-SEED-derived asset ships in a commercial build (open business decision, see §13). The license's §6 carve-out explicitly permits training RL control policies (as opposed to generative/dataset-reproducing models) on the corpus once that tier is resolved. No SMPL/AMASS in the shipped model. |
| **Combat-clip coverage is thin** | High | BONES-SEED's public "Martial Arts" category has only ~20 motions out of 142,220 (~0.014%); some additional combat-adjacent content may exist under "Other"/"Sport". Curate across adjacent categories, evaluate a paid expanded-corpus license, or evaluate Kimodo-SOMA-SEED as a generative supplement before committing to the Phase 4 clip count. |
| **Genesis↔ProtoMotions integration immaturity** | High | Genesis is a community-contributed ProtoMotions backend, upstream-badged `Genesis-untested` (vs. versioned `IsaacLab`/`IsaacGym` badges) — a real maturity gap, not just "experimental." Validate via the SOMA-stack spike's gate ladder directly on Genesis; IsaacLab is the fallback if Genesis proves unworkable. |
| **DOF-count / training-cost jump** | Medium | `soma23` is 66 actuated DOF (3-per-joint), a higher-dimensional control problem than a hand-authored low-DOF rig would be. Size `num_envs`/batch accordingly and budget more wall-clock/compute per training phase than a lower-DOF rig would need. |
| **ProtoMotions framework ramp** | Medium | Budget config/ramp time; carry the gate-ladder methodology from the prior campaign (`.claude/rules/training-execution-protocols.md`) |
| **Metagame collapse** (one build dominates) | Critical | Intransitive design, league self-play, hard constraints, meta-health KPI as live tripwire |
| **Onboarding overwhelm** drives casual churn | High | Single-fighter start; progressive disclosure; first watched fight ≤ 3 min |
| **"Genuinely RL" reads as gimmick** if fights aren't legibly different | Medium | Ensure builds produce *visibly* distinct motion; lean into cartoon aesthetic to make differences readable |
| **Disclosure mis-pacing** (stable revealed too early/late) | Medium | Tune via cohort metrics; gate on engagement signals not calendar time |
| **Respec feels like wasted investment** | Medium | Knows-vs-equips permanent pool; synergy telegraphing; muscle-memory retraining |

---

## 13. Open questions / decisions needed

*Engineering decisions are tracked in `CLAUDE.md` and the relevant docs under `docs/superpowers/specs/`. The following are product-level decisions.*

### Partially resolved (recommendation made, needs final sign-off)
1. **Skill library mechanism** — Recommendation: ASE latent space on ~12–18 curated clips + `MaskedMimic` composition (replaces DIAYN + naive self-play). Final sign-off before Phase 4.
2. **Self-play topology (meta health)** — Recommendation: naive self-play for MVP ranked; league / population-based self-play for V1.
3. **Style bias implementation** — Recommendation: ASE latent unlock + task reward (not standalone reward weighting).

### Still open
4. **Universal : specialist skill ratio** — set initial split for MVP.
5. **Skill pool cap (K) and loadout slots (N)** — game-facing values and progression curve.
6. **Disclosure trigger** for the stable — which engagement signal unlocks it.
7. **Cloud-GPU budget** for Phase 4 — amount + trigger signal.
8. **BONES-SEED commercial-use tier confirmation** — which tier (Academic User / Qualifying Startup under $1M revenue / needs a paid license) this project/company qualifies under, before any BONES-SEED-derived clip ships in a commercial build (see §12 risk). A business decision, not resolvable from the codebase.

---

## 14. Glossary

- **Auto-battler:** A game mode where combat is resolved autonomously by the fighters' AI — the player sets up the build and coaching, but does not give real-time input during the fight.
- **Build:** The combination of a fighter's morphology, stat allocation, equipped skills, and style bias that defines how they fight.
- **Build-conditioned policy:** One AI controller that reads a fighter's stats and adapts its behavior, rather than a separate AI per fighter.
- **Composition policy:** The high-level AI brain that sequences skills from the frozen library, conditioned on the fighter's build and coaching style.
- **Fight trajectory:** A compact time-series of joint motion and game events produced by the server sim — the artifact the client plays back.
- **Frozen skill library:** The pre-trained, locked set of motor primitives that all fighters draw from. Never retrained once built.
- **Kinematic playback:** The client replays motion computed on the server; no simulation or ML on device.
- **League training:** A self-play system that maintains a diverse pool of historical and specialist opponents to prevent one dominant strategy from emerging.
- **Mastery cap:** The hard limit on how many skills a fighter can equip per fight (N slots), enforcing specialization.
- **Metagame collapse:** The competitive meta narrowing to one dominant build, erasing intended variety.
- **Motor primitive:** A single learned movement behavior (punch type, kick, dodge) in the skill library.
- **Potential ceiling:** The fixed maximum total stat points a fighter can ever reach, with a unique shape per fighter (e.g. high strength cap, low agility cap).
- **Presented-as-live:** A pre-computed fight played back so the result is revealed only at the end — the emotional tension of live viewing with the economics of pre-computation.
- **Skill mask:** Which skills from the library are equipped for a given fight — the in-fight expression of the mastery cap.