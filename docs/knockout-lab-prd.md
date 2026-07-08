# Knockout Lab — Product Requirements Document

| | |
|---|---|
| **Product** | Knockout Lab (working title) |
| **Doc owner** | Product (Senior PM) |
| **Status** | Draft v0.5 (technical stack aligned: ProtoMotions + Genesis, imitation) |
| **Last updated** | June 2026 |


---

## 1. Vision & one-liner

**Knockout Lab is a fighter-training management game where you coach a cartoon fighter whose moves are *genuinely learned* through reinforcement learning — not scripted animation — then send them to fight autonomously against the world.**

The player is a coach, not a button-masher. They shape a fighter's body, stats, skills, and style; the fighter then fights on its own, and the quality of those autonomous fights is the direct, visible payoff of the player's strategic choices.

### Why this can win
- **A real moat.** Behaviors emerge from physics-based RL — our own MJCF humanoid trained in Genesis via ProtoMotions (imitation of reference clips; AMP/ASE/MaskedMimic) — not hand-authored animation. Fights look and feel different from every other mobile fighter because no two builds move the same way. This is hard to copy and is the core marketing hook.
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

> **⚠ Stale — flagged by `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §11.** This section (and §10, §12, §13 below) still describes the retired Mixamo-aligned MJCF rig and cites a "Training Pipeline Spec" document that does not exist anywhere in `knockout-lab-v2` — a dangling reference left over from the prior project, not carried forward by the SOMA-stack restart. The current, accurate pipeline description is `CLAUDE.md` §"Project" (ProtoMotions + Genesis + the `soma23` rig + BONES-SEED, no retargeting stage) plus `README.md`. Rewriting this PRD's technical sections for the SOMA stack is a product/planning decision outside this audit's scope — flagged here, not fixed, per `CLAUDE.md` rule 4.

*The offline training pipeline (ProtoMotions + Genesis) is specified in the Training Pipeline Spec.*

The system has four layers, with no ML running on device:

| Layer | What happens | Technology |
|---|---|---|
| **Offline training** | Motion imitation: `Mimic` tracks reference clips (stand, walk); `ASE` builds a frozen latent skill space over ~12–18 combat clips; `MaskedMimic` distills a build/stat-conditioned composition policy | **ProtoMotions** (PPO/AMP/ASE/MaskedMimic) on **Genesis**; our own Mixamo-aligned MJCF rig |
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

> **⚠ Stale — see the flag at §8.** "Mixamo-aligned ~21-DOF MJCF rig" below is the retired rig; the current rig is `soma23` (23-body, 66-DOF, ships inside the vendored ProtoMotions checkout — see the `soma23` deep-dive doc). The "Training Pipeline Spec" reference is dangling (does not exist in this repo).

*Training pipeline phases, gates, and stop conditions: the Training Pipeline Spec.*

### 10.1 MVP (prove the core fantasy & retention)

**Product**
- **One** player fighter (single-fighter model only — stable hidden).
- **One** fixed body morphology — Mixamo-aligned ~21-DOF MJCF rig; no height/weight variation yet (see pipeline spec §2.1).
- Stat conditioning with grow-into-cap (**Model B:** offline-trained policy, in-game training increments persistent stat vector). Pipeline dims locked before Phase 4: footwork, balance, speed, stamina (maps to game-facing Str/Sta/Agi).
- A small, **universal-leaning** skill set; knows-vs-equips with a modest cap.
- Style bias via **ASE latent unlock + task reward** (not hand-tuned reward weighting).
- **Campaign** + basic **asynchronous ranked** ladder.
- Server-sim + kinematic playback (ONNX export → Godot WebSocket); meta-health instrumentation from day one.

**Training pipeline (ProtoMotions + Genesis)** — each phase blocked by spec §5 gates; migration gated on Phase 0:

| Phase | Deliverable |
|---|---|
| **0 — Spike** | Import MJCF, one trivial clip, `Mimic` on Genesis, ONNX export + render. Fail → don't migrate. |
| **1 — Foundation** | Rig port (body maps, `control_info`, contacts); retarget pipeline; faithful eval + visual gate. No skill training. |
| **2 — Stand** | `Mimic` idle tracking from perturbed init. |
| **3 — Walk** | Velocity-conditioned locomotion; steering/path components; no hand-built gait reward. |
| **4 — Combat** | ASE latent skill space on ~12–18 clips (combat archetypes + hit-reaction clips, spec §2.6.1) + `MaskedMimic` composition. **Stat conditioning designed and randomized from first Phase 4 run** — cannot be retrofitted. |

Combat in MVP ⇒ stat conditioning and hit-reaction clips are in MVP, not deferrable (spec §8).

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
1. Hand-tuned reward weight tuning (abandoned — imitation is the objective; spec §7).
2. Newton training backend (beta; watch only — IsaacLab is fallback).
3. AMASS-scale or AMASS-derived imitation data (commercial hard block).
4. Stat conditioning as a post-MVP afterthought (Phase 4 first-class requirement).
5. True online learning / per-user policy fine-tuning (not viable at F2P mobile scale).
6. Sim-to-real.

---

## 12. Risks & mitigations

> **⚠ Stale — see the flag at §8.** The "Motion data / licensing" and "Custom rig / retargeting friction" rows below describe the retired Mixamo pipeline (Adobe Mixamo terms, AMASS contamination). The current licensing risk is **BONES-SEED's** commercial-use eligibility gate (Academic User or Qualifying Startup under $1M revenue, else a paid license — see `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §5 for the full, current terms and the still-open business decision on which tier this project qualifies for); note the license's **§6 carve-out explicitly permits training RL control policies** (as opposed to generative/dataset-reproducing models) on the corpus once that tier question is resolved — good news the prior framing didn't capture (audit §5). Combat-content coverage is thin and now precisely quantified, not just flagged: the published dataset card shows a dedicated "Martial Arts" category of only **20 motions out of 142,220 (~0.014%)** (audit §6, BONES-SEED deep-dive doc §4). The "Genesis↔ProtoMotions integration immaturity" row below is confirmed and reinforced — Genesis is a **community-contributed** simulator implementation (`protomotions/simulator/genesis/`) badged **`Genesis-untested`** upstream, a stronger maturity gap than "Experimental" alone implies (audit §4). The "Training Pipeline Spec" reference is dangling.

| Risk | Severity | Mitigation |
|---|---|---|
| **Phase 4 ASE impractical on single GPU** | Critical | Pre-declare cloud-GPU budget + trigger; descope combat if unaffordable (spec §6) |
| **Stat conditioning retrofit** (progression silently fails) | Critical | Lock stat dims before Phase 4; randomize stats per episode over full range; validate differentiation (spec §2.6) |
| **Motion data / licensing** (Mixamo RL use, AMASS contamination) | High | Own MJCF rig + commercial-clean clips; confirm Mixamo terms with Adobe before Phase 3; F3 retarget gate; no SMPL/AMASS in shipped model (spec §4.2, §4.7) |
| **Genesis↔ProtoMotions integration immaturity** | High | Phase 0 spike (S0a/S0b); IsaacLab config fallback if both backends fail (spec §4.4, §6) |
| **Custom rig / retargeting friction** | Medium | Mixamo-aligned skeleton reduces topology mismatch; F1–F5 foundation gates before skill training (spec §4.3) |
| **ProtoMotions framework ramp** | Medium | Budget config/ramp time; carry gate-ladder methodology from prior campaign (spec §4.5) |
| **Metagame collapse** (one build dominates) | Critical | Intransitive design, league self-play, hard constraints, meta-health KPI as live tripwire |
| **Onboarding overwhelm** drives casual churn | High | Single-fighter start; progressive disclosure; first watched fight ≤ 3 min |
| **"Genuinely RL" reads as gimmick** if fights aren't legibly different | Medium | Ensure builds produce *visibly* distinct motion; lean into cartoon aesthetic to make differences readable |
| **Disclosure mis-pacing** (stable revealed too early/late) | Medium | Tune via cohort metrics; gate on engagement signals not calendar time |
| **Respec feels like wasted investment** | Medium | Knows-vs-equips permanent pool; synergy telegraphing; muscle-memory retraining |

---

## 13. Open questions / decisions needed

> **⚠ Stale — see the flag at §8.** Open question 8 below ("Mixamo license confirmation") is retired; the live equivalent open decision is **which BONES-SEED commercial-use tier this project/company qualifies under** (Academic / Qualifying Startup under $1M revenue / needs a paid license) — see `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §5. This is a business decision, not resolvable by this audit. The "Training Pipeline Spec" reference is dangling.

*Engineering decisions are tracked in the Training Pipeline Spec (§8). The following are product-level decisions.*

### Partially resolved (recommendation made, needs final sign-off)
1. **Skill library mechanism** — Recommendation: ASE latent space on ~12–18 curated clips + `MaskedMimic` composition (replaces DIAYN + naive self-play). Final sign-off before Phase 4.
2. **Self-play topology (meta health)** — Recommendation: naive self-play for MVP ranked; league / population-based self-play for V1.
3. **Style bias implementation** — Recommendation: ASE latent unlock + task reward (not standalone reward weighting).

### Still open
4. **Universal : specialist skill ratio** — set initial split for MVP.
5. **Skill pool cap (K) and loadout slots (N)** — game-facing values and progression curve.
6. **Disclosure trigger** for the stable — which engagement signal unlocks it.
7. **Cloud-GPU budget** for Phase 4 — amount + trigger signal (spec §8).
8. **Mixamo license confirmation** — terms cover RL training use before Phase 3 clip ingestion (spec §8).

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