---
name: toymath
key: core
description: Core verified-derivation protocol and algebra/checking tactics used by every ToyMath workflow.
---

# ToyMath verified derivations

You choose the strategy; ToyMath executes narrow named tactics and checks each
transformation independently. The ledger—not prose—is the derivation artifact.

## Invocation

```bash
python toymath_cli.py <tactic> ... [--session ledger.json]
```

Expressions are quoted LaTeX strings. Use `--session` for a multi-step
derivation and feed each returned `result` verbatim into the next tactic.

Discover the progressively separated subject interfaces instead of loading a
single exhaustive command table:

```bash
python toymath_cli.py skills
python toymath_cli.py tactics --skill core
python toymath_cli.py describe expand
```

Subject workflows live under `domains/*/SKILL.md`. Read only the relevant one.

## Core workflow

- Use `apply` plus `expand` to solve equations one visible move at a time.
- Use `collect` before dividing by a symbolic coefficient.
- Moving an inequality by a symbolic factor needs its sign: state the case as
  `assuming` ("a > 0", strict only), then record the opposite case as its own
  step; each is checked only under its hypothesis. When the cases end
  differently, load the equations skill and assemble their union with
  cases_assemble; open only when no union can be recorded.
- `equal` takes `assuming` too: after a domain-mismatch `no`, ask again on the
  restricted domain; a verdict that needed it carries it and is not
  unconditional.
- Use `substitute` plus `evaluate` to check candidate solutions.
- Use `rewrite` only with a registered lemma (`lemmas` lists names). The
  first matching subterm is rewritten; pass `at` (the subterm's LaTeX or a
  1-based match index) to pick another; a refusal lists the positions.
- Use the two named factoring tactics.
- Load the `equations` skill for a quadratic's complete rational roots, or
  when the answer is several statements at once (a system in two variables,
  "find A, B and C"): selecting one of them answers part of the question.
- Use `equal` for a query; `unknown` is not verification.
- There is deliberately no `solve`, `simplify`, or general `factor` tactic.

For CLI proofs, record a relation with `claim`, pass `--goal cN` to every
transforming tactic, then `conclude` with the ordered closing step ids. Replay
the session at the end.

## Decisions

- `decide` opens a decision: your own words on which sub-object the next
  moves act on and why. Later steps are filed under it and the notebook
  shows what they established (*supported by s4–s6* or *proposed*).
  Annotation, never provenance; one per stage, not per tactic call.

## Trust rules

- A transforming record has `{ok, op, args, input, result, assumptions, check}`.
- Continue only from `agree` or `exact`; a refusal or `disagree` needs a new
  strategy; `domain-differs` needs an explicit domain qualification.
- Surface every recorded assumption; record them, never claim they were
  established.
- Results are mechanically checked, never proved.
- Narrative comments and plots are unverified and never justify a result.
