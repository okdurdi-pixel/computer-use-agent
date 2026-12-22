# Pilotbox architecture

Pilotbox is the core of a computer-use agent, running against a *simulated*
page environment. The planner (what to do next) and the environment (what
the page looks like) are the two seams where production systems plug in an
LLM and a real browser; everything between them is implemented and tested
here.

## Loop

```
observe -> ground instruction -> schema-validate action -> policy check
        -> (confirm if destructive) -> execute -> record trajectory step
        -> recover from stale elements by re-grounding
```

| Module | Responsibility |
| --- | --- |
| `pilotbox/environment.py` | Observation model (element list with roles/labels/bboxes, page version) and a deterministic simulated shop: navigation, cart state, lazy reveal on scroll, re-renders that invalidate element ids. |
| `pilotbox/grounding.py` | Instruction parsing (verb, target phrase, quoted payload) and candidate ranking by label overlap, verb/role compatibility, role hints and element state; ambiguity detection. |
| `pilotbox/policy.py` | Action schema validation and policy: domain allow/deny, destructive-action confirmation, sensitive-field typing ban, step budget. |
| `pilotbox/agent.py` | The loop: grounding confidence gate, policy gating, confirmation callback, stale-element recovery, loop detection, trajectory recording, deterministic replay. |

## Key behaviours

- **No confident match, no action.** Ambiguous or low-score grounding fails
  the step with the candidate list attached, instead of guessing.
- **Policy before execution, always.** Every action is schema-validated and
  policy-checked; destructive actions need an explicit confirmation callback
  (default: refuse), and typing into password/payment fields is denied
  outright, even with confirmation.
- **Stale-element recovery.** Page re-renders rename element ids. A stale
  failure triggers re-observation and re-grounding by label, bounded by
  `max_recovery_attempts`, with policy re-checked on the retry.
- **Loop detection and step budget** bound runaway agents.
- **Trajectory + replay.** Every step records instruction, observation
  fingerprint, grounded element, policy decision and result. Replay executes
  recorded actions against a fresh environment and diffs outcomes, catching
  regressions deterministically.

## What is simulated

Pages are deterministic fixtures; no browser is driven, no network is used,
and the demo planner is a scripted instruction list standing in for an LLM.
These substitutions are labelled in code and docs. A production adapter
would supply observations from a real browser accessibility tree and actions
through its input APIs, behind the same interfaces.
