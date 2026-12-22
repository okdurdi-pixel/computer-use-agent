# Architecture decision records

## ADR-001: Simulated environment, real agent core

**Status:** accepted. **Context:** driving a real browser in tests is slow,
flaky and unsafe to demo. **Decision:** implement grounding, policy,
recovery and trajectory for real; make the page a deterministic fixture with
the same observation shape as an accessibility tree. **Consequences:** no
claim of browser automation; failure modes that matter (stale ids, disabled
controls, lazy content) are reproduced deterministically.

## ADR-002: Grounding returns ranked candidates with reasons

**Status:** accepted. **Context:** "click checkout" is ambiguous in ways a
single element id hides. **Decision:** score every visible element, return
the ranked list with per-factor reasons, and flag ambiguity when the top two
are within a margin. **Consequences:** the agent can refuse to guess; logs
explain every click.

## ADR-003: Destructive actions confirm; sensitive typing denies

**Status:** accepted. **Context:** confirmation fatigue makes users approve
anything, and credential entry by an agent is never necessary. **Decision:**
two tiers -- destructive/irreversible clicks require confirmation (default
refuse), typing into password/payment fields is denied unconditionally.
**Consequences:** some legitimate flows need the user to type secrets
themselves; that is intentional.

## ADR-004: Policy is a separate, testable layer

**Status:** accepted. **Context:** safety rules buried in prompts are not
enforceable. **Decision:** schema validation and policy are pure functions
over (action, element, domain, step), unit-tested independently of the loop.
**Consequences:** an LLM planner cannot talk its way past policy; it can only
propose actions.

## ADR-005: Replay for regression testing

**Status:** accepted. **Context:** agent failures are hard to reproduce when
the planner is stochastic. **Decision:** record full trajectories and replay
actions against a fresh fixture, diffing per-step outcomes.
**Consequences:** environment/agent regressions are caught deterministically;
planner quality still needs its own evaluation.
