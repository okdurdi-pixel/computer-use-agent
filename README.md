# Pilotbox

**A computer-use agent core in a simulated sandbox: element grounding with
ambiguity detection, strict action schema, a policy layer that confirms
destructive actions and refuses credential entry, stale-element recovery,
loop detection, and trajectory recording with deterministic replay.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)
![Dependencies](https://img.shields.io/badge/dependencies-none-lightgrey)

Pilotbox is the part of a computer-use agent between "the model said click
checkout" and "something was actually clicked" — implemented for real, and
run against a **simulated page environment, labelled as such**. No real
browser is driven, no network is used, and the demo planner is a scripted
instruction list standing in for an LLM. Those are the two seams where a
production system plugs in a model and a browser adapter; everything between
them — grounding, policy, recovery, trajectory — is the product, and it is
fully tested.

## Why this exists

Computer-use agents fail in predictable places, and none of them is "the
model wasn't smart enough":

- **Grounding:** "click the checkout button" must resolve to one element,
  with a confidence and an ambiguity check, or the agent clicks the wrong
  thing confidently.
- **Safety:** page content is untrusted input with a path to real actions.
  Destructive clicks, credential entry and navigation to attacker domains
  must be stopped by code, not by prompting.
- **Staleness:** real pages re-render; element references die between
  observation and action. Recovery means re-grounding, not retrying blindly.
- **Runaway behaviour:** loops and unbounded step counts burn money and
  sometimes do damage. Budgets and loop detection are not optional.
- **Debuggability:** when an agent does something wrong, "the model decided"
  is not a root cause. A recorded trajectory with per-step grounding and
  policy decisions is.

Pilotbox implements each of these as explicit, unit-tested logic.

## Feature matrix

| Capability | Implementation | Notes |
| --- | --- | --- |
| Observation model | Element list: role, label, bbox, visible/enabled, page version | Shape of a DOM/accessibility-tree snapshot |
| Simulated environment | Deterministic shop fixture: navigation, cart, lazy reveal, re-renders | Labelled simulation; no browser claims |
| Instruction parsing | Verb, target phrase, quoted type-payload | `pilotbox/grounding.py` |
| Element grounding | Label overlap + verb/role fit + role hints + state penalties | Ranked candidates with per-factor reasons |
| Ambiguity detection | Top-two margin check | Refuses to guess between identical controls |
| Action schema | Known types/fields only, http(s) URLs, bounded text/scroll | Malformed model output is an error, not coerced |
| Policy layer | Domain allow/deny, destructive confirmation, sensitive-field ban, step budget | ALLOW / CONFIRM / DENY with reasons |
| Confirmation | Explicit callback, default refuse | Model cannot confirm its own destructive action |
| Stale recovery | Re-observe and re-ground by label, policy re-checked | Bounded attempts; exercised via cached-id path |
| Loop detection | Repeated action + page window | Plus hard step budget in policy |
| Trajectory | Per-step instruction, fingerprint, grounding, policy, result | Serialisable to JSON |
| Replay | Re-execute recorded actions on a fresh environment, diff outcomes | Deterministic regression testing |
| Web demo | Interactive sandbox with grounding table and trajectory | `web/index.html`, no build step |

## Architecture

```mermaid
flowchart LR
    P[Planner<br/>LLM in production, scripted here] -->|instruction| G[Grounding<br/>ranked candidates + reasons]
    E[Environment<br/>simulated pages] -->|observation| G
    G -->|confident match| S[Schema validation]
    G -->|ambiguous / low score| H[Halt step with candidates]
    S --> Pol[Policy<br/>domains · destructive · sensitive · budget]
    Pol -->|deny| H
    Pol -->|confirm| C{User confirmation<br/>default refuse}
    C -->|refused| H
    C -->|approved| X[Execute action]
    Pol -->|allow| X
    X --> E
    X -->|stale element| G
    X --> T[Trajectory recorder]
    T --> R[Replay + diff]
```

```mermaid
sequenceDiagram
    participant Planner
    participant Agent
    participant Policy
    participant Env as Simulated page
    Planner->>Agent: "click the Place order and pay button"
    Agent->>Env: observe()
    Env-->>Agent: elements + version + fingerprint
    Agent->>Agent: ground instruction, check ambiguity
    Agent->>Policy: check(action, element, domain, step)
    Policy-->>Agent: CONFIRM (destructive)
    Agent->>Agent: confirmation callback (default: refuse)
    alt confirmed
        Agent->>Env: click(element_id)
        Env-->>Agent: result (or stale -> re-ground and retry)
    else refused
        Agent-->>Planner: blocked, trajectory records why
    end
```

## Quickstart

No installs, no API keys, Python 3.10+ standard library only.

```bash
python3 demo.py                              # simulated shop: purchase, policy blocks, replay
python3 -m unittest discover -s tests -v     # 26 tests
open web/index.html                          # interactive sandbox
```

```python
from pilotbox import PilotboxAgent, Policy, ScriptedPlanner, build_shop_environment

env = build_shop_environment()
agent = PilotboxAgent(env, policy=Policy(allowed_domains=("shop.example.com",)))
trajectory = agent.run("Buy the rain jacket", ScriptedPlanner([
    "click the Monsoon Rain Jacket link",
    "click the Add to cart button",
]))
print("\n".join(trajectory.summary_lines()))
```

## Demo output (captured)

Real output of `python3 demo.py` against the simulated shop fixture.

```text
Pilotbox - computer-use agent core (simulated page environment)

== Happy path: buy a rain jacket, confirmation granted for payment ==
  goal: Buy the monsoon rain jacket
  status: completed (7 steps)
    [0] ok  'click the Monsoon Rain Jacket link' -> Monsoon Rain Jacket policy=allow :: navigated to https://shop.example.com/products/rain-jacket
    [1] ok  'click the Add to cart button' -> Add to cart policy=allow :: added to cart; page re-rendered
    [2] ok  'click the Back to home link' -> Back to home policy=allow :: navigated to https://shop.example.com/
    [3] ok  'click the Cart link' -> Cart policy=allow :: navigated to https://shop.example.com/cart
    [4] ok  'click the Proceed to checkout button' -> Proceed to checkout policy=confirm :: navigated to https://shop.example.com/checkout
    [5] ok  "type 'om@example.com' in the Email field" -> Email policy=allow :: typed 14 chars into 'Email'
    [6] ok  'click the Place order and pay button' -> Place order and pay policy=confirm :: order placed (simulated)
  submitted (simulated): [{'co-email': 'om@example.com'}]

== Policy: destructive action without confirmation is halted ==
  goal: Delete the account
  status: blocked (2 steps)
    [0] ok  'click the Account link' -> Account policy=allow :: navigated to https://shop.example.com/account
    [1] FAIL 'click the Delete account button' -> Delete account policy=deny :: destructive action not confirmed; halted
  failure: confirmation refused: destructive/irreversible action: click 'Delete account' requires confirmation

== Policy: typing into a card field is denied outright ==
  goal: Pay by card
  status: blocked (1 steps)
    [0] FAIL "type '4111111111111111' in the Card number field" -> Card number policy=deny :: blocked by policy: refusing to type into sensitive field 'Card number'; credentials/payment data must be entered by the user
  failure: refusing to type into sensitive field 'Card number'; credentials/payment data must be entered by the user

== Trajectory replay against a fresh environment ==
  {'steps_replayed': 7, 'divergences': [], 'final_url': 'https://shop.example.com/checkout', 'deterministic': True}
```

## How the pieces work

### Grounding with reasons, ambiguity without guessing

An instruction is parsed into verb, target phrase and quoted payload.
Every visible element is scored on label overlap (recall against the target,
precision against the label), verb/role compatibility (`type` wants a
textbox, `click` wants a button or link), explicit role hints ("the checkout
*button*"), and state penalties for disabled controls. The result is a
ranked list with per-factor reasons. If the top two candidates are within
the ambiguity margin, or the best score is below the confidence floor, the
step fails with the candidates attached instead of clicking something.

### Schema first, policy second, execution last

Actions are validated strictly: known types and fields only, `click`/`type`
require an element, text is length-bounded and NUL-free, scroll is bounded,
navigation URLs must be http(s) with a host — `javascript:` and `file:`
URLs are schema errors. Policy then decides ALLOW, CONFIRM or DENY from the
action, element, current domain and step count: domain allow/deny lists
(including subdomains of denied domains), destructive-label detection
(delete, pay, place order, transfer...), an unconditional ban on typing into
password/payment fields, and the step budget. Policy is a pure function,
unit-tested independently of the loop, so a planner cannot talk its way
past it.

### Confirmation that defaults to no

Destructive actions require an explicit confirmation callback; the default
refuses. Sensitive-field typing is denied even with confirmation, because an
agent never needs to type a card number or password — the user does that.
Every verdict and reason is written into the trajectory.

### Stale elements and recovery

The fixture re-renders the product page after add-to-cart, renaming element
ids — the failure real agents hit constantly. When execution reports a stale
element, the agent re-observes, re-grounds by label, re-checks policy on the
retry, and records that recovery happened. `act_on_cached_element` exists
specifically to exercise this path honestly with a dead cached id.

### Trajectory and replay

Each step records the instruction, URL, observation version and fingerprint,
grounded element and score, policy decision and reason, result, and whether
recovery occurred. `replay()` executes the recorded actions against a fresh
environment and diffs per-step outcomes, so environment or agent regressions
are caught deterministically instead of being attributed to model variance.

### The simulated environment

Pages are deterministic state machines: links navigate, add-to-cart mutates
the cart and re-renders, checkout enables only with items, scrolling reveals
lazy content, disabled controls refuse clicks, typing into non-textboxes is
rejected. It reproduces the failure modes the core must handle without
pretending to be a browser.

## Design trade-offs

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Environment | Simulated fixture | Real browser in tests | Deterministic, safe, fast; no automation claims |
| Grounding output | Ranked candidates + reasons | Single element id | Ambiguity and debugging need the alternatives |
| Ambiguous match | Halt step | Pick top candidate | A wrong click is worse than a stopped agent |
| Destructive actions | Confirm, default refuse | Allow with logging | Irreversible actions need a human decision |
| Sensitive typing | Deny unconditionally | Confirm | Agents never need to type credentials |
| Safety rules | Code policy layer | Prompt instructions | Prompts are not enforceable boundaries |
| Planner | Pluggable protocol | Hardcoded LLM | Core is testable without keys or network |

## Production mapping (honest)

| Pilotbox component | Production counterpart | What changes |
| --- | --- | --- |
| Simulated environment | Browser adapter (e.g. Playwright/CDP) feeding accessibility-tree observations | Observation source and input execution only |
| Scripted planner | LLM planner emitting instructions/actions | Same grounding/policy/trajectory path |
| Label-based destructive detection | Label + destination/state analysis, flow allowlists | Heuristics are one layer, stated as such |
| Confirmation callback | User approval UI | Same default-refuse semantics |
| Trajectory/replay | Session recording + regression harness | Same diffing approach on recorded fixtures |

Nothing here imports a browser automation library or calls a model API;
those are named only as the production seams.

## Local benchmark (real run, labelled)

Measured on the development machine (shared vCPU); order-of-magnitude only.

| Measurement | Result |
| --- | --- |
| Full 7-step purchase trajectory incl. grounding + policy (mean of 200) | 1.89 ms |
| Full test suite | 26 tests, well under 1 s |

## Security

See `docs/THREAT_MODEL.md` for the full model. Headlines: page content never
becomes an instruction inside the core; destructive actions confirm with a
default of refuse; credential/payment typing is denied outright; domains are
allow/deny checked on every navigation; malformed actions are schema errors;
step budget and loop detection bound runaway behaviour. Residual risks —
including label-based destructive detection evasion and planner intent — are
stated plainly there.

## Roadmap

- Browser adapter interface with an accessibility-tree observation source
  (still no credential entry; policy unchanged).
- Visual grounding fallback for icon-only controls, behind the same
  candidate/confidence contract.
- Destination-aware destructive detection (form action, resulting state).
- Planner evaluation harness: task success, policy interventions, recovery
  rate across fixture suites.
- Trajectory diffing across agent versions for regression reports.

## Interview Q&A

**Where do computer-use agents actually fail?**
Grounding, staleness, safety and runaway behaviour — not raw model
intelligence. Pilotbox is built around those four: ranked grounding with
ambiguity refusal, re-grounding recovery after re-renders, a code policy
layer, and step/loop bounds, all recorded in a trajectory you can replay.

**How do you stop prompt injection from a web page?**
Page content never becomes an instruction inside the core; it is only an
observation to ground against. Even if a planner is manipulated into
proposing a harmful action, schema validation and policy still apply:
destructive clicks need human confirmation, credential typing is denied,
and navigation is domain-checked. Safety lives in code the model cannot
argue with.

**Why refuse ambiguous grounding instead of picking the best match?**
Because the cost asymmetry is extreme: a halted step costs a retry, a wrong
click can delete an account or place an order. When two "Save" buttons score
within the margin, the correct behaviour is to surface both candidates and
stop. The trajectory records exactly why.

**What is stale-element recovery and why does it matter?**
Between observation and action, frameworks re-render and element ids die.
Retrying the dead id fails forever; clicking whatever now holds a recycled
id is dangerous. Pilotbox re-observes, re-grounds by label and role,
re-checks policy, and only then retries — bounded, and recorded as a
recovery in the trajectory.

**How do you regression-test an agent?**
Record trajectories and replay them. Pilotbox stores per-step instruction,
observation fingerprint, grounded element, policy decision and result;
replay executes the actions against a fresh fixture and diffs outcomes.
Environment or core regressions show up deterministically, separated from
planner variance.

## Repository layout

```text
pilotbox/             core library (environment, grounding, policy, agent)
tests/                26 unittests incl. policy, ambiguity and recovery cases
demo.py               simulated shop demo: purchase, blocks, replay
web/index.html        self-contained interactive sandbox
docs/ARCHITECTURE.md  loop and component reference
docs/DECISIONS.md     architecture decision records
docs/THREAT_MODEL.md  threats, mitigations, residual risk
```

## License

MIT. See `LICENSE`.
