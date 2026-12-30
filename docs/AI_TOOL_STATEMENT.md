# Statement on AI tool use (draft)

ASE-M-2 · RouteGuard · Winter Term 2026/27

> **Draft.** Written from the project's records by the coding assistant itself, so it lists what the
> assistant did. Sections marked **TEAM** must be completed by the team before submission, and
> the whole statement must be checked by every member. The brief requires that every member can
> explain the system and the code; this statement does not replace that.

## 1. Tools used

| Tool | Provider | Used for | Part of the delivered system? |
|---|---|---|---|
| Claude Code (Claude Opus models) | Anthropic | Writing code, scripts, tests and documentation; setting up and checking Azure resources with the `az` CLI; running model benchmarks | No (development tool) |
| Azure OpenAI, deployment `picar-vla` (model gpt-6.1-terra) | Microsoft Azure | **Runtime component:** decision mode B, called through the RouteGuard gateway at junction events while the car is stopped. Also used by the PiCar OS Driver agent and VLA pilot (outside the course scope) | Yes (mode B) |
| Claude API | Anthropic | PiCar OS Driver agent and VLA pilot, when an Anthropic key is set (outside the course scope; not used by RouteGuard) | Not by RouteGuard |
| **TEAM:** labeling assistance (e.g. SAM box proposals, an early model's pre-labels) | | | |
| **TEAM:** any other assistants (chat, autocomplete, translation, slide design) | | | |

## 2. What Claude Code did

Claude Code ran in the project repository, partly as several agents working in parallel on
separate files under one shared interface (`picar_os/routeguard/contract.py`). It wrote:

- **PiCar OS 1.0.0** (the software base the proposal builds on; its internal builds were called "PiCar OS 3"): hardware wrapper, safety layers,
  modes, phone app, Azure integration, agents. **TEAM:** confirm which parts existed before the
  course and how they were reviewed.
- **RouteGuard on-car runtime:** the shared contract, track filter, mission state machine,
  local rules (mode A), StopLine Inspector, the cloud client, and the integration into PiCar OS
  (camera model selection and YOLO box decoding, the RouteGuard mode, HTTP API, Mission panel).
- **Detector pipeline scripts** (`training/`): on-car recording, thinning, session-grouped splits
  with a frozen test split, label QA, calibration-set sampling, the training grid, IMX500 export,
  float vs INT8 evaluation and the per-class threshold selection (F2 / F0.5 rules).
- **Cloud (Part 2):** the FastAPI gateway, deployment and teardown scripts, the fusion-MLP
  training and Azure ML scoring code.
- **Evaluation harness** (`evaluation/`) and the hardware-free tests (synthetic data only).
- **Documentation:** READMEs, `docs/ROUTEGUARD.md`, this draft and the presentation outline.
  **TEAM:** state who wrote the proposal text and its PDF build scripts (`docs/build/`,
  `docs/archive/`) and how much AI help went into them.
- **Azure operations:** created and inspected resources in the team's Azure for Students
  subscription with the `az` CLI, deployed and removed model deployments (the earlier
  `picar-brain` gpt-5.4-mini deployment was deleted; `picar-vla` gpt-6.1-terra is the only one),
  and ran short live benchmarks of candidate models before mode B's model was chosen.
  **TEAM:** add the benchmark record you keep (date, requests, what was measured) or remove this
  claim if you cannot produce it.

What Claude Code did **not** do: it did not record or label the dataset, did not run training,
export or the car trials, and produced no reported result. Every number in the presentation comes
from the team's own runs (see `docs/presentation/OUTLINE.md`, which maps each number to its result
file).

## 3. What the team checked themselves (TEAM)

For each item: who checked it, how, and what changed as a result.

| Area | Who | How it was checked | Changes made |
|---|---|---|---|
| Track filter and state machine logic (walk through the state table against §7) | | | |
| Safety: speed 0 outside FOLLOW_ROUTE, timeouts, no mode fallback, validator | | | |
| Camera decoding (box order and normalisation, colour order) on real frames | | | |
| Dataset splits (no scene/person in two splits), frozen test split | | | |
| Threshold selection against the PR curves | | | |
| Gateway security (token, HTTPS, no keys in logs) | | | |
| Fusion model training and τ | | | |
| Every number in the slides traced to a result file | | | |

## 4. Labeling (TEAM)

- Tool(s) used to draw boxes: …
- Box proposals: SAM / early model / none: …
- Every box checked by a person: yes / no. Second-review sample (10 %): who, disagreements found: …
- Faces blurred before any image was shared: tool used (`training/dataset_tools.py blur-faces`
  or other): …

## 5. Data sent to AI services

- **Mode B (runtime):** junction requests go to Azure OpenAI through the gateway: confirmed tracks,
  sensor values, mission context and at most one low-detail junction image, **never an image
  while a pedestrian track is present** (checked on the car twice and again at the gateway).
  **TEAM:** record the provider's data-retention terms here before the first mode B run (§14).
- **Mode C:** 46 numeric features only, to our own Azure ML endpoint.
- **Development:** source code, logs and documents were shared with Claude Code during
  development. **TEAM:** confirm no dataset images of people were shared with any AI tool, or state
  which were and why.

## 6. Responsibility

**TEAM:** one sentence per member, signed: "I can explain … and I checked …".
