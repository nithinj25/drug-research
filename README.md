# Drug Repurposing Discovery Platform

## Overview

The **Drug Repurposing Discovery Platform** is a comprehensive, multi-agent AI system designed to identify novel therapeutic applications for existing drugs. By analyzing molecular mechanisms, clinical evidence, literature and safety considerations, the platform systematically discovers high-potential drug repurposing opportunities while filtering out contraindicated candidates.

**Key Capabilities:**
- Analyzes 19,830+ approved drugs from DrugBank
- Evaluates thousands of disease candidates through multi-dimensional scoring
- Integrates pharmacological, clinical, literature and safety data
- Provides transparency through detailed agent-by-agent analysis

---

## Architecture Overview

The platform employs a **7-stage sequential pipeline**. The market, exim and
regulatory agents were removed: their outputs were hardcoded constants that fed
no scored dimension, so they cost runtime without affecting any reported number.

```
┌─────────────────────────────────────────────────────────────┐
│                    MASTER AGENT                              │
│  Orchestrates workflow, loads vocabulary, manages state       │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
    ┌───▼────┐    ┌────▼────┐   ┌────▼────┐
    │DISCOVERY│   │MOLECULAR │   │CLINICAL  │
    │ AGENT  │   │ (GATE 1) │   │ AGENT    │
    └────────┘    └──────────┘   └──────────┘
        │              │              │
    ┌───▼────┐    ┌────▼────┐   ┌────▼────┐
    │LITERATURE│  │SAFETY    │   │BIOMARKER │
    │ AGENT   │  │(SOFT GATE)│  │  AGENT   │
    └────────┘   └──────────┘   └──────────┘
        │              │              │
        │         ┌────▼────┐   ┌────▼────┐
        │         │ PATENT  │   │REASONING │
        │         │ (GATE 2)│   │  AGENT   │
        │         └─────────┘   └──────────┘
        │              │              │
        └──────────────┼──────────────┘
                       │
            ┌──────────▼──────────┐
            │  FINAL SCORING &    │
            │  TIER CLASSIFICATION│
            └─────────────────────┘
```

---

## The Specialized Agents

### 1. **Master Agent** (`master_agent.py`)

**Purpose:** Orchestration, coordination, and workflow management

**Key Responsibilities:**
- Loads and maintains DrugBank vocabulary (19,830 drugs, 55,424 aliases)
- Parses drug names and resolves aliases
- Manages pipeline execution state
- Coordinates inter-agent communication
- Handles error recovery and fallback mechanisms

**Data Outputs:**
- ChEMBL drug IDs and synonyms
- Drug pharmacological classification
- Known approved indications
- Mechanism of action

**Key Method:** `analyze_drug(drug_name) → drug_profile`

---

### 2. **Indication Discovery Agent** (`indication_discovery_agent.py`)

**Purpose:** Identify mechanistically plausible disease candidates

**Key Responsibilities:**
- Query Open Targets Genetics database
- Match drug targets to disease genes
- Calculate mechanistic plausibility scores (0-1 scale)
- Identify linking targets between drug and disease
- Return ranked candidates by mechanistic score

**Data Outputs:**
- Candidate diseases (10-50+ per drug)
- Mechanistic scores
- Linking target information
- Therapeutic area classification

**Scoring Logic:**
```
mechanistic_score = (shared_targets / total_targets) × confidence_factor
```

---

### 3. **Molecular Agent** (`molecular_agent.py`)

**Purpose:** Validate mechanistic overlap at drug-target-pathway level

**Key Responsibilities:**
- Calculate structural similarity scores
- Map drug targets to disease pathways
- Perform connectivity map analysis
- Identify pathway directionality
- Apply the mechanistic plausibility gate

**Gate System:**
- **PASS Gate:** at least one shared target (continue to downstream agents)
- **REJECT Gate:** no shared target (early exit, skip remaining agents)

The gate counts shared targets rather than thresholding `overlap_score` at 15%.
That threshold was inert: the old score saturated at 1.0 on any intersection and
was 0.0 otherwise, so every threshold in (0, 1) decided identically. `overlap_score`
is now a genuine proportion, reported but **uncalibrated** — nothing yet establishes
what value separates a real mechanistic hypothesis from a weak one, which is why no
rule thresholds it.

**Key Method:** `analyze_molecular_plausibility(drug, indication) → molecular_report`

---

### 4. **Clinical Agent** (`clinical_agent.py`)

**Purpose:** Assess clinical evidence and feasibility

**Key Responsibilities:**
- Evaluate published clinical trial evidence
- Assess clinical trial phase and outcomes
- Review adverse event profiles
- Score clinical evidence layers (Phase 1-4 data)
- Estimate patient population suitability

**Evidence Scoring:**
- **Phase 4 (Approved):** 1.0
- **Phase 3 (Confirmed Efficacy):** 0.8
- **Phase 2 (Promising):** 0.6
- **Phase 1 (Safety):** 0.3
- **Preclinical Only:** 0.1

**Key Method:** `evaluate_clinical_evidence(drug, indication) → clinical_score`

---

### 5. **Literature Agent** (`literature_agent.py`)

**Purpose:** Mine and synthesize published evidence

**Key Responsibilities:**
- Query PubMed for drug-disease associations
- Extract publication metadata
- Perform citation frequency analysis
- Identify evidence trends
- Score literature support strength

**Data Extraction:**
- Publication count
- Citation frequency
- Publication recency bias
- Author authority scoring

**Key Method:** `search_literature(drug_name, indication) → literature_evidence`

---

### 6. **Safety Agent** (`safety_agent.py`)

**Purpose:** Comprehensive safety and contraindication assessment

**Key Responsibilities:**
- Identify known drug-disease contraindications
- Check target expression profiles
- Assess organ toxicity risks
- Evaluate drug-drug interactions
- Flag teratogenic or mutagenic concerns

**Safety Scoring:**
- **Green (Safe):** 0.9-1.0
- **Yellow (Caution):** 0.5-0.89
- **Red (Contraindicated):** 0.0-0.49

**Contraindication Examples:**
- Beta-blockers in airway obstruction (bronchoconstriction)
- ACE inhibitors in angioedema
- NSAIDs in severe renal impairment

**Key Method:** `assess_safety(drug, indication, population) → safety_profile`

---

### 7. **Patent Agent** (`patent_agent.py`)

**Purpose:** Evaluate patent landscape and IP considerations

**Key Responsibilities:**
- Analyze existing patent families
- Assess patent expiration timelines
- Identify IP white space
- Evaluate patentability of novel use
- Score exclusivity potential

**Patent Scoring:**
```
patent_score = (years_to_expiry / 20) × (white_space_available)
```

**Key Method:** `analyze_patent_status(drug, indication) → patent_report`

---

### 8. **Biomarker Agent** (`biomarker_agent.py`)

**Purpose:** Pharmacogenomic assessment and patient stratification

**Key Responsibilities:**
- Query PharmGKB for drug-gene associations
- Identify variants affecting drug response
- Propose patient stratification hypotheses
- Assess companion-diagnostic potential

**Reported as unscored metadata.** PharmGKB is real and citable, but the
biomarker output feeds no scored dimension and must not be read as one.

**Key Method:** `run(drug_name, indication) → biomarker_assessment`

---

### 9. **Reasoning Agent** (`reasoning_agent.py`)

**Purpose:** Final integration, conflict resolution, and tier classification

**Key Responsibilities:**
- Aggregate all agent outputs
- Resolve contradictory evidence
- Detect logical consistency issues
- Generate explanations for decisions
- Classify into tiers (`tier_1_confirmed`, `tier_2_plausible`, `tier_3_speculative`,
  `insufficient_evidence`, `escalate_human_review`, `blocked_by_patent`, `REJECT`)

**Integration Formula:**
```
composite_score = (
    clinical_evidence    × 0.35 +
    safety_profile       × 0.30 +
    molecular_rationale  × 0.20 +
    patent_freedom       × 0.10 +
    literature_crowding  × 0.05
)
```

Dimensions with **no supporting evidence are excluded and the remaining weights
renormalised**. Previously a dimension with zero evidence contributed a constant
0.5 at full weight, so 20% of every composite was a hardcoded number rather than
a measurement.

**Key Method:** `aggregate_and_score(agent_results) → final_ranking`

---

## Overall Workflow

### Phase 1: Drug & Candidate Discovery (5-10 seconds)

```
User Input (Drug Name)
        │
        ▼
Master Agent: Drug Lookup
• Resolve drug name
• Load drug profile
• Get ChEMBL ID
        │
        ▼
Discovery Agent
• Query Open Targets
• Find disease genes
• Calculate mechanistic scores
        │
        ▼
[10-50 Candidates]
```

### Phase 2: Deep Multi-Agent Analysis (40-180 seconds)

For each candidate, **in sequence** — the gates only save work if the stages they
guard have not already run:

```
Molecular Analysis
├─ Target overlap
├─ Pathway mapping
└─ Early gate filtering
        │
Clinical Analysis
├─ Trial phase data
├─ Adverse events
└─ Evidence strength
        │
Literature Mining
├─ PubMed search
├─ Citation count
└─ Publication trend
        │
Safety Assessment
├─ Contraindications
├─ Toxicity
└─ Drug-drug interactions
        │
Biomarker Assessment
├─ Pharmacogenomic variants
├─ Patient stratification
└─ Reported as unscored metadata
        │
Patent Analysis
├─ IP status
├─ Exclusivity
└─ Patentability
```

### Phase 3: Final Integration & Tier Classification (2-5 seconds)

```
Reasoning Agent
├─ Aggregate all scores (weighted formula, missing dimensions dropped)
├─ Resolve contradictions
├─ Generate explanations
└─ Assign tier

Two independent outputs, and they can disagree:

  COMPOSITE_SCORE (0.0-1.0)      TIER (rule-based, see below)
  a weighted average             a decision tree over the evidence
```

---

## Performance Metrics

### Execution Times (Single Drug)

Not currently quoted. The figures that used to sit here (a "parallel analysis"
phase of 35-165 s) described neither the current pipeline — candidates are
evaluated sequentially — nor a measured run. End-to-end timings have not been
re-measured since the HTTP and LLM layers landed.

`scripts/run_batch.py` writes `timings.jsonl` per run, which is where a
re-measurement should come from.

### Caching Impact

All outbound HTTP now goes through `utils/http_client.py`, which wraps the
existing cache and rate limiter. Before this, both modules existed but no agent
called them, so every run was a cold run and the figures previously quoted here
were not measured.

Measured per-request, live against ChEMBL:

| | Latency | Network calls |
|---|---|---|
| Cold (miss) | 1.55 s | 1 |
| Warm (hit) | <0.01 s | 0 |

Per-API hit/miss counters are printed at the end of every `main.py` run and
returned under `http_stats`. End-to-end pipeline timings have not been
re-measured since the change and are not quoted here.

### Drug Coverage
- **Total drugs analyzed:** 19,830 (DrugBank)
- **Average candidates/drug:** 15-50
- **Coverage depth:** 7-stage evaluation per candidate

---

## Tier Classification System

**Tiers are rule-based, not score bands.** They are decided by a short decision
tree over the evidence, evaluated in order; the composite score is computed
separately and does not enter the decision.

| Tier | Condition (all must hold) |
|------|---------------------------|
| `tier_1_confirmed` | mechanistic overlap exists · literature grade A or B · safety > 0.7 · ≥1 clinical trial |
| `tier_2_plausible` | mechanistic overlap exists · safety > 0.5 |
| `tier_3_speculative` | ≥ 3 supporting papers |
| `insufficient_evidence` | none of the above |
| `escalate_human_review` | would have reached tier 1 or 2, but safety raised a hard stop |
| `blocked_by_patent` | stage 2 hard veto |
| `REJECT` | stage 1 gate: no shared target |

The mechanism condition is a **boolean**, not a threshold on `overlap_score`.
The old `> 0.4` / `> 0.2` comparisons only worked because that score saturated
at 1.0 on any intersection; against the corrected proportion they would reject
almost everything.

A `tier_1_confirmed` candidate can therefore carry a modest composite (0.327 in
one measured run) — the tier and the score answer different questions, and
reconciling them is an open item.

---

## Gate System: Early Filtering

The system uses strategic gates to eliminate non-viable candidates early:

### Molecular Gate (Post-Molecular Agent)
```
IF n_shared_targets < 1:
  DECISION: REJECT (skip remaining agents)
ELSE:
  DECISION: CONTINUE
```

The gate counts shared targets rather than thresholding `overlap_score`. That
is the criterion the old `< 0.15` threshold was in fact applying — the score
saturated, so every threshold in (0, 1) produced identical decisions — and
stating it directly avoids re-thresholding an uncalibrated scale.

### Safety Gate (Post-Safety Agent)
```
IF hard_stop:
  DECISION: ESCALATE for human review (evaluation continues)
ELSE:
  DECISION: CONTINUE
```

This is a **soft** gate: a hard stop changes the tier to
`escalate_human_review` rather than dropping the candidate.

### Patent Gate (Stage 2)
```
IF patent_status = "blocked":
  DECISION: BLOCK (hard veto)
ELIF patent_status = "unknown":
  DECISION: CONTINUE, gate recorded as SKIPPED (not passed)
ELSE:
  DECISION: CONTINUE
```

The tri-state matters: a failed patent search used to return an empty list,
which was indistinguishable from "no blocking patents found". Gate-pass rates
are only meaningful conditioned on `status != unknown`.

---

## API Usage

### Start Server
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8010
```

### API Request
```bash
curl -X POST http://127.0.0.1:8010/discover \
  -H "Content-Type: application/json" \
  -d '{"drug_name": "sildenafil", "population": "general_adult"}'
```

### Response Format
```json
{
  "success": true,
  "data": {
    "drug_name": "sildenafil",
    "chembl_id": "CHEMBL1737",
    "candidates": [
      {
        "indication": "Patent ductus arteriosus",
        "tier": "TIER_2_PLAUSIBLE",
        "composite_score": 0.539,
        "agent_results": {
          "molecular": {...},
          "clinical": {...},
          "literature": {...},
          "safety": {...},
          "patent": {...},
          "biomarker": {...}
        }
      }
    ]
  }
}
```

---

## Example Results

From measured runs. See `REPORT.md` §5 for the full write-ups, including the two
defects these runs exposed and the fixes applied.

### Sildenafil — discovery (live, cold cache, 2026-08-16)

```
ChEMBL profile : CHEMBL1737, 1 target
Open Targets   : 10 candidates
ABC traversal  : 13 genes (10 in universe) → 169 diseases reached
                 → 38 tested → 24 significant at BH q ≤ 0.05
Merged         : 10 Open Targets-only · 21 KG-only (novel) · 0 corroborated by both
```

The 0 corroborated is a **vocabulary gap, not a finding**: Open Targets returns
EFO labels and DRKG returns MeSH, and the dedupe matches exact strings.

### Sildenafil → Peripheral Arterial Disease
- **Tier:** `tier_1_confirmed` · **Composite:** 0.327
- **Source:** ABC traversal — *not* proposed by Open Targets
- Survived all evaluation stages; mechanistically coherent (vasodilator, vascular
  occlusive disease)

### Metformin → Ovarian Neoplasms
- **Tier:** `tier_1_confirmed` · **Composite:** 0.366
- **Source:** ABC traversal · 47 targets at the gate (2 + 45 bridging)
- Real DRKG contribution (`kg=0.3756`)

### Metformin → Osteosarcoma
- **Tier:** `REJECT` · Stage 1 gate
- 32 bridging genes supplied, **zero** intersection with Open Targets' disease genes

A `tier_1_confirmed` candidate carrying a composite of 0.327 is not a
contradiction — the tier is a rule, the score is a weighted average, and
reconciling the two is an open item.

---

## Installation & Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Configure environment:**
```bash
cp .env.example .env
# Fill in API keys and settings
```

3. **Run tests:**
```bash
pytest                       # offline units only, ~90s
pytest -m integration        # one live call per API; catches schema drift
```

---

## Batch Runs

One drug at a time is a demo. Any distributional claim — what fraction of KG
candidates survive the gates, how the score distributions differ by source —
needs hundreds of drugs and a run that survives being interrupted.

```bash
python scripts/run_batch.py --drugs tests/fixtures/drugs_5.txt
python scripts/run_batch.py --drugs drugs.txt --evaluate-all
python scripts/run_batch.py --run-id 20260816T131051Z-c60d60      # resume
python scripts/run_batch.py --drugs drugs.txt --precache-only     # warm cache
```

Output per run:

```
runs/<run_id>/
  results/<slug>.json   one per drug that completed
  errors/<slug>.json    one per drug that failed (retried on resume)
  features.jsonl        one row per evaluated candidate
  timings.jsonl         streamed as stages complete
  manifest.json         commit, config, artifact checksums, API counters
  drugs.txt             the resolved input list
```

Resume works by listing `results/*.json`, so every write is atomic
(`.tmp` + `os.replace`) — a truncated file would otherwise be counted as a
completed drug. `MasterAgent` is constructed once for the whole batch: DRKG
costs ~30s per process. A first Ctrl-C finishes the drug in flight and stops;
a second abandons it.

`manifest.json` records the commit, whether the tree was dirty, the dimension
weights and `META_LEARNER_TRUSTED` as read live from their owning modules, and
sha256 checksums for `drkg.tsv`, `entity_maps.json` and the model files.
Checksums are cached by (size, mtime) — hashing 384MB on every run would cost
more than the run.

---

## Project Structure

```
agent_only/
├── agents/
│   ├── master_agent.py               orchestration, 2-phase pipeline
│   ├── drug_profiler_agent.py        ChEMBL profile
│   ├── indication_discovery_agent.py Open Targets + KG candidate merge
│   ├── molecular_agent.py            gate 1
│   ├── patent_agent.py               gate 2 (tri-state)
│   ├── literature_agent.py
│   ├── safety_agent.py               soft gate
│   ├── clinical_agent.py
│   ├── biomarker_agent.py            unscored metadata
│   └── reasoning_agent.py            tiers and composite score
├── ml/
│   ├── mechanistic_explainer.py      ABC traversal, BH-FDR
│   ├── rotate_scorer.py              DRKG TransE_l2
│   ├── hgtdr_scorer.py
│   ├── ml_scoring_layer.py
│   └── feature_extraction.py         the one feature definition
├── utils/
│   ├── http_client.py                every outbound HTTP call
│   ├── llm_client.py                 every LLM call
│   ├── cache_manager.py
│   ├── api_limiter.py
│   ├── run_context.py                provenance, timings, atomic writes
│   └── approved_indications.py
├── scripts/
│   ├── run_batch.py                  resumable multi-drug runner
│   ├── build_entity_maps.py          MeSH / DOID name resolution
│   ├── benchmark.py
│   └── setup_*.py                    one-off model/data downloads
├── tests/                            223 offline units, ~95s
├── api.py                            FastAPI server
├── main.py                           single-drug CLI
└── README.md
```

---

## Key Features

✅ **7-Stage Pipeline:** Sequential gating across 5 scored dimensions
✅ **Multi-Source Integration:** PubMed, Europe PMC, ChEMBL, Open Targets, ClinicalTrials.gov, DailyMed, PharmGKB
✅ **Intelligent Gating:** Early filtering of non-viable candidates
✅ **Safety-First Approach:** Contraindications override other metrics
✅ **Evidence-Based Scoring:** Weighted integration of all agent outputs
✅ **Transparency:** Full agent-by-agent results
✅ **Caching:** every outbound call goes through one shim — 1.55 s cold, <0.01 s warm
✅ **Reproducibility:** per-run manifest with commit, config and artifact checksums
✅ **Batch runs:** resumable, atomic-write, one long-lived agent per batch
✅ **API-First Design:** RESTful access with FastAPI

Candidates are evaluated **sequentially**, not in parallel — the gates exist so
that most candidates exit before the expensive stages.

---

## Open Items

Ordered by what actually blocks a defensible result. See `REPORT.md` §6 for the
full list with evidence.

- [ ] **A prospective time-split.** Train on edges known before a cutoff, test on
      pairs established after. Until this runs, no discovery claim is supported —
      the benchmark numbers in `data/benchmark_results.json` are closed-world and
      already marked `"citable": false`.
- [ ] **A hard-negative benchmark**: repurposing successes vs. drug–disease pairs
      that failed in Phase II/III for efficacy.
- [ ] **An EFO ↔ MeSH crosswalk.** Open Targets returns EFO, DRKG returns MeSH,
      and the current dedupe matches exact strings — which is why "corroborated by
      both sources" currently reads 0.
- [ ] **A full-coverage batch run.** `run_batch.py --evaluate-all` exists; no
      run at scale has been made, so every distributional statement is still
      conditioned on a top-3 cut.
- [ ] **Calibrate `overlap_score`.** It is a real proportion now but uncalibrated,
      so nothing thresholds it; the gate can only test presence, not degree.
- [ ] **A live PatentsView key.** Without one the patent gate correctly records
      `unknown`/skipped, which means `ClaimClassifier` and `FTOAnalyzer` have
      nothing to work on.
- [ ] TxGNN weights (never obtained; the largest single capability gap).

**Not planned:** retraining the XGBoost meta-learner. The only labels available
would be the benchmark itself, and training on it destroys it as an evaluation
set. `META_LEARNER_TRUSTED` stays `False`.

---

## Version

**Version:** 1.0.0
**Last Updated:** August 16, 2026
**Status:** Research prototype — runs end-to-end, results reproducible from the
per-run manifest. Not production; see Open Items above.
