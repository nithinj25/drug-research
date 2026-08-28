# Multi-Agent Drug Repurposing Platform — Technical Report

**System:** knowledge-graph candidate generation + 7-stage translational feasibility evaluation
**Status:** running end-to-end; results below are from live runs, not simulations

---

## 1. The problem

Given an approved drug, find **new diseases it might treat** — and separate hypotheses that are merely
plausible from those that are actually developable.

Most published work stops at link prediction ("this drug may treat that disease"). This system adds a
second half: every candidate is screened through mechanistic plausibility, patent freedom-to-operate,
safety, clinical evidence and literature before it is reported.

Regulatory pathway, manufacturing cost and market viability were part of that list until their agents
were audited and found to be hardcoded constants feeding no scored dimension. They are cut (§4).

---

## 2. Models merged, and how

### 2.1 What each model contributes

| Model | Source | Scale | Role | Status |
|---|---|---|---|---|
| **DRKG TransE_l2** | Ioannidis et al. 2020 | 97,238 entities · 107 relations · 400-dim · 5.87M triples | Scores a drug–disease pair by embedding distance | **Active** |
| **HGTDR** | Gharizadeh et al., *Bioinformatics* 2024 | 7,203 drugs · 3,533 diseases · 128-dim | Heterogeneous graph transformer, second opinion | **Active** |
| **ABC / literature-based discovery** | Swanson-style traversal over GNBR | 184,504 drug→gene · 95,170 gene→disease edges | **Generates** candidates | **Active (new)** |
| **XGBoost meta-learner** | trained in-project | 5 agent features | Combines agent evidence | **Quarantined** — trained on fabricated features (§6.11) |
| **TxGNN** | Huang et al. 2023 (Harvard) | PrimeKG, 17,080 diseases | Zero-shot prediction | **Not active** — weights not obtained |

### 2.2 What the knowledge graph itself merges

DRKG is an integration of seven databases. Triple counts measured directly from `drkg.tsv`:

| Source | Triples | |
|---|---:|---|
| Hetionet | 2,250,197 | curated integration of 29 resources |
| STRING | 1,496,708 | protein–protein interactions |
| DrugBank | 1,424,790 | drug targets, enzymes, transporters |
| **GNBR** | **335,369** | **text-mined from PubMed abstracts** |
| IntAct | 256,151 | molecular interactions |
| bioRxiv | 84,756 | preprint-derived |
| DGIdb | 26,290 | drug–gene interactions |

**Critical property:** of the 95,170 gene→disease edges, **100% come from GNBR** — i.e. from
text-mining of published abstracts. So every mechanistic path this system proposes joins a finding
from one body of literature to a finding from another. That is the "merging of papers" at the core
of the method.

### 2.3 How the scores are combined

```
5 agent features ──► XGBoost meta-learner ──► agent_meta   ✗ EXCLUDED (§6.11)
                                                        
DRKG + HGTDR (+TxGNN) ──► mean of non-fallback ──► ml_avg
                                                        │
                                        meta_score = ml_avg
                                                        │
                  composite = 0.60·reasoning_score + 0.40·meta_score
                              (only when ≥1 real model score exists)
```

`agent_meta` is computed and reported but does not reach the composite: the
meta-learner is trained on fabricated features (§6.11). Until it is retrained, the
only thing the 0.40 term carries is the DRKG/HGTDR model consensus, and when no
real model score is available the composite is the reasoning score alone.

Three deliberate design choices:

- **Fallback scores are excluded.** A model that cannot resolve a pair returns 0.5; those are dropped
  before averaging rather than diluting the mean.
- **Open Targets scores and ABC p-values are never averaged.** They are not on a common scale
  (a curated association score vs. a hypergeometric p-value), so the two candidate lists are
  **interleaved by within-source rank** instead of blended. Candidates found by both are tagged `both`.
- **A model trained on synthetic data may not move a reported score.** Enforced by the
  `META_LEARNER_TRUSTED` flag in `ml/ml_scoring_layer.py`.

---

## 3. Phase 1 — candidate generation (two independent generators)

**Generator A — Open Targets.** Queries curated target→disease associations for the drug's known
targets. Can only return diseases someone has already linked to that target.

**Generator B — ABC traversal (new).** Walks `drug → gene → disease` over DRKG and returns every
disease reachable through a bridging gene. This is what produces candidates no curated source proposes.

Raw traversal is not usable on its own. Three filters were required, each fixing an observed failure:

| Filter | Problem it fixes |
|---|---|
| **Hypergeometric enrichment test** | Raw overlap count favours diseases with thousands of associated genes. Each overlap is tested against what chance predicts for a disease of that size. |
| **Pharmacokinetic exclusion** | "Drug is *metabolized by* CYP3A4" + "CYP3A4 associated with cancer" is a metabolic coincidence, not a therapeutic hypothesis. ADME gene families excluded unless DrugBank calls the gene a target. |
| **Hub-gene cap** | Median gene links to 2 diseases; `INS`/`TNF`/`IL6` link to 300–400 and connect anything to anything. |

Plus a **novelty filter**: diseases with an existing drug→disease `treats` edge are removed, so what
survives is genuinely unlinked.

---

## 4. Phase 2 — 7-stage evaluation

Each surviving candidate passes through seven agents in sequence. Three are **gates** that can
terminate evaluation early, which is what makes the run tractable.

| # | Agent | Function | Gate |
|---|---|---|---|
| 1 | Molecular | drug-target ∩ disease-gene overlap, pathway coherence | **REJECT** if no shared target |
| 2 | Patent | patent families, expiry, freedom-to-operate | **BLOCKED** if blocking patent; **SKIPPED** if `unknown` |
| 3 | Literature | PubMed / EuropePMC / bioRxiv / medRxiv, LLM entity extraction, FAISS vector store | — |
| 4 | Safety | contraindications, organ toxicity, population risk | **ESCALATE** if hard stop |
| 5 | Clinical | ClinicalTrials.gov — phase, outcomes, adverse events | — |
| 6 | Biomarker | pharmacogenomic variants, stratification (unscored metadata) | — |
| 7 | Reasoning | contradiction detection, tier assignment, composite score | — |

**Market, Regulatory and EXIM were cut.** Their outputs were hardcoded constants
(`exim_agent.py` carried four manufacturing-hub lists and four COGS numbers;
`regulatory_agent.py` invented timelines and costs) and none of them fed a scored
dimension. Removing them changed no reported number — they were pure runtime cost.
Labelling them "heuristic" would have been worse than cutting them: the honest
label reduces to "this contributes nothing to any reported number".

**Tier rules** (rule-based, evaluated in order):

| Tier | Condition |
|---|---|
| `tier_1_confirmed` | `has_mechanistic_overlap` **and** literature grade A/B **and** safety > 0.7 **and** clinical evidence exists |
| `tier_2_plausible` | `has_mechanistic_overlap` **and** safety > 0.5 |
| `tier_3_speculative` | ≥ 3 supporting papers |
| `insufficient_evidence` | none of the above |

The mechanism condition is a boolean, not a threshold on `overlap_score`. The old
`> 0.4` / `> 0.2` comparisons only ever worked because that score saturated at 1.0
on any intersection; against the corrected proportion (§5.2) they would have
rejected almost everything.

---

## 5. Results

### 5.1 Sildenafil

Phase 1:

```
ChEMBL profile      : CHEMBL1737, 1 target, 5 approved indications
Open Targets        : 10 candidates
ABC traversal       : 13 genes → 169 diseases reached → 30 enriched (p ≤ 0.05)
Merged              : 10 Open Targets-only · 22 KG-only (novel) · 0 corroborated by both
```

Phase 2 (top 3 evaluated):

| Indication | Source | Tier | Composite |
|---|---|---|---|
| Benign prostatic hyperplasia | Open Targets | `tier_2_plausible` | 0.281 |
| **Peripheral arterial disease** | **ABC (KG)** | **`tier_1_confirmed`** | **0.327** |
| Coronary artery disorder | Open Targets | `tier_1_confirmed` | 0.327 |

**Key result:** peripheral arterial disease was proposed by the ABC traversal — *not* by Open Targets —
and then independently survived all ten evaluation stages at the highest tier. It is also
mechanistically coherent: sildenafil is a vasodilator and PAD is a vascular occlusive disease.

### 5.2 Metformin

Phase 1:

```
ChEMBL profile      : CHEMBL1431, 2 targets (ChEMBL returned none — KB fallback used)
Open Targets        : 1 candidate
ABC traversal       : 173 genes (133 in universe) → 814 diseases reached → 255 enriched (p ≤ 0.05)
Merged              : 1 Open Targets-only · 21 KG-only (novel) · 0 corroborated by both

  1. cardiovascular disorder  (0.379, opentargets)
  2. Ovarian Neoplasms        (1.000, kg_abc)
  3. Osteosarcoma             (1.000, kg_abc)
  4. Atherosclerosis          (1.000, kg_abc)
  5. Liver Neoplasms          (1.000, kg_abc)
```

#### First run — a design flaw, since fixed

All three candidates were rejected at the Stage 1 molecular gate with `overlap_score 0.000`.

Cause: **generation and validation used different target sets.** ABC discovery proposed candidates
using **173 DRKG genes**; the Stage 1 gate then tested them against metformin's **2 KB-fallback
targets** — an 86× gap that guaranteed zero overlap. The pipeline was structurally unable to validate
its own knowledge-graph discoveries.

**Fix applied:** the bridging genes that generated a candidate are now passed into the molecular agent
(`extra_drug_targets`), so it is judged against the evidence that produced it. The disease-gene side
(Open Targets) is untouched, so the test remains independent.

#### Second run — after the fix

| Indication | Source | Targets at gate | Overlap | Tier | Composite |
|---|---|---|---|---|---|
| cardiovascular disorder | Open Targets | 2 | 0.000 | `REJECT` | — |
| **Ovarian Neoplasms** | **ABC (KG)** | 47 (2+45) | 1.000 | **`tier_1_confirmed`** | **0.366** |
| Osteosarcoma | ABC (KG) | 34 (2+32) | 0.000 | `REJECT` | — |

Ovarian Neoplasms passed all three gates (molecular, patent, safety) and reached `tier_1_confirmed`
with a real DRKG contribution (`kg=0.3756`, `models=1`).

#### But this exposed a deeper problem with the gate itself — since fixed

The overlap metric in `molecular_agent._compute_overlap` was:

```python
weighted_score = sum(disease_gene_scores.get(g, 0.1) for g in intersection)
overlap_score  = min(weighted_score / max(disease_gene_scores.values()), 1.0)
```

This is a **sum over intersecting genes divided by a single gene's maximum score** — not a proportion,
despite the docstring describing it as a Jaccard index. The numerator grows with each intersecting gene
while the denominator is fixed, so the score saturates at 1.0 after a few hits.

Observed behaviour confirmed it was **effectively binary**:

- Osteosarcoma: 32 bridging genes supplied, **zero** intersection with Open Targets' disease genes → 0.000
- Ovarian Neoplasms: 45 supplied, intersection found → **1.000** immediately

So the gate discriminated between "some mechanistic intersection" and "none" — Osteosarcoma proves it
was not trivially permissive — but it could not grade *degree* of overlap. The tiered thresholds
(0.05 / 0.08 / 0.12 / 0.15) were therefore inert: any threshold in (0, 1) produced identical decisions.

**Fix applied.** Three changes, designed so that no candidate's tier moves:

1. `overlap_score` is now the mean disease-association strength across the drug's target set —
   `sum(association scores of intersecting genes) / n_drug_targets`. A genuine proportion in [0, 1]
   that grades degree. `jaccard`, `n_shared_targets` and the pre-fix `overlap_score_legacy` are
   reported alongside it.
2. **The gate now counts shared targets** (`≥ 1`) instead of thresholding the score. That is the
   criterion the old gate was actually applying; stating it directly avoids re-thresholding an
   uncalibrated new scale and silently changing which candidates survive. The 0.05–0.15 ladder is
   removed; `get_gate_threshold` is deprecated.
3. **Tier rules key on `has_mechanistic_overlap`**, not on `overlap_score > 0.4` / `> 0.2`. Those
   comparisons only ever worked because the score saturated, and against a real proportion they would
   have rejected almost everything.

Measured effect on the metric itself — the new score separates cases the old one collapsed:

| Case | shared / targets | legacy | corrected |
|---|---|---:|---:|
| Metformin-like, 1 of 47 targets hit | 1 / 47 | 1.000 | **0.013** |
| Metformin-like, 6 of 47 targets hit | 6 / 47 | 1.000 | **0.089** |
| Selective drug, 2 of 2 targets hit | 2 / 2 | 1.000 | **0.925** |
| Osteosarcoma (no intersection) | 0 / 34 | 0.000 | 0.000 |

Tier outcomes re-checked against the §5.2 run: Ovarian Neoplasms still `tier_1_confirmed`,
Osteosarcoma still rejected. The score is now informative; the decisions are unchanged.

---

## 6. Limitations (stated plainly)

1. **Benchmark numbers in `data/benchmark_results.json` are not valid evidence of discovery.**
   The DRKG embeddings were trained on the same edges used for testing (closed-world), inflating
   Hits@1 to 0.805 against a published baseline of 0.207. Protocol B's AUROC of 0.9995 is the same
   defect against an easier contrast — training edges as positives, random pairs as negatives.
   These should not be cited.
   *Mitigated:* the results file now carries `"citable": false` and a per-protocol
   `citation_warning`, `scripts/benchmark.py` prints the caveat and no longer claims the numbers are
   "comparable" to the published rows. The underlying limitation stands until the time-split in (2)
   is run.
2. **No prospective validation yet.** The necessary experiment is a time-split: train on edges known
   before a cutoff, test on drug–disease pairs established after. GNBR's ~2017 corpus vintage supplies
   a natural boundary. Until this is run, no discovery claim is empirically supported.
3. **Corroboration is under-detected.** Open Targets returns EFO labels, DRKG returns MeSH; the current
   dedupe matches exact strings, so the same disease under two vocabularies is counted twice. This is
   why "corroborated by both" reads 0. An EFO↔MeSH crosswalk is required.
4. **TxGNN is not running** — weights were never obtained. It is the model most suited to zero-shot
   prediction, so this is the largest single capability gap.
5. **Drug-side entity map is still hand-curated** (127 entries). Drugs outside it are searchable via
   their target list, but the novelty filter cannot verify them and warns accordingly.
6. **Thin target profiles limit reach.** ChEMBL returned only 1 target for sildenafil, so the traversal
   had just 13 genes to work from. Richer target annotation would widen discovery substantially.
7. **Tier and composite score can disagree** — tiers are rule-based, the score is a weighted average,
   so a `tier_1_confirmed` candidate can carry a modest composite. These should be reconciled.
8. ~~**Molecular overlap metric is effectively binary**~~ — **fixed** (§5.2). `overlap_score` is now
   a true proportion; the gate and tier rules key on an explicit `has_mechanistic_overlap` boolean.
   *Residual:* the graded score is **uncalibrated** — nothing yet establishes what value separates a
   real mechanistic hypothesis from a weak one, which is why no rule thresholds it. Calibrating it
   against outcomes is the natural next step, and would let the gate discriminate by degree rather
   than by presence.
9. **Novelty scores saturate.** The p-value→score mapping `min(1, −log₁₀p / 10)` pins everything with
   p < 10⁻¹⁰ to 1.000 — four metformin candidates tied at the ceiling with no way to rank between them.
   A rank-based or wider mapping is needed.
10. ~~**Only the top 3 candidates are evaluated**~~ — **fixed**. The cap is now
    `options['max_candidates']` (default 3, for interactive speed) with `evaluate_all`
    to lift it entirely, and `scripts/run_batch.py --evaluate-all` threads it through.
    *Residual:* no full-coverage run has been made yet, so every distributional
    statement in this report is still conditioned on a top-3 cut. Metformin produced
    21 novel candidates and 19 remain unassessed **in the runs reported here**.

11. **The XGBoost meta-learner is trained on fabricated features — now quarantined.**
    `data/meta_learner.pkl` was fitted on `data/training_data.json`, written by
    `scripts/build_ground_truth.py:to_feature_record`. That function never runs the agents: it draws
    all five "agent scores" from **label-conditioned uniform ranges** (positives get
    `molecular ~ U(0.20, 0.80)`, negatives `U(0.00, 0.15)`, and so on). The 9,936 drug–disease pairs
    are real DRKG triples, but the features were generated *from the label*, so the model learned to
    invert a distribution the script invented.

    Real agent features are structurally unlike that distribution — `patent_score` is literally
    binary, `molecular` was binary before the §6.8 fix and is an uncalibrated proportion after it,
    `clinical` is `min(1, trials/10)` and clusters near zero. `agent_meta` was therefore an
    out-of-distribution guess, and it carried 70% of `meta_score` and thus **28% of every reported
    composite** — the uniform downward drag visible in the run logs (0.472 → 0.327, 0.485 → 0.366).

    *Fix applied:* `META_LEARNER_TRUSTED = False` in `ml/ml_scoring_layer.py`. `agent_meta` is still
    computed and reported, but `meta_score` now carries the DRKG/HGTDR consensus alone, and
    `affects_composite` fires only when a genuine model score exists. Both generators
    (`build_ground_truth.py`, `ml/training_data_generator.py`) now say so in their docstrings and
    runtime output.

    *Position now:* retraining has been **dropped**, not deferred. The obvious fix — harvest real
    feature vectors and refit — needs labels, and the only labels this project will have are the
    Phase C benchmark. Training on them destroys them as an evaluation set, and no other labelled
    drug–disease set exists that is not already inside DRKG. So `META_LEARNER_TRUSTED` stays False,
    the ensemble has no learned combiner, and the composite is the reasoning score blended with raw
    model consensus. Stating this is strictly better than shipping a combiner whose training set
    overlaps its test set.

    The harvester built for this (`ml/feature_extraction.py`, §8) therefore feeds the **benchmark
    feature table and the ablations**, not a retrain.

---

## 7. What is genuinely novel here

Link prediction for drug repurposing is a saturated field. The defensible contribution is **not** the
model ensemble — it is the pairing of open-ended candidate generation with **automated translational
feasibility screening**. Patent freedom-to-operate in particular is essentially absent from the
repurposing literature, yet it determines whether a prediction is actionable.

The claim is narrower than it was. Regulatory pathway and manufacturing cost were part of this
argument until their agents were audited and found to be hardcoded constants (§4); they are cut, and
the screening that remains is molecular plausibility, patent freedom-to-operate, safety, clinical
evidence and literature. That is a smaller claim, but it is one every stage of which is measured.

The testable claim this supports: *of the candidates a knowledge graph proposes, what fraction survive
feasibility screening — and is survival correlated with model score?* If the answer is "few, and no",
that is a substantive finding about how the field evaluates its own predictions.

---

## 8. Scale and reproducibility harness

Everything above was produced one drug at a time, by hand. Nothing in §5 is a distribution — it is
two drugs and six candidates. Three pieces were added so that the numbers a paper would report can
be generated, resumed, and traced back to the code and data that produced them.

### 8.1 `scripts/run_batch.py` — resumable multi-drug runs

```
runs/<run_id>/
  results/<slug>.json   errors/<slug>.json   features.jsonl
  timings.jsonl         manifest.json        drugs.txt
```

Resume works by listing `results/*.json`. That makes **atomic writes a correctness requirement, not
a nicety**: a Ctrl-C partway through `json.dump` leaves a truncated file, the resume scan counts it
as a completed drug, and the batch is silently short by one — with no error at any point until
something tries to parse it. Every write goes through `.tmp` + `os.replace`.

Three other properties worth stating:

- **One `MasterAgent` per batch.** Measured on the development machine (venv and data on a WSL2 9p
  mount, CUDA present): **construction 532 s**, against **37.8 s** for a Phase 1 discovery pass on
  sildenafil. `rotate_scorer` loads 156MB of embeddings, `mechanistic_explainer` line-scans a 384MB
  TSV, and `hgtdr_scorer` triggers torch's CUDA initialisation. A process-per-drug design would pay
  that 532 s *per drug*; here it is paid once and amortised across the batch. This is what A9's
  agent reuse was a prerequisite for.

  The 14:1 ratio above is against Phase 1 alone — a full Phase 2 evaluation is minutes per drug, so
  the ratio falls with `--evaluate-all`. And 532 s is a property of this machine, not of the code:
  on a local disk without CUDA init the same load is tens of seconds. It is quoted because it is
  the number actually measured, and because it sets the floor on how a batch is scheduled here.
- **Errors are not "done".** A drug that raised gets an `errors/` file and is retried on the next
  invocation; only a written result marks a drug complete. A transient API failure must not be
  recorded as a permanent one.
- **The first Ctrl-C finishes the drug in flight.** Killing mid-drug wastes the API budget already
  spent on it and leaves cache entries no result file accounts for.

### 8.2 `ml/feature_extraction.py` — one feature definition

The five agent features were computed inline inside `MLScoringLayer.score`. Any harvester would have
had to restate them, and a second copy of a feature definition is exactly the mechanism that produced
§6.11 — a model trained on a feature distribution no pipeline run generates. `MLScoringLayer` and the
batch harvester now import the same `extract_agent_features`, and a test asserts it is the *same
function object*, plus an AST check that `score` does not recompute the features itself.

The extended record adds what the original five discard: `has_mechanistic_overlap`, `n_shared_targets`,
`jaccard`, `n_bridging_genes`, `neglog10_q`, `neglog10_p`, `fold_enrichment`, `specificity`, `n_tests`,
`kg_score`, `hgtdr_score`, `trial_count`, `paper_count`, a patent tri-state one-hot and a source
one-hot.

**Missing evidence is `None`, never a plausible number.** Two cases where a default would have been a
fabrication:

- `neglog10_q` for an Open Targets candidate. A 0.0 there reads as "q = 1, no enrichment" — a claim
  about the candidate. The truth is that it came from a generator that computes no q-value at all.
- `kg_score` when no model could score the pair. 0.5 is precisely the ML layer's *fallback* value, so
  harvesting it turns "could not score" into "scored 0.5" — the same error class as §6.11, one layer
  down.

### 8.3 `utils/run_context.py` — provenance

Every result carries `run_id`, the git commit, whether the tree was dirty, and sha256 checksums for
`drkg.tsv`, `entity_maps.json`, `meta_learner.pkl`, `doid.json` and the model directories.
`manifest.json` adds the dimension weights and `META_LEARNER_TRUSTED` **read live from their owning
modules** — a snapshot that restates them would drift from the code, and a manifest that has drifted
is worse than none. A failed import is recorded as an explicit `unavailable` marker rather than
dropped: an absent `META_LEARNER_TRUSTED` would read as "not set", which is the opposite of true.

API-key *presence* is recorded; values never are.

Digests are cached by `(size, mtime_ns)` — hashing 384MB on every run would cost more than the run.
A run made with `--no-checksums` records `sha256: null` and a note, so it cannot be mistaken for a
checksummed one.

### 8.4 End-to-end verification

`run_batch.py --drug sildenafil --precache-only`, live against ChEMBL and Open Targets, cold cache:

```
agent construction   532.5 s
Phase 1 (sildenafil)  37.8 s
network calls         chembl 7 · open_targets 22   (1 chembl hit, rest cold)
discovery             10 Open Targets · 21 KG-only · 0 corroborated by both
                      31 candidates, 0 evaluated (precache mode)
```

Re-invoking with `--run-id <id>` exits in **5.1 s** with "nothing to do" — no agent constructed, no
network call, no drug re-run. The 0-corroborated figure is §6.3's EFO/MeSH vocabulary gap, not a
finding.

### 8.5 What this does not yet do

- **No batch has been run at scale.** The harness is tested (132 new offline unit tests) and verified
  end-to-end on one drug; the evaluation-scale run is the next step, not a completed one.
- **The API budget is unmeasured at scale.** Per-API counters exist and are recorded per drug, but
  the free-tier ceiling for a several-hundred-drug run has not been established.
- **`timings.jsonl` records stages, not agents.** Per-agent attribution inside a candidate would
  need `timed()` calls in `master_agent`, which have not been added.
