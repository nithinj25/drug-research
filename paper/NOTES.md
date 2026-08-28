# Draft paper — provenance of every number

`main.tex` is a draft. Every figure in it traces to a file in `agent_only/`.
Before submission, verify each line below and the bibliography.

## Where the numbers come from

| Claim in paper | Source |
|---|---|
| 123 candidates, 92 KG / 31 OT | `runs/20260818-*/features.jsonl` (3 runs, 5 drugs) |
| 77 Stage-1 rejects, 15 downstream, 31 survivors | same, `tier` field: `REJECT` = stage-1 gate, `reject` = downstream constraint |
| 14.1% vs 58.1% survival, Fisher p = 4.4e-6 | computed from the same 123 rows |
| r = 0.130, n = 43, t(41) = 0.84, p ≈ 0.40 | point-biserial, `features.kg_score` vs survival; kg_score present on 43/123 rows |
| survivor composites 0.490 ± 0.042 vs 0.497 ± 0.094 | population SD, survivors only |
| DRKG source triple counts | `REPORT.md` §2.2 (measured from `drkg.tsv`) |
| overlap-metric correction table | `REPORT.md` §5.2 |
| Hits@1 0.805 / AUROC 0.9995 / baselines | `data/benchmark_results.json` |
| runtimes | `runs/20260818-*/timings.jsonl` |
| 15,900 LOC, 276 tests | `wc -l agents/ ml/ utils/`, `grep -c "def test_" tests/*.py` |

## Known soft spots to fix before submitting

1. **Run-to-run variance is real.** Metformin → Ovarian Neoplasms is
   `tier_1_confirmed` in `REPORT.md` §5.2 but safety-rejected in
   `runs/20260818-metformin-verify`. The paper reports the later run and flags
   the variance under Threats to Validity. A repeated-measures run would let you
   quantify it instead of describing it.
2. **Two runs of sildenafil exist** (`20260816-drugs5-evalall` and
   `20260818-aspirin-sildenafil`). The paper uses only the `20260818-*` runs, at
   one commit. Do not mix.
3. **Bibliography is unverified.** All 23 entries are real papers but volume,
   issue and page numbers were written from memory. Check every one against the
   publisher record before submitting.
4. **Page limit.** This draft runs long for a 6-page IEEE conference slot. To
   trim: cut Table VII (runtime) and the Implementation section down to one
   paragraph, and fold the benchmark subsection into Threats to Validity.

## Building

Upload `main.tex` to Overleaf as-is; it compiles standalone (no `.bib`, no image
files — both figures are drawn in TikZ/pgfplots). Overleaf's TeX Live has every
package used.
