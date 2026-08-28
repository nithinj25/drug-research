"""
Mechanistic Explainability for Drug Repurposing.

Traces biological pathways from a drug to a disease through the DRKG
knowledge graph, producing human-readable chains like:

  Auranofin
    ↓  targets  [DRUGBANK]
  TXNRD1 (Thioredoxin Reductase 1)
    ↓  upregulated in  [GNBR]
  Cystic Fibrosis
  → Mechanism: auranofin inhibits TrxR1, reducing oxidative stress
    which drives CF airway inflammation.

Algorithm:
  1. Load drug→gene edges (DrugBank targets, GNBR, Hetionet)
  2. Load gene→disease edges (GNBR associations, Hetionet)
  3. Find bridging genes: drug-gene ∩ gene-disease
  4. Rank paths by relation priority + TransE plausibility
  5. Format as readable pathway chain
"""

import os
import math
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
DRKG_TSV   = AGENT_ROOT / "data" / "drkg.tsv"

# Direct drug→disease treatment edges. Used by discover_diseases() to exclude
# indications the KG already knows about, so what survives is genuinely unlinked.
TREATS_RELATIONS = {
    "DRUGBANK::treats::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
    "GNBR::T::Compound:Disease",
}

# Drug→gene edges that describe what the drug DOES TO the body (pharmacodynamics).
# Everything else — CYP metabolism, transporters, carriers — describes what the
# body does to the DRUG (pharmacokinetics), and produces spurious ABC paths:
# "sildenafil is metabolized by CYP3A4" + "CYP3A4 associated with breast cancer"
# is a metabolic coincidence, not a therapeutic hypothesis. Excluded by default.
PHARMACODYNAMIC_DG_RELATIONS = {
    "DRUGBANK::target::Compound:Gene",
    "Hetionet::CbG::Compound:Gene",
    "Hetionet::CdG::Compound:Gene",
    "Hetionet::CuG::Compound:Gene",
    "GNBR::A+::Compound:Gene",
    "GNBR::A-::Compound:Gene",
    "GNBR::B::Compound:Gene",
    "GNBR::E::Compound:Gene",
    "GNBR::E+::Compound:Gene",
    "GNBR::E-::Compound:Gene",
    "GNBR::N::Compound:Gene",
    "GNBR::Z::Compound:Gene",
    "bioarx::DrugHumGen:Compound:Gene",
    "INTACT::compound:gene:Compound:Gene",
}

# ADME gene families — absorption/distribution/metabolism/excretion. Reaching a
# disease through CYP3A4 says the drug is metabolized there, not that it treats
# the disease. Relation filtering alone doesn't catch these because GNBR encodes
# "sildenafil is metabolized by CYP1A1" as a generic binds/affects edge, which is
# otherwise a legitimate pharmacodynamic relation. Kept when DrugBank explicitly
# calls the gene a *target*, since real targets live in these families too
# (CFTR/ABCC7, the serotonin transporter SLC6A4).
ADME_GENE_PREFIXES = ("CYP", "ABC", "SLC", "SLCO", "UGT", "SULT", "NAT", "GST", "FMO")
ADME_GENE_EXACT = {"ALB", "AHR", "PGP", "NR1I2", "NR1I3"}

# Nodes that are not diseases, or are so general that every drug reaches them.
# Deliberately conservative: symptom nodes that are real repurposing indications
# (Pain, Fever, Edema) are NOT excluded. Extend this rather than widening the
# heuristics if junk shows up in results.
NON_DISEASE_NODES = {
    "Disease::MESH:D064420",   # Drug-Related Side Effects and Adverse Reactions
    "Disease::MESH:D009369",   # Neoplasms
    "Disease::MESH:D004194",   # Disease
    "Disease::MESH:D020969",   # Disease Progression
    "Disease::MESH:D009422",   # Nervous System Diseases
    "Disease::MESH:D007239",   # Infections
    "Disease::MESH:D007249",   # Inflammation
    "Disease::MESH:D003643",   # Death
    "Disease::MESH:D004195",   # Disease Models, Animal — experimental artifact
    "Disease::MESH:D004198",   # Disease Susceptibility
    "Disease::MESH:D002471",   # Cell Transformation, Neoplastic
    "Disease::MESH:D002277",   # Carcinoma — umbrella, not an indication
    "Disease::MESH:D009362",   # Neoplasm Metastasis — umbrella
    "Disease::MESH:D009336",   # Necrosis — process, not a disease
}


def _log_choose(n: int, k: int) -> float:
    """log C(n, k) via lgamma — avoids overflow and any numpy/scipy dependency."""
    if k < 0 or k > n:
        return float("-inf")
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))


def benjamini_hochberg(pvalues: List[float]) -> List[float]:
    """
    Benjamini-Hochberg FDR correction. Returns q-values in the input order.

    A drug's traversal tests every disease it can reach — hundreds to over a
    thousand. Accepting each at p <= 0.05 independently means roughly 5% of the
    *tested* diseases pass by chance alone, so a raw p-value cutoff cannot state
    a false-discovery rate for the resulting candidate list.

    Step-up procedure: sort ascending, scale each p by m/rank, then enforce
    monotonicity with a reverse cumulative minimum so q is non-decreasing in p.
    """
    m = len(pvalues)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda i: pvalues[i])
    qvalues = [0.0] * m
    running_min = 1.0
    # Walk from the largest p-value down, keeping the smallest scaled value seen.
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        scaled = pvalues[idx] * m / rank
        running_min = min(running_min, scaled)
        qvalues[idx] = min(1.0, running_min)
    return qvalues


def hypergeometric_sf(k: int, N: int, K: int, n: int) -> float:
    """
    P(X >= k) for X ~ Hypergeometric(N, K, n).

    Answers: if this drug hit n genes at random out of N, how surprising is it
    that k of them land on a disease that has K genes total? Without this, a
    disease with thousands of associated genes always wins on raw overlap count.
    """
    if k <= 0:
        return 1.0
    if K <= 0 or n <= 0 or K > N or n > N:
        return 1.0
    denom = _log_choose(N, n)
    if denom == float("-inf"):
        return 1.0
    total = 0.0
    for i in range(k, min(K, n) + 1):
        term = _log_choose(K, i) + _log_choose(N - K, n - i) - denom
        total += math.exp(term)
    return min(1.0, max(0.0, total))

# ---------------------------------------------------------------------------
# Relation name → human-readable action
# ---------------------------------------------------------------------------
RELATION_LABELS: Dict[str, str] = {
    # Drug → Gene
    "DRUGBANK::target::Compound:Gene":          "targets",
    "DRUGBANK::enzyme::Compound:Gene":          "is metabolized by",
    "DRUGBANK::carrier::Compound:Gene":         "is carried by",
    "DRUGBANK::transporter::Compound:Gene":     "is transported by",
    "Hetionet::CbG::Compound:Gene":             "binds",
    "Hetionet::CdG::Compound:Gene":             "downregulates",
    "Hetionet::CuG::Compound:Gene":             "upregulates",
    "GNBR::A+::Compound:Gene":                  "activates",
    "GNBR::A-::Compound:Gene":                  "inactivates",
    "GNBR::B::Compound:Gene":                   "binds",
    "GNBR::E::Compound:Gene":                   "affects expression of",
    "GNBR::E+::Compound:Gene":                  "increases expression of",
    "GNBR::E-::Compound:Gene":                  "decreases expression of",
    "GNBR::N::Compound:Gene":                   "inhibits production of",
    "GNBR::K::Compound:Gene":                   "affects metabolism of",
    "GNBR::O::Compound:Gene":                   "affects transport of",
    "GNBR::Z::Compound:Gene":                   "interacts with",
    "bioarx::DrugHumGen:Compound:Gene":         "interacts with",
    "INTACT::compound:gene:Compound:Gene":      "physically interacts with",
    # Gene → Disease
    "GNBR::L::Gene:Disease":                    "linked to",
    "GNBR::J::Gene:Disease":                    "plays role in",
    "GNBR::U::Gene:Disease":                    "upregulated in",
    "GNBR::D::Gene:Disease":                    "downregulated in",
    "GNBR::G::Gene:Disease":                    "associated with",
    "GNBR::Md::Gene:Disease":                   "marker of",
    "GNBR::Te::Gene:Disease":                   "therapeutic target in",
    "GNBR::X::Gene:Disease":                    "overexpressed in",
    "GNBR::Y::Gene:Disease":                    "mutated in",
    "GNBR::Ud::Gene:Disease":                   "regulates",
    "Hetionet::GaD::Gene:Disease":              "associates with",
    "Hetionet::GpBPpG::Gene:Disease":           "pathway linked to",
}

# Priority order for drug→gene relations (most mechanistically specific first)
DG_PRIORITY = [
    "DRUGBANK::target::Compound:Gene",
    "Hetionet::CbG::Compound:Gene",
    "Hetionet::CdG::Compound:Gene",
    "Hetionet::CuG::Compound:Gene",
    "GNBR::A+::Compound:Gene",
    "GNBR::A-::Compound:Gene",
    "GNBR::N::Compound:Gene",
    "GNBR::E+::Compound:Gene",
    "GNBR::E-::Compound:Gene",
    "GNBR::B::Compound:Gene",
    "GNBR::E::Compound:Gene",
    "GNBR::K::Compound:Gene",
    "GNBR::O::Compound:Gene",
    "GNBR::Z::Compound:Gene",
    "bioarx::DrugHumGen:Compound:Gene",
]

GD_PRIORITY = [
    "GNBR::Te::Gene:Disease",
    "GNBR::Md::Gene:Disease",
    "GNBR::Y::Gene:Disease",
    "GNBR::X::Gene:Disease",
    "GNBR::U::Gene:Disease",
    "GNBR::D::Gene:Disease",
    "GNBR::G::Gene:Disease",
    "GNBR::J::Gene:Disease",
    "GNBR::L::Gene:Disease",
    "GNBR::Ud::Gene:Disease",
    "Hetionet::GaD::Gene:Disease",
]

# ---------------------------------------------------------------------------
# Entrez Gene ID → (symbol, description)   — curated for drug-repurposing
# ---------------------------------------------------------------------------
GENE_INFO: Dict[str, Tuple[str, str]] = {
    # Oncogenes / tumor suppressors
    "7157":  ("TP53",    "tumor suppressor p53"),
    "1956":  ("EGFR",    "epidermal growth factor receptor"),
    "2475":  ("MTOR",    "mechanistic target of rapamycin"),
    "673":   ("BRAF",    "B-Raf proto-oncogene"),
    "4609":  ("MYC",     "MYC proto-oncogene"),
    "596":   ("BCL2",    "B-cell lymphoma 2 (apoptosis inhibitor)"),
    "7422":  ("VEGFA",   "vascular endothelial growth factor A"),
    "5290":  ("PIK3CA",  "phosphoinositide 3-kinase catalytic subunit alpha"),
    "3845":  ("KRAS",    "KRAS proto-oncogene"),
    "2064":  ("ERBB2",   "HER2/neu receptor tyrosine kinase"),
    "207":   ("AKT1",    "AKT serine/threonine kinase 1"),
    "1019":  ("CDK4",    "cyclin-dependent kinase 4"),
    "1021":  ("CDK6",    "cyclin-dependent kinase 6"),
    "1026":  ("CDKN1A",  "cyclin-dependent kinase inhibitor 1A (p21)"),
    "5925":  ("RB1",     "retinoblastoma tumor suppressor"),
    "4763":  ("NF1",     "neurofibromatosis type 1 tumor suppressor"),
    "5728":  ("PTEN",    "phosphatase and tensin homolog tumor suppressor"),
    "7040":  ("TGFB1",   "transforming growth factor beta 1"),
    "4914":  ("NTRK1",   "neurotrophic receptor tyrosine kinase 1"),
    "2260":  ("FGFR1",   "fibroblast growth factor receptor 1"),
    "6714":  ("SRC",     "SRC proto-oncogene kinase"),
    "3717":  ("JAK2",    "Janus kinase 2"),
    "3718":  ("JAK3",    "Janus kinase 3"),
    "6772":  ("STAT3",   "signal transducer and activator of transcription 3"),
    "6774":  ("STAT5A",  "signal transducer and activator of transcription 5A"),
    "1499":  ("CTNNB1",  "beta-catenin (Wnt pathway)"),
    "4292":  ("MLH1",    "MutL homolog 1 (mismatch repair)"),
    "2931":  ("GSK3B",   "glycogen synthase kinase 3 beta"),
    "5894":  ("RAF1",    "Raf-1 proto-oncogene"),
    "5604":  ("MAP2K1",  "mitogen-activated protein kinase kinase 1 (MEK1)"),
    "5594":  ("MAPK1",   "mitogen-activated protein kinase 1 (ERK2)"),
    "5291":  ("PIK3CB",  "phosphoinositide 3-kinase catalytic subunit beta"),
    "4616":  ("MYD88",   "myeloid differentiation primary response 88"),
    # Inflammation / immunity
    "7124":  ("TNF",     "tumor necrosis factor alpha"),
    "3569":  ("IL6",     "interleukin-6"),
    "3576":  ("CXCL8",   "IL-8 / CXCL8 (neutrophil chemokine)"),
    "3553":  ("IL1B",    "interleukin-1 beta"),
    "4790":  ("NFKB1",   "nuclear factor kappa B subunit 1"),
    "5970":  ("RELA",    "NF-kB p65 subunit"),
    "2688":  ("GH1",     "growth hormone 1"),
    "3586":  ("IL10",    "interleukin-10 (anti-inflammatory)"),
    "3596":  ("IL13",    "interleukin-13"),
    "3605":  ("IL17A",   "interleukin-17A"),
    "6351":  ("CCL2",    "C-C motif chemokine ligand 2 (MCP-1)"),
    "2350":  ("FOLR1",   "folate receptor alpha"),
    "3383":  ("ICAM1",   "intercellular adhesion molecule 1"),
    "7450":  ("VWF",     "von Willebrand factor"),
    "6280":  ("S100A8",  "S100 calcium binding protein A8"),
    "4050":  ("LTB",     "lymphotoxin beta"),
    "2180":  ("ACSL4",   "acyl-CoA synthetase long chain family member 4"),
    "2214":  ("FCGR3A",  "Fc gamma receptor IIIa"),
    "2862":  ("IFNG",    "interferon gamma"),
    "3557":  ("IL1RN",   "interleukin-1 receptor antagonist"),
    # Oxidative stress / CF-relevant
    "7296":  ("TXNRD1",  "thioredoxin reductase 1 (auranofin target)"),
    "7295":  ("TXN",     "thioredoxin"),
    "4780":  ("NFE2L2",  "NRF2 — master oxidative stress regulator"),
    "1080":  ("CFTR",    "CF transmembrane conductance regulator"),
    "23596": ("SLC26A9", "chloride channel (CF modifier)"),
    # Metabolism / T2D
    "3630":  ("INS",     "insulin"),
    "3643":  ("INSR",    "insulin receptor"),
    "2308":  ("FOXO1",   "forkhead box O1"),
    "5591":  ("PRKAA1",  "AMP-activated protein kinase alpha 1 (AMPK)"),
    "5563":  ("PRKAA2",  "AMP-activated protein kinase alpha 2 (AMPK)"),
    "5156":  ("PDPK1",   "3-phosphoinositide-dependent kinase 1"),
    "3156":  ("HMGCR",   "HMG-CoA reductase (statin target)"),
    "255738":("PCSK9",   "PCSK9 (LDL cholesterol regulator)"),
    "335":   ("APOA1",   "apolipoprotein A1"),
    "348":   ("APOE",    "apolipoprotein E"),
    # Neurological
    "2099":  ("ESR1",    "estrogen receptor alpha"),
    "5743":  ("PTGS2",   "COX-2 (aspirin target)"),
    "5742":  ("PTGS1",   "COX-1 (aspirin target)"),
    "4852":  ("NPY",     "neuropeptide Y"),
    "1813":  ("DRD2",    "dopamine receptor D2"),
    "6532":  ("SLC6A4",  "serotonin transporter"),
    "1129":  ("CHRNA7",  "nicotinic acetylcholine receptor alpha 7"),
    "6647":  ("SOD1",    "superoxide dismutase 1 (ALS-linked)"),
    "6622":  ("SNCA",    "alpha-synuclein (Parkinson's)"),
    "351":   ("APP",     "amyloid precursor protein (Alzheimer's)"),
    "4137":  ("MAPT",    "microtubule-associated protein tau"),
    # Kinases / signal transduction
    "5610":  ("EIF2AK2", "protein kinase R"),
    "1894":  ("ECE1",    "endothelin converting enzyme 1"),
    "2322":  ("FLT3",    "FMS-like tyrosine kinase 3 (AML target)"),
    "3815":  ("KIT",     "KIT proto-oncogene receptor tyrosine kinase"),
    "5979":  ("RET",     "RET proto-oncogene"),
    "6714":  ("SRC",     "SRC kinase"),
    "2048":  ("EPHB2",   "ephrin type-B receptor 2"),
    "2475":  ("MTOR",    "mTOR kinase"),
    "5170":  ("PDPK1",   "PDK1 kinase"),
    # Transport / ABC
    "5243":  ("ABCB1",   "P-glycoprotein / MDR1 (drug efflux pump)"),
    "368":   ("ABCC1",   "MRP1 multidrug resistance protein"),
    "10257": ("ABCA3",   "ABCA3 lipid transporter"),
    # HIV-relevant
    "4615":  ("MX1",     "MX dynamin-like GTPase 1 (antiviral)"),
    "3433":  ("IFIT1",   "interferon induced protein with tetratricopeptide 1"),
    "9636":  ("ISG15",   "interferon-stimulated gene 15"),
    "7100":  ("TOLLIP",  "toll interacting protein"),
    "6772":  ("STAT3",   "STAT3 (HIV latency regulation)"),
    # Rare disease genes
    "2629":  ("GBA",     "glucocerebrosidase (Gaucher disease gene, mutated in Parkinson's)"),
    "3480":  ("IGF1R",   "insulin-like growth factor 1 receptor (mTOR upstream)"),
    "958":   ("CD33",    "myeloid cell surface antigen CD33"),
    "2277":  ("VIMENTIN","vimentin intermediate filament"),
    "7248":  ("TSC1",    "tuberous sclerosis complex 1 (hamartin, TSC gene!)"),
    "22084": ("TSC2_mouse","Tsc2 — tuberous sclerosis complex 2 homolog (mouse)"),
    "64930": ("RHEB",    "RAS homolog enriched in brain (mTOR activator)"),
    "56718": ("DDIT4",   "REDD1 — stress-induced mTOR inhibitor"),
    "2932":  ("GSK3A",   "glycogen synthase kinase 3 alpha (c-Abl substrate)"),
    # mTOR / rapamycin pathway
    "2280":  ("FKBP1A",  "FKBP12 — rapamycin direct binding partner"),
    "1977":  ("EIF4E",   "eIF4E translation initiation factor (mTOR pathway)"),
    "1978":  ("EIF4EBP1","4E-BP1 — mTOR-regulated eIF4E repressor"),
    "6198":  ("RPS6KB1", "p70-S6 kinase 1 (mTOR direct substrate)"),
    # Apoptosis / cell cycle
    "332":   ("BIRC5",   "survivin — inhibitor of apoptosis overexpressed in cancer"),
    "993":   ("CDC25A",  "cell division cycle 25A phosphatase"),
    "5111":  ("PCNA",    "proliferating cell nuclear antigen"),
    "54205": ("CYCS",    "cytochrome c (mitochondrial apoptosis)"),
    "2194":  ("FASN",    "fatty acid synthase (mTOR-regulated lipid synthesis)"),
    # Drug metabolism
    "1544":  ("CYP1A2",  "cytochrome P450 1A2 (drug metabolism)"),
    "1551":  ("CYP3A4",  "cytochrome P450 3A4 (major drug metabolism)"),
    "1553":  ("CYP1B1",  "cytochrome P450 1B1"),
    "1555":  ("CYP2B6",  "cytochrome P450 2B6"),
    "1557":  ("CYP2C19", "cytochrome P450 2C19"),
    "1559":  ("CYP2C8",  "cytochrome P450 2C8"),
    "1565":  ("CYP2D6",  "cytochrome P450 2D6"),
    "1571":  ("CYP2E1",  "cytochrome P450 2E1"),
    "1576":  ("CYP3A5",  "cytochrome P450 3A5"),
    "1577":  ("CYP3A7",  "cytochrome P450 3A7"),
    "1543":  ("CYP1A1",  "cytochrome P450 1A1"),
    # Misc important
    "213":   ("ALB",     "serum albumin (drug carrier)"),
    "3757":  ("KCNQ1",   "potassium voltage-gated channel subfamily Q member 1"),
    "7175":  ("TUBA1A",  "tubulin alpha 1a (mebendazole target)"),
    "203068":("TUBB1",   "tubulin beta 1 (mebendazole/taxol target)"),
    "10383": ("TUBB3",   "tubulin beta 3 (mebendazole target)"),
    "84618": ("TUBE1",   "tubulin epsilon"),
    "7271":  ("TUBA4A",  "tubulin alpha 4a"),
    "5243":  ("ABCB1",   "P-glycoprotein MDR1"),
    "3725":  ("JUN",     "c-Jun transcription factor (AP-1)"),
    "2353":  ("FOS",     "c-Fos transcription factor (AP-1)"),
    "2099":  ("ESR1",    "estrogen receptor alpha"),
    "2100":  ("ESR2",    "estrogen receptor beta"),
    "367":   ("AR",      "androgen receptor"),
    "2308":  ("FOXO1",   "FOXO1 transcription factor"),
    "5468":  ("PPARG",   "peroxisome proliferator-activated receptor gamma"),
    "5465":  ("PPARA",   "peroxisome proliferator-activated receptor alpha"),
    "7132":  ("TNFRSF1A","TNF receptor superfamily member 1A"),
    "10135": ("RIPK3",   "receptor-interacting serine/threonine kinase 3"),
    "8797":  ("TNFRSF10B","TRAIL receptor 2 / DR5"),
    "3725":  ("JUN",     "JUN proto-oncogene"),
    "10606": ("SIAH2",   "siah E3 ubiquitin protein ligase 2"),
}


# ---------------------------------------------------------------------------
# Generated entity maps (scripts/build_entity_maps.py)
#
# GENE_INFO above is a curated ~100-gene dict with hand-written descriptions;
# entity_maps.json covers all ~5k diseases and ~36k genes in DRKG. Curated
# entries win when both have a gene, since their descriptions are richer.
# ---------------------------------------------------------------------------
ENTITY_MAPS_JSON = AGENT_ROOT / "data" / "entity_maps.json"

_MAPS: Optional[Dict] = None


def _entity_maps() -> Dict:
    """Lazy-load entity_maps.json. Returns empty maps if it hasn't been built."""
    global _MAPS
    if _MAPS is None:
        try:
            import json
            _MAPS = json.loads(ENTITY_MAPS_JSON.read_text(encoding="utf-8"))
            _MAPS.setdefault("symbol_to_entity", {
                info["symbol"].upper(): entity
                for entity, info in _MAPS.get("genes", {}).items()
                if info.get("symbol")
            })
            logger.info(
                f"Entity maps loaded: {len(_MAPS.get('diseases', {})):,} diseases, "
                f"{len(_MAPS.get('genes', {})):,} genes"
            )
        except FileNotFoundError:
            logger.warning(
                "data/entity_maps.json not found — disease names will fall back to "
                "raw IDs. Build it with: python scripts/build_entity_maps.py"
            )
            _MAPS = {"diseases": {}, "genes": {}, "disease_name_to_entity": {},
                     "symbol_to_entity": {}}
        except Exception as exc:
            logger.warning(f"Could not load entity_maps.json: {exc}")
            _MAPS = {"diseases": {}, "genes": {}, "disease_name_to_entity": {},
                     "symbol_to_entity": {}}
    return _MAPS


def disease_name(disease_entity: str) -> str:
    """Human-readable disease name, or the raw ID when unresolvable."""
    info = _entity_maps().get("diseases", {}).get(disease_entity)
    if info and info.get("name"):
        return info["name"]
    return disease_entity.replace("Disease::", "")


def resolve_disease(name: str) -> Optional[str]:
    """Disease name or synonym -> DRKG entity, using the generated reverse index."""
    return _entity_maps().get("disease_name_to_entity", {}).get(name.lower().strip())


def resolve_gene_symbol(symbol: str) -> Optional[str]:
    """Gene symbol (e.g. 'PDE5A') -> DRKG entity (e.g. 'Gene::8654')."""
    return _entity_maps().get("symbol_to_entity", {}).get(symbol.upper().strip())


def gene_label(gene_entity: str) -> str:
    """Return 'SYMBOL (description)' or a clean fallback for unknown IDs."""
    gid = gene_entity.replace("Gene::", "")
    if gid in GENE_INFO:
        sym, desc = GENE_INFO[gid]
        return f"{sym} ({desc})"
    # Generated map covers everything the curated dict doesn't
    info = _entity_maps().get("genes", {}).get(gene_entity)
    if info and info.get("symbol"):
        desc = info.get("description", "")
        return f"{info['symbol']} ({desc})" if desc else info["symbol"]
    # DrugBank bioentity IDs (not Entrez genes)
    if gid.startswith("drugbank:"):
        return f"[DrugBank bioentity {gid[9:]}]"
    # Non-human / unrecognized Entrez IDs
    return f"Gene:{gid} [unresolved]"


def relation_label(rel: str) -> str:
    return RELATION_LABELS.get(rel, rel.split("::")[-1].lower())


HUMAN_TAXID = 9606


def _is_human_gene(gene_entity: str) -> bool:
    """
    DRKG mixes species. Prefer the NCBI taxid recorded in entity_maps.json; fall
    back to symbol casing (human HGNC symbols are all-caps, rodent orthologs are
    Title-case) only when taxid is unavailable. Unresolvable genes are kept —
    absence of a name is not evidence of non-human.
    """
    info = _entity_maps().get("genes", {}).get(gene_entity)
    if info and info.get("taxid") is not None:
        return info["taxid"] == HUMAN_TAXID
    symbol = (info or {}).get("symbol")
    if not symbol:
        gid = gene_entity.replace("Gene::", "")
        return gid in GENE_INFO or not gid.isdigit()
    return symbol == symbol.upper()


def _is_adme_gene(gene_entity: str) -> bool:
    """True when the gene belongs to a drug-metabolism / transport family."""
    info = _entity_maps().get("genes", {}).get(gene_entity)
    symbol = (info or {}).get("symbol", "")
    if not symbol:
        gid = gene_entity.replace("Gene::", "")
        symbol = GENE_INFO.get(gid, ("", ""))[0]
    if not symbol:
        return False
    symbol = symbol.upper()
    return symbol in ADME_GENE_EXACT or symbol.startswith(ADME_GENE_PREFIXES)


def _rel_priority(rel: str, priority_list: List[str]) -> int:
    try:
        return priority_list.index(rel)
    except ValueError:
        return len(priority_list)


# ---------------------------------------------------------------------------
# Core Explainer
# ---------------------------------------------------------------------------

class MechanisticExplainer:
    """
    Loads DRKG drug→gene and gene→disease triples at startup,
    then traces mechanistic paths on demand.
    """

    def __init__(self):
        self.ready = False
        self._dg: Dict[str, List[Tuple[str, str]]] = defaultdict(list)  # drug → [(gene, rel)]
        self._gd: Dict[str, List[Tuple[str, str]]] = defaultdict(list)  # gene → [(disease, rel)]
        self._treats: Dict[str, Set[str]] = defaultdict(set)            # drug → {disease}
        self._disease_genes: Dict[str, Set[str]] = defaultdict(set)     # disease → {gene}
        self._gene_universe: Set[str] = set()   # genes with >=1 disease edge (the N)
        self._load()

    def _load(self) -> None:
        if not DRKG_TSV.exists():
            logger.warning("drkg.tsv not found — mechanistic explainer unavailable")
            return
        logger.info("Loading drug-gene and gene-disease edges from DRKG ...")
        n_dg = n_gd = n_tr = 0
        with open(DRKG_TSV, encoding="utf-8") as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) != 3:
                    continue
                h, rel, t = p
                if h.startswith("Compound::") and t.startswith("Gene::"):
                    self._dg[h].append((t, rel))
                    n_dg += 1
                elif h.startswith("Gene::") and (
                    t.startswith("Disease::MESH:") or t.startswith("Disease::DOID:")
                ):
                    self._gd[h].append((t, rel))
                    self._disease_genes[t].add(h)
                    self._gene_universe.add(h)
                    n_gd += 1
                elif rel in TREATS_RELATIONS:
                    # Indexed so discovery can exclude already-known indications
                    self._treats[h].add(t)
                    n_tr += 1
        logger.info(f"  Drug-Gene edges: {n_dg:,}  |  Gene-Disease edges: {n_gd:,}"
                    f"  |  Treats edges: {n_tr:,}")
        logger.info(f"  Enrichment universe: {len(self._gene_universe):,} genes "
                    f"across {len(self._disease_genes):,} diseases")
        self.ready = True

    # ------------------------------------------------------------------
    # Discovery  (the inverse of find_paths: enumerate rather than verify)
    # ------------------------------------------------------------------

    def discover_diseases(
        self,
        drug_name: str,
        target_symbols: Optional[List[str]] = None,
        min_bridging_genes: int = 2,
        exclude_known: bool = True,
        max_results: int = 50,
        include_pharmacokinetic: bool = False,
        human_only: bool = True,
        max_pvalue: float = 1.0,
        max_qvalue: float = 0.05,
        max_gene_promiscuity: int = 100,
    ) -> List[Dict]:
        """
        Enumerate every disease reachable from a drug through a bridging gene.

        This is the generative counterpart to find_paths(), which can only confirm
        a drug-disease pair the caller already chose. Here the diseases are the
        output, not the input — an ABC (Swanson) traversal where A→B edges come
        from DrugBank/Hetionet/GNBR and B→C edges are GNBR literature mining, so
        each hit joins findings from papers that need never have cited each other.

        Args:
            drug_name:         drug to search from
            target_symbols:    gene symbols from the drug profile, unioned with the
                               drug's DRKG gene edges. Lets drugs outside the DRKG
                               compound map still be searched via their targets.
            min_bridging_genes: require at least this many independent genes linking
                               drug to disease. 1 is noisy; 2+ is the useful floor.
            exclude_known:     drop diseases with an existing DRKG treats edge, so
                               what remains is genuinely unlinked (the novelty filter)
            max_results:       cap on returned candidates
            include_pharmacokinetic: keep CYP/transporter/carrier edges. Off by
                               default — they generate metabolic coincidences, not
                               therapeutic hypotheses.
            human_only:        drop rodent orthologs (DRKG mixes species; they show
                               up as Title-case symbols like 'Abcb1b')
            max_qvalue:        FDR cutoff on the Benjamini-Hochberg q-value. This is
                               the significance filter. Because one traversal tests
                               every reachable disease, a raw p-value cutoff cannot
                               state a false-discovery rate for the returned list.
            max_pvalue:        optional raw p-value pre-filter, applied before
                               correction. Defaults to 1.0 (inactive) so the
                               uncorrected behaviour is opt-in rather than accidental.
            max_gene_promiscuity: drop bridging genes linked to more than this many
                               diseases. The median gene has 2; INS/TNF/IL6 have
                               300-400 and connect a drug to anything. The
                               hypergeometric corrects for hub *diseases*, not hub
                               *genes*, so this is the complementary control.

        Returns:
            Candidate dicts sorted by q-value, each with disease/disease_name/
            n_bridging_genes/genes/fold_enrichment/p_value/q_value/n_tests/
            specificity/score/is_known.
        """
        if not self.ready:
            logger.warning("Explainer not ready — DRKG not loaded")
            return []

        from ml.rotate_scorer import DRUG_TO_DRKG

        # --- Collect the drug's genes from both available routes ---------
        genes: Dict[str, str] = {}   # gene entity → best drug-gene relation
        drug_entity = DRUG_TO_DRKG.get(drug_name.lower().strip())
        if drug_entity:
            for gene, rel in self._dg.get(drug_entity, []):
                if not include_pharmacokinetic and rel not in PHARMACODYNAMIC_DG_RELATIONS:
                    continue
                prev = genes.get(gene)
                if prev is None or _rel_priority(rel, DG_PRIORITY) < _rel_priority(prev, DG_PRIORITY):
                    genes[gene] = rel

        for symbol in (target_symbols or []):
            gene_entity = resolve_gene_symbol(symbol)
            if gene_entity and gene_entity not in genes:
                genes[gene_entity] = "DRUGBANK::target::Compound:Gene"

        if human_only:
            genes = {g: r for g, r in genes.items() if _is_human_gene(g)}

        if not include_pharmacokinetic:
            genes = {
                g: r for g, r in genes.items()
                if r == "DRUGBANK::target::Compound:Gene" or not _is_adme_gene(g)
            }

        if max_gene_promiscuity > 0:
            genes = {
                g: r for g, r in genes.items()
                if len({d for d, _ in self._gd.get(g, ())}) <= max_gene_promiscuity
            }

        if not genes:
            logger.warning(f"No DRKG genes found for '{drug_name}' "
                           f"(not in compound map, no resolvable targets)")
            return []

        known = self._treats.get(drug_entity, set()) if drug_entity else set()
        if exclude_known and not drug_entity:
            # Reached here via target_symbols only. Without a DRKG compound ID we
            # cannot look up the drug's existing treats edges, so "novel" is
            # unverified — some hits may already be approved indications.
            logger.warning(
                f"'{drug_name}' has no DRKG compound mapping — novelty filter "
                f"INACTIVE. Candidates are not checked against known indications. "
                f"Add it to DRUG_TO_DRKG in ml/rotate_scorer.py to enable."
            )

        # --- Walk gene → disease and aggregate by disease ----------------
        hits: Dict[str, Dict] = {}
        for gene, dg_rel in genes.items():
            for disease, gd_rel in self._gd.get(gene, []):
                hit = hits.setdefault(disease, {
                    "disease": disease,
                    "genes": [],
                    "best_dg_priority": len(DG_PRIORITY),
                    "best_gd_priority": len(GD_PRIORITY),
                })
                hit["genes"].append({
                    "gene": gene,
                    "gene_label": gene_label(gene),
                    "drug_action": relation_label(dg_rel),
                    "disease_action": relation_label(gd_rel),
                })
                hit["best_dg_priority"] = min(hit["best_dg_priority"],
                                              _rel_priority(dg_rel, DG_PRIORITY))
                hit["best_gd_priority"] = min(hit["best_gd_priority"],
                                              _rel_priority(gd_rel, GD_PRIORITY))

        # --- Filter and score --------------------------------------------
        # Raw overlap count is not usable on its own: a disease with 3,000
        # associated genes collects hits from every drug. We test each overlap
        # against what chance would give for a disease of that size.
        universe = len(self._gene_universe)
        drug_genes_in_universe = len([g for g in genes if g in self._gene_universe])

        # --- Pass 1: build the test family ------------------------------------
        # Every disease we actually run a hypergeometric test on belongs to the
        # family, INCLUDING the drug's known indications. Dropping those before
        # correction would make the number of tests depend on how well studied
        # the drug already is, which would make q-values incomparable between
        # drugs. exclude_known is applied in pass 3 instead.
        family = []
        for disease, hit in hits.items():
            n_genes = len({g["gene"] for g in hit["genes"]})
            if n_genes < min_bridging_genes:
                continue
            if disease in NON_DISEASE_NODES:
                continue

            disease_gene_count = len(self._disease_genes.get(disease, ()))
            p_value = hypergeometric_sf(
                k=n_genes, N=universe, K=disease_gene_count, n=drug_genes_in_universe
            )
            family.append((disease, hit, n_genes, disease_gene_count, p_value))

        n_tests = len(family)

        # --- Pass 2: Benjamini-Hochberg over the whole family -----------------
        qvalues = benjamini_hochberg([f[4] for f in family])

        # --- Pass 3: filter and build candidates ------------------------------
        candidates = []
        for (disease, hit, n_genes, disease_gene_count, p_value), q_value in zip(family, qvalues):
            if p_value > max_pvalue:
                continue
            if q_value > max_qvalue:
                continue
            is_known = disease in known
            if exclude_known and is_known:
                continue

            expected = (drug_genes_in_universe * disease_gene_count / universe) if universe else 0.0
            fold = (n_genes / expected) if expected > 0 else 0.0

            # Relation specificity breaks ties between equally significant hits.
            specificity = (
                (1.0 - hit["best_dg_priority"] / len(DG_PRIORITY)) * 0.5
                + (1.0 - hit["best_gd_priority"] / len(GD_PRIORITY)) * 0.5
            )
            # max() guards the p == 0.0 underflow that the summation in
            # hypergeometric_sf can produce for very strong enrichments.
            score = -math.log10(max(q_value, 1e-300)) + specificity

            candidates.append({
                "disease": disease,
                "disease_name": disease_name(disease),
                "n_bridging_genes": n_genes,
                "disease_gene_count": disease_gene_count,
                "expected_overlap": round(expected, 2),
                "fold_enrichment": round(fold, 1),
                "p_value": p_value,
                "q_value": q_value,
                "n_tests": n_tests,
                "specificity": round(specificity, 4),
                # genes[] is capped for display; the full symbol list is what
                # downstream validation needs so a candidate is judged against
                # every gene that produced it, not just the first five.
                "genes": hit["genes"][:5],
                "bridging_gene_symbols": sorted({
                    g["gene_label"].split(" (")[0].strip()
                    for g in hit["genes"]
                    if not g["gene_label"].startswith(("Gene:", "["))
                }),
                "score": round(score, 3),
                "is_known": is_known,
                "source": "kg_abc",
            })

        # Total order: q, then p, then evidence weight, then name as the final
        # deterministic tiebreak. Never rank on the squashed display score.
        candidates.sort(key=lambda c: (
            c["q_value"], c["p_value"], -c["fold_enrichment"],
            -c["n_bridging_genes"], -c["specificity"], c["disease_name"],
        ))
        logger.info(
            f"ABC discovery for '{drug_name}': {len(genes)} genes "
            f"({drug_genes_in_universe} in universe) → {len(hits)} diseases reached "
            f"→ {n_tests} tested → {len(candidates)} significant "
            f"(BH q<={max_qvalue}, min_genes={min_bridging_genes}, "
            f"exclude_known={exclude_known})"
        )
        return candidates[:max_results]

    # ------------------------------------------------------------------
    # Path finding
    # ------------------------------------------------------------------

    def find_paths(
        self,
        drug_entity: str,       # e.g. "Compound::DB00199"
        disease_entity: str,    # e.g. "Disease::MESH:D003550"
        max_paths: int = 5,
    ) -> List[Dict]:
        """
        Return up to max_paths mechanistic path dicts, ranked by specificity.
        Each dict: {gene, gene_label, drug_rel, disease_rel, drug_action, disease_action}
        """
        if not self.ready:
            return []

        drug_genes: Dict[str, str] = {}   # gene_entity → best drug-gene relation
        for gene, rel in self._dg.get(drug_entity, []):
            existing = drug_genes.get(gene)
            if existing is None or _rel_priority(rel, DG_PRIORITY) < _rel_priority(existing, DG_PRIORITY):
                drug_genes[gene] = rel

        paths = []
        for gene, dg_rel in drug_genes.items():
            for dis, gd_rel in self._gd.get(gene, []):
                if dis == disease_entity:
                    gid = gene.replace("Gene::", "")
                    resolved = gid in GENE_INFO
                    paths.append({
                        "gene":           gene,
                        "gene_label":     gene_label(gene),
                        "drug_rel":       dg_rel,
                        "disease_rel":    gd_rel,
                        "drug_action":    relation_label(dg_rel),
                        "disease_action": relation_label(gd_rel),
                        "dg_priority":    _rel_priority(dg_rel, DG_PRIORITY),
                        "gd_priority":    _rel_priority(gd_rel, GD_PRIORITY),
                        "resolved":       resolved,
                    })

        # Sort: resolved genes first, then by relation specificity
        paths.sort(key=lambda p: (not p["resolved"], p["dg_priority"], p["gd_priority"]))
        return paths[:max_paths]

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def explain(
        self,
        drug_name: str,
        disease_name: str,
        drug_entity: Optional[str] = None,
        disease_entity: Optional[str] = None,
        max_paths: int = 5,
    ) -> Dict:
        """
        Full explanation dict with formatted chain and raw paths.
        Returns {chain_text, paths, drug, disease, n_paths}.
        """
        from ml.rotate_scorer import DRUG_TO_DRKG, DISEASE_TO_DRKG

        if drug_entity is None:
            drug_entity = DRUG_TO_DRKG.get(drug_name.lower().strip())
        if disease_entity is None:
            disease_entity = DISEASE_TO_DRKG.get(disease_name.lower().strip())

        if not drug_entity or not disease_entity:
            return {
                "chain_text": f"  No DRKG entity mapping for '{drug_name}' or '{disease_name}'.",
                "paths": [], "drug": drug_name, "disease": disease_name, "n_paths": 0,
            }

        paths = self.find_paths(drug_entity, disease_entity, max_paths=max_paths)

        chain_lines = []
        if not paths:
            chain_lines.append(f"  No direct drug→gene→disease path found in DRKG.")
            chain_lines.append(f"  The KG score reflects embedding-space proximity,")
            chain_lines.append(f"  not an explicitly annotated biological path.")
        else:
            chain_lines.append(
                f"  {len(paths)} mechanistic path(s) found in DRKG "
                f"({drug_entity} → gene → {disease_entity}):\n"
            )
            for i, p in enumerate(paths, 1):
                chain_lines.append(f"  Path {i}:")
                chain_lines.append(f"    {drug_name.title()}")
                chain_lines.append(f"      ↓  {p['drug_action']}")
                chain_lines.append(f"    {p['gene_label']}")
                chain_lines.append(f"      ↓  {p['disease_action']}")
                chain_lines.append(f"    {disease_name.title()}")
                chain_lines.append(f"    [Sources: {_source_tag(p['drug_rel'])} × {_source_tag(p['disease_rel'])}]")
                chain_lines.append("")

        return {
            "chain_text": "\n".join(chain_lines),
            "paths":      paths,
            "drug":       drug_name,
            "disease":    disease_name,
            "drug_entity":    drug_entity,
            "disease_entity": disease_entity,
            "n_paths":    len(paths),
        }

    def top_targets(self, drug_name: str, n: int = 10) -> List[Dict]:
        """Return top n known gene targets for a drug."""
        from ml.rotate_scorer import DRUG_TO_DRKG
        drug_entity = DRUG_TO_DRKG.get(drug_name.lower().strip())
        if not drug_entity or not self.ready:
            return []
        seen: Dict[str, str] = {}
        for gene, rel in self._dg.get(drug_entity, []):
            existing = seen.get(gene)
            if existing is None or _rel_priority(rel, DG_PRIORITY) < _rel_priority(existing, DG_PRIORITY):
                seen[gene] = rel
        rows = sorted(seen.items(), key=lambda x: _rel_priority(x[1], DG_PRIORITY))
        return [
            {"gene": g, "gene_label": gene_label(g), "relation": relation_label(r), "rel_raw": r}
            for g, r in rows[:n]
        ]

    def bridging_diseases(self, drug_name: str, disease_names: List[str]) -> List[Dict]:
        """
        For each disease, find bridging genes and return ranked summary.
        Useful for multi-disease comparison.
        """
        from ml.rotate_scorer import DRUG_TO_DRKG, DISEASE_TO_DRKG
        drug_entity = DRUG_TO_DRKG.get(drug_name.lower().strip())
        if not drug_entity:
            return []
        results = []
        for dis_name in disease_names:
            dis_entity = DISEASE_TO_DRKG.get(dis_name.lower().strip())
            if not dis_entity:
                continue
            paths = self.find_paths(drug_entity, dis_entity, max_paths=3)
            results.append({
                "disease":  dis_name,
                "n_paths":  len(paths),
                "top_gene": paths[0]["gene_label"] if paths else None,
                "top_action": paths[0]["drug_action"] if paths else None,
            })
        results.sort(key=lambda x: -x["n_paths"])
        return results


def _source_tag(rel: str) -> str:
    if rel.startswith("DRUGBANK"):  return "DrugBank"
    if rel.startswith("Hetionet"):  return "Hetionet"
    if rel.startswith("GNBR"):      return "GNBR (literature)"
    if rel.startswith("bioarx"):    return "bioRxiv"
    return rel.split("::")[0]
