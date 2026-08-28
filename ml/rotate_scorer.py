"""
Drug-Disease KG Scorer

Primary:  DRKG pre-trained TransE_l2 embeddings (97k entities, 5.8M triples, 400-dim)
          Score = sigmoid(-||h + r - t||_2 + bias)
          Run scripts/setup_drkg.py to download the embedding files.

Fallback: PyKEEN RotatE trained on agent-derived triples (toy scale, 12-1000 triples)
          Run scripts/setup_ml.py to train.

Terminal: 0.5 neutral score when neither model is available.
"""

import logging
import os
import math
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Drug name → DRKG entity ID
# ---------------------------------------------------------------------------
# Format: "lowercase drug name" -> "Compound::DBXXXXX"
# Source: DrugBank open data, manually curated for repurposing candidates
DRUG_TO_DRKG: Dict[str, str] = {
    # Canonical repurposing candidates (high priority)
    "sildenafil":           "Compound::DB00203",
    "metformin":            "Compound::DB00331",
    "aspirin":              "Compound::DB00945",
    "atorvastatin":         "Compound::DB01076",
    "ibuprofen":            "Compound::DB01050",
    "thalidomide":          "Compound::DB01041",
    "methotrexate":         "Compound::DB00563",
    "gabapentin":           "Compound::DB00996",
    "minoxidil":            "Compound::DB00350",
    "bupropion":            "Compound::DB01156",
    "duloxetine":           "Compound::DB01020",
    "mebendazole":          "Compound::DB00643",
    "niclosamide":          "Compound::DB06811",
    "itraconazole":         "Compound::DB01167",
    "disulfiram":           "Compound::DB00822",
    "fenofibrate":          "Compound::DB01039",
    "auranofin":            "Compound::DB00199",
    "rapamycin":            "Compound::DB00877",
    "sirolimus":            "Compound::DB00877",
    "valproic acid":        "Compound::DB00313",
    "valproate":            "Compound::DB00313",
    "dexamethasone":        "Compound::DB01234",
    "tamoxifen":            "Compound::DB00675",
    "chloroquine":          "Compound::DB00608",
    "hydroxychloroquine":   "Compound::DB01611",
    # Biologics / targeted therapies
    "rituximab":            "Compound::DB00073",
    "imatinib":             "Compound::DB00619",
    "trastuzumab":          "Compound::DB00072",
    "adalimumab":           "Compound::DB00051",
    "infliximab":           "Compound::DB00065",
    "bevacizumab":          "Compound::DB00112",
    "cetuximab":            "Compound::DB00002",
    "pembrolizumab":        "Compound::DB09037",
    "nivolumab":            "Compound::DB09035",
    "sunitinib":            "Compound::DB01268",
    "sorafenib":            "Compound::DB00398",
    "erlotinib":            "Compound::DB00530",
    "gefitinib":            "Compound::DB00317",
    "venetoclax":           "Compound::DB11733",
    "ibrutinib":            "Compound::DB09053",
    "osimertinib":          "Compound::DB09330",
    "crizotinib":           "Compound::DB08865",
    "lenalidomide":         "Compound::DB00480",
    "bortezomib":           "Compound::DB00188",
    "carfilzomib":          "Compound::DB08889",
    "tocilizumab":          "Compound::DB06273",
    "ustekinumab":          "Compound::DB05679",
    # Oncology classics
    "doxorubicin":          "Compound::DB00997",
    "cyclophosphamide":     "Compound::DB00531",
    "cisplatin":            "Compound::DB00515",
    "carboplatin":          "Compound::DB00958",
    "paclitaxel":           "Compound::DB01229",
    "docetaxel":            "Compound::DB01248",
    "gemcitabine":          "Compound::DB00441",
    "fluorouracil":         "Compound::DB00544",
    "5-fluorouracil":       "Compound::DB00544",
    "capecitabine":         "Compound::DB01101",
    "oxaliplatin":          "Compound::DB00526",
    # Cardiology
    "enalapril":            "Compound::DB00584",
    "lisinopril":           "Compound::DB00722",
    "losartan":             "Compound::DB00678",
    "amlodipine":           "Compound::DB00381",
    "carvedilol":           "Compound::DB01136",
    "bisoprolol":           "Compound::DB00612",
    "furosemide":           "Compound::DB00695",
    "spironolactone":       "Compound::DB00421",
    "warfarin":             "Compound::DB00682",
    "apixaban":             "Compound::DB07828",
    "rivaroxaban":          "Compound::DB06228",
    "clopidogrel":          "Compound::DB00758",
    "rosuvastatin":         "Compound::DB01098",
    "simvastatin":          "Compound::DB00641",
    # Diabetes
    "insulin":              "Compound::DB00030",
    "glipizide":            "Compound::DB01067",
    "pioglitazone":         "Compound::DB01132",
    "sitagliptin":          "Compound::DB01261",
    "liraglutide":          "Compound::DB06655",
    "semaglutide":          "Compound::DB13928",
    "empagliflozin":        "Compound::DB09038",
    "dapagliflozin":        "Compound::DB06292",
    # Neurology / psychiatry
    "donepezil":            "Compound::DB00843",
    "memantine":            "Compound::DB01043",
    "levodopa":             "Compound::DB01235",
    "amantadine":           "Compound::DB00915",
    "fluoxetine":           "Compound::DB00472",
    "sertraline":           "Compound::DB01104",
    "quetiapine":           "Compound::DB01224",
    "olanzapine":           "Compound::DB00334",
    "haloperidol":          "Compound::DB00502",
    "lithium":              "Compound::DB01356",
    "valproate sodium":     "Compound::DB00313",
    "carbamazepine":        "Compound::DB00564",
    "lamotrigine":          "Compound::DB00555",
    "phenytoin":            "Compound::DB00252",
    # Immunology / rheumatology
    "leflunomide":          "Compound::DB01097",
    "sulfasalazine":        "Compound::DB00795",
    "azathioprine":         "Compound::DB00993",
    "tacrolimus":           "Compound::DB00864",
    "cyclosporine":         "Compound::DB00091",
    # Antimicrobials
    "acyclovir":            "Compound::DB00787",
    "oseltamivir":          "Compound::DB00198",
    "remdesivir":           "Compound::DB14761",
    "azithromycin":         "Compound::DB00207",
    "ciprofloxacin":        "Compound::DB00537",
    "doxycycline":          "Compound::DB00254",
    "metronidazole":        "Compound::DB00916",
    "vancomycin":           "Compound::DB00512",
    "rifampicin":           "Compound::DB01045",
    "rifampin":             "Compound::DB01045",
    "isoniazid":            "Compound::DB00951",
    "fluconazole":          "Compound::DB00196",
    "ivermectin":           "Compound::DB00602",
    "albendazole":          "Compound::DB00518",
    "praziquantel":         "Compound::DB00177",
    # GI / respiratory / other
    "omeprazole":           "Compound::DB00338",
    "ranitidine":           "Compound::DB00863",
    "ondansetron":          "Compound::DB00904",
    "budesonide":           "Compound::DB01222",
    "colchicine":           "Compound::DB01394",
    "allopurinol":          "Compound::DB00437",
    "alendronate":          "Compound::DB00630",
    "denosumab":            "Compound::DB06643",
    "acetaminophen":        "Compound::DB00316",
    "paracetamol":          "Compound::DB00316",
    "morphine":             "Compound::DB00295",
    "oxycodone":            "Compound::DB00497",
    "tramadol":             "Compound::DB00193",
}

# Disease name → DRKG entity ID
# Format: "lowercase disease name" -> "Disease::MESH:DXXXXXX"
DISEASE_TO_DRKG: Dict[str, str] = {
    "pulmonary arterial hypertension":      "Disease::MESH:D006976",
    "pah":                                  "Disease::MESH:D006976",
    "type 2 diabetes":                      "Disease::MESH:D003924",
    "type 2 diabetes mellitus":             "Disease::MESH:D003924",
    "t2dm":                                 "Disease::MESH:D003924",
    "type 1 diabetes":                      "Disease::MESH:D003922",
    "cardiovascular disease":               "Disease::MESH:D002318",
    "hyperlipidemia":                       "Disease::MESH:D006949",
    "multiple myeloma":                     "Disease::MESH:D009101",
    "rheumatoid arthritis":                 "Disease::MESH:D001172",
    "neuropathic pain":                     "Disease::MESH:D009437",
    "androgenetic alopecia":                "Disease::MESH:D000505",
    "alopecia":                             "Disease::MESH:D000505",
    "smoking cessation":                    "Disease::MESH:D000073812",
    "nicotine dependence":                  "Disease::MESH:D000073812",
    "fibromyalgia":                         "Disease::MESH:D005356",
    "non-hodgkin lymphoma":                 "Disease::MESH:D008228",
    "chronic myeloid leukemia":             "Disease::MESH:D015464",
    "cml":                                  "Disease::MESH:D015464",
    "breast cancer":                        "Disease::MESH:D001943",
    "psoriatic arthritis":                  "Disease::MESH:D015535",
    "crohn's disease":                      "Disease::MESH:D003424",
    "crohns disease":                       "Disease::MESH:D003424",
    "inflammatory bowel disease":           "Disease::MESH:D015212",
    "prostate cancer":                      "Disease::MESH:D011471",
    "colorectal cancer":                    "Disease::MESH:D015179",
    "colon cancer":                         "Disease::MESH:D015179",
    "lung cancer":                          "Disease::MESH:D008175",
    "non-small cell lung cancer":           "Disease::MESH:D002289",
    "nsclc":                                "Disease::MESH:D002289",
    "ovarian cancer":                       "Disease::MESH:D010051",
    "pancreatic cancer":                    "Disease::MESH:D010190",
    "alzheimer's disease":                  "Disease::MESH:D000544",
    "alzheimers disease":                   "Disease::MESH:D000544",
    "parkinson's disease":                  "Disease::MESH:D010300",
    "parkinsons disease":                   "Disease::MESH:D010300",
    "hypertension":                         "Disease::MESH:D006973",
    "diabetes":                             "Disease::MESH:D003920",
    "asthma":                               "Disease::MESH:D001249",
    "tuberculosis":                         "Disease::MESH:D014376",
    "malaria":                              "Disease::MESH:D008288",
    "schizophrenia":                        "Disease::MESH:D012559",
    "bacterial meningitis":                 "Disease::MESH:D016920",
    "benign prostatic hyperplasia":         "Disease::MESH:D011446",
    "bph":                                  "Disease::MESH:D011446",
    "erectile dysfunction":                 "Disease::MESH:D007172",   # DRKG uses D007172 (Impotence)
    "impotence":                            "Disease::MESH:D007172",
    "depression":                           "Disease::MESH:D003866",
    "major depressive disorder":            "Disease::MESH:D003866",
    "heart failure":                        "Disease::MESH:D006333",
    "congestive heart failure":             "Disease::MESH:D006333",
    "atrial fibrillation":                  "Disease::MESH:D001281",
    "stroke":                               "Disease::MESH:D020521",
    "myocardial infarction":                "Disease::MESH:D009203",
    "coronary artery disease":              "Disease::MESH:D003324",
    "cad":                                  "Disease::MESH:D003324",
    "psoriasis":                            "Disease::MESH:D011565",
    "ulcerative colitis":                   "Disease::MESH:D003093",
    "ankylosing spondylitis":               "Disease::MESH:D013167",
    "systemic lupus erythematosus":         "Disease::MESH:D008180",
    "lupus":                                "Disease::MESH:D008180",
    "multiple sclerosis":                   "Disease::MESH:D009103",
    "amyotrophic lateral sclerosis":        "Disease::MESH:D000690",
    "als":                                  "Disease::MESH:D000690",
    "alzheimer disease":                    "Disease::MESH:D000544",
    "epilepsy":                             "Disease::MESH:D004827",
    "anxiety":                              "Disease::MESH:D001008",
    "bipolar disorder":                     "Disease::MESH:D001714",
    "acute lymphoblastic leukemia":         "Disease::MESH:D015220",
    "all":                                  "Disease::MESH:D015220",
    "acute myeloid leukemia":               "Disease::MESH:D015470",
    "aml":                                  "Disease::MESH:D015470",
    "chronic myelogenous leukemia":         "Disease::MESH:D015464",   # alias for CML
    "chronic lymphocytic leukemia":         "Disease::MESH:D015451",
    "cll":                                  "Disease::MESH:D015451",
    "hodgkin lymphoma":                     "Disease::MESH:D006689",
    "hepatocellular carcinoma":             "Disease::MESH:D006528",
    "liver cancer":                         "Disease::MESH:D006528",
    "glioblastoma":                         "Disease::MESH:D005909",
    "melanoma":                             "Disease::MESH:D008545",
    "renal cell carcinoma":                 "Disease::MESH:D002292",
    "kidney cancer":                        "Disease::MESH:D002292",
    "bladder cancer":                       "Disease::MESH:D001749",
    "gastric cancer":                       "Disease::MESH:D013274",
    "stomach cancer":                       "Disease::MESH:D013274",
    "cervical cancer":                      "Disease::MESH:D002583",
    "obesity":                              "Disease::MESH:D009765",
    "metabolic syndrome":                   "Disease::MESH:D024821",
    "nonalcoholic fatty liver disease":     "Disease::MESH:D005234",
    "nafld":                                "Disease::MESH:D005234",
    "cirrhosis":                            "Disease::MESH:D008103",
    "hepatitis b":                          "Disease::MESH:D006509",
    "hepatitis c":                          "Disease::MESH:D006526",
    "hiv":                                  "Disease::MESH:D015658",
    "hiv infection":                        "Disease::MESH:D015658",
    "covid-19":                             "Disease::MESH:D000086382",
    "covid19":                              "Disease::MESH:D000086382",
    "sepsis":                               "Disease::MESH:D018805",
    "chronic obstructive pulmonary disease": "Disease::MESH:D029424",
    "copd":                                 "Disease::MESH:D029424",
    "pulmonary fibrosis":                   "Disease::MESH:D011658",
    "idiopathic pulmonary fibrosis":        "Disease::MESH:D054990",
    "ipf":                                  "Disease::MESH:D054990",
    "scleroderma":                          "Disease::MESH:D012595",
    "gout":                                 "Disease::MESH:D006073",
    "osteoarthritis":                       "Disease::MESH:D010003",
    "osteoporosis":                         "Disease::MESH:D010024",
    "polycystic ovary syndrome":            "Disease::MESH:D011085",
    "pcos":                                 "Disease::MESH:D011085",
    "anemia":                               "Disease::MESH:D000740",
    "sickle cell disease":                  "Disease::MESH:D000755",
    "cystic fibrosis":                      "Disease::MESH:D003550",
    "migraine":                             "Disease::MESH:D008881",
    "insomnia":                             "Disease::MESH:D007319",
    "adhd":                                 "Disease::MESH:D001289",
    "autism spectrum disorder":             "Disease::MESH:D000067877",
    "autism":                               "Disease::MESH:D000067877",
    "alcohol use disorder":                 "Disease::MESH:D000437",
    "opioid use disorder":                  "Disease::MESH:D009293",
    "duchenne muscular dystrophy":          "Disease::MESH:D020388",
    "myasthenia gravis":                    "Disease::MESH:D009157",
    "peripheral neuropathy":                "Disease::MESH:D010523",
    "wilson's disease":                     "Disease::MESH:D006527",
    "wilson disease":                       "Disease::MESH:D006527",
    "hepatolenticular degeneration":        "Disease::MESH:D006527",
    # Rare neurological
    "huntington's disease":                 "Disease::MESH:D006816",
    "huntington disease":                   "Disease::MESH:D006816",
    "huntingtons disease":                  "Disease::MESH:D006816",
    "friedreich ataxia":                    "Disease::MESH:D005621",
    "friedreich's ataxia":                  "Disease::MESH:D005621",
    "friedreich's ataxia":                  "Disease::MESH:D005621",
    "marfan syndrome":                      "Disease::MESH:D008382",
    # Rare metabolic / lysosomal
    "gaucher disease":                      "Disease::MESH:D005776",
    "gaucher's disease":                    "Disease::MESH:D005776",
    "niemann-pick disease":                 "Disease::MESH:D009542",
    "niemann pick disease":                 "Disease::MESH:D009542",
    "pompe disease":                        "Disease::MESH:D006009",
    "glycogen storage disease type ii":     "Disease::MESH:D006009",
    # Rare genetic / developmental
    "tuberous sclerosis":                   "Disease::MESH:D014402",
    "tuberous sclerosis complex":           "Disease::MESH:D014402",
    "tsc":                                  "Disease::MESH:D014402",
    "progeria":                             "Disease::MESH:D011371",
    "hutchinson-gilford progeria":          "Disease::MESH:D011371",
    "bloom syndrome":                       "Disease::MESH:D001764",
    # Rare endocrine
    "hypopituitarism":                      "Disease::MESH:D007021",
    # Rare cancer-adjacent
    "systemic mastocytosis":                "Disease::MESH:D034721",
    "chronic kidney disease":               "Disease::MESH:D051436",
    "ckd":                                  "Disease::MESH:D051436",
    "glaucoma":                             "Disease::MESH:D005901",
    "macular degeneration":                 "Disease::MESH:D008268",
    "diabetic retinopathy":                 "Disease::MESH:D003930",
}


# ---------------------------------------------------------------------------
# DRKG TransE_l2 Scorer (Phase 1 — primary path)
# ---------------------------------------------------------------------------

class DRKGScorer:
    """
    Scores drug-disease pairs using DRKG pre-trained TransE_l2 embeddings.

    DRKG (Ioannidis et al., 2020):
      - 97,238 entities  (drugs, diseases, genes, pathways, side effects)
      - 5,874,261 triples from 13 databases (DrugBank, Hetionet, GNBR, STRING, ...)
      - 107 relation types; embedding dim = 400 (TransE_l2)

    Scoring: score(h,r,t) = sigmoid(-||h + r - t||_2 + BIAS)
    where BIAS calibrates the transition distance to a [0,1] score.
    """

    # Relations that encode "drug treats disease" — verified against relations.tsv
    TREATS_RELATIONS = [
        "DRUGBANK::treats::Compound:Disease",   # relation index 24
        "GNBR::T::Compound:Disease",            # relation index 35
        "Hetionet::CtD::Compound:Disease",      # relation index 68
    ]

    def __init__(self, drkg_dir: str = "./data/drkg"):
        self.drkg_dir = drkg_dir
        self.entity_emb = None      # np.ndarray (97238, 400)
        self.relation_emb = None    # np.ndarray (107,  400)
        self.entity_to_id: Dict[str, int] = {}
        self.relation_to_id: Dict[str, int] = {}
        self.available = False
        self._score_bias = 10.0     # calibrated so median treat-distance → ~0.6
        self._try_load()

    def _try_load(self) -> None:
        entity_npy = os.path.join(self.drkg_dir, "DRKG_TransE_l2_entity.npy")
        if os.path.exists(entity_npy):
            try:
                self._load_drkg()
            except Exception as e:
                logger.warning(f"DRKG load failed: {e}")

    def _load_drkg(self) -> None:
        import numpy as np
        d = self.drkg_dir

        self.entity_emb   = np.load(os.path.join(d, "DRKG_TransE_l2_entity.npy"))
        self.relation_emb = np.load(os.path.join(d, "DRKG_TransE_l2_relation.npy"))

        # entities.tsv:  "entity_name\tindex"
        with open(os.path.join(d, "entities.tsv"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    name, idx = parts
                    self.entity_to_id[name] = int(idx)

        # relations.tsv: "relation_name\tindex"
        with open(os.path.join(d, "relations.tsv"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    name, idx = parts
                    self.relation_to_id[name] = int(idx)

        self.available = True
        logger.info(
            f"DRKG loaded: {len(self.entity_to_id)} entities, "
            f"{len(self.relation_to_id)} relations, "
            f"emb_dim={self.entity_emb.shape[1]}"
        )

    # ------------------------------------------------------------------
    # Name resolution
    # ------------------------------------------------------------------

    def _resolve_drug(self, drug_name: str) -> Optional[str]:
        """Map a drug name to its DRKG entity key."""
        key = drug_name.lower().strip()
        drkg_key = DRUG_TO_DRKG.get(key)
        if drkg_key and drkg_key in self.entity_to_id:
            return drkg_key
        # Fallback: fuzzy prefix match against Compound entities
        for ename in self.entity_to_id:
            if ename.startswith("Compound::DB") and key in ename.lower():
                return ename
        return None

    def _resolve_disease(self, disease_name: str) -> Optional[str]:
        """Map a disease name to its DRKG entity key."""
        key = disease_name.lower().strip()
        drkg_key = DISEASE_TO_DRKG.get(key)
        if drkg_key and drkg_key in self.entity_to_id:
            return drkg_key

        # The hand-typed DISEASE_TO_DRKG above covers ~151 names; the generated
        # map covers ~49k names and synonyms across all 4,765 DRKG diseases.
        # Without this, most pairs are judged out-of-vocab and the real TransE
        # score is silently replaced by the 0.5 fallback.
        try:
            from ml.mechanistic_explainer import resolve_disease as _resolve_generated
            generated = _resolve_generated(disease_name)
            if generated and generated in self.entity_to_id:
                return generated
        except Exception:
            pass

        # Fallback: fuzzy prefix match
        for ename in self.entity_to_id:
            if ename.startswith("Disease::") and key in ename.lower():
                return ename
        return None

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _transE_score(self, h_id: int, r_id: int, t_id: int) -> float:
        """TransE_l2: score = sigmoid(-||h + r - t||_2 + BIAS)."""
        import numpy as np
        h = self.entity_emb[h_id]
        r = self.relation_emb[r_id]
        t = self.entity_emb[t_id]
        dist = float(np.linalg.norm(h + r - t))
        return 1.0 / (1.0 + math.exp(dist - self._score_bias))

    def score(self, drug: str, disease: str) -> float:
        """Return a [0,1] repurposing score for (drug, disease)."""
        if not self.available:
            return 0.5
        drug_entity    = self._resolve_drug(drug)
        disease_entity = self._resolve_disease(disease)
        if drug_entity is None or disease_entity is None:
            return 0.5

        h_id = self.entity_to_id[drug_entity]
        t_id = self.entity_to_id[disease_entity]

        scores = []
        for rel_name in self.TREATS_RELATIONS:
            if rel_name in self.relation_to_id:
                r_id = self.relation_to_id[rel_name]
                scores.append(self._transE_score(h_id, r_id, t_id))

        return float(max(scores)) if scores else 0.5

    def in_vocab(self, drug: str, disease: str) -> bool:
        """True when both entities are resolvable in DRKG."""
        return (self.available
                and self._resolve_drug(drug) is not None
                and self._resolve_disease(disease) is not None)


# ---------------------------------------------------------------------------
# PyKEEN RotatE Scorer (Phase 1 fallback)
# ---------------------------------------------------------------------------

class RotateScorer:
    """
    PyKEEN-trained RotatE on agent-derived triples.
    Toy scale (12–1000 triples) — used when DRKG embeddings are unavailable.
    Run scripts/setup_ml.py to train.
    """

    def __init__(self, embedding_dim: int = 128,
                 model_path: str = "./data/rotate_model"):
        self.embedding_dim = embedding_dim
        self.model_path = model_path
        self.model = None
        self.available = False
        self.entity_to_id: Dict[str, int] = {}
        self.relation_to_id: Dict[str, int] = {}
        self._try_load()

    def _try_load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        try:
            self.load()
        except Exception as e:
            logger.warning(f"RotatE model load failed: {e}")

    # ------------------------------------------------------------------
    # Training helper
    # ------------------------------------------------------------------

    def build_triples_from_agents(
        self, agent_results_list: List[Dict]
    ) -> List[Tuple[str, str, str]]:
        triples: List[Tuple[str, str, str]] = []
        for job in agent_results_list:
            drug    = job.get("drug", "unknown_drug")
            disease = job.get("indication", "unknown_disease")
            agents  = job.get("agent_results", {})

            clinical = agents.get("clinical", {})
            for trial in clinical.get("trials", []):
                phase = trial.get("phase", 0) if isinstance(trial, dict) else 0
                if float(phase) >= 3:
                    triples.append((drug, "treats", disease))
                    break

            molecular = agents.get("molecular", {})
            for target in molecular.get("overlapping_targets", []):
                triples.append((drug, "targets", str(target)))
            for gene in molecular.get("disease_genes", []):
                triples.append((str(gene), "associated_with", disease))

        return list(set(triples))

    def train(self, triples: List[Tuple[str, str, str]],
              epochs: int = 100) -> None:
        try:
            from pykeen.triples import TriplesFactory
            from pykeen.pipeline import pipeline
        except ImportError:
            raise ImportError("pykeen not installed: pip install pykeen")

        if not triples:
            logger.warning("No triples provided — skipping RotatE training.")
            return

        import numpy as np
        arr = np.array([[t[0], t[1], t[2]] for t in triples], dtype=str)
        tf  = TriplesFactory.from_labeled_triples(triples=arr)
        self.entity_to_id   = {e: int(i) for e, i in tf.entity_to_id.items()}
        self.relation_to_id = {r: int(i) for r, i in tf.relation_to_id.items()}

        try:
            train_tf, test_tf = tf.split([0.8, 0.2], random_state=42)
        except Exception:
            train_tf, test_tf = tf, tf

        result = pipeline(
            training=train_tf,
            testing=test_tf,
            model="RotatE",
            model_kwargs={"embedding_dim": self.embedding_dim},
            training_kwargs={"num_epochs": epochs},
            random_seed=42,
        )
        self.model     = result.model
        self.available = True
        self.save()
        logger.info(
            f"RotatE trained on {len(triples)} triples, "
            f"saved to '{self.model_path}'"
        )

    def score(self, drug: str, disease: str) -> float:
        if not self.available or self.model is None:
            return 0.5
        try:
            import torch
            if drug not in self.entity_to_id or disease not in self.entity_to_id:
                return 0.5
            if "treats" not in self.relation_to_id:
                return 0.5

            h = torch.tensor([self.entity_to_id[drug]])
            r = torch.tensor([self.relation_to_id["treats"]])
            t = torch.tensor([self.entity_to_id[disease]])

            with torch.no_grad():
                raw = self.model.score_hrt(torch.stack([h, r, t], dim=1))
                raw_val = float(raw.squeeze())
            return 1.0 / (1.0 + math.exp(-raw_val))
        except Exception as e:
            logger.warning(f"RotatE scoring failed ({drug}, {disease}): {e}")
            return 0.5

    def save(self) -> None:
        try:
            import torch
            os.makedirs(self.model_path, exist_ok=True)
            torch.save({
                "model":          self.model,
                "entity_to_id":   self.entity_to_id,
                "relation_to_id": self.relation_to_id,
                "embedding_dim":  self.embedding_dim,
            }, os.path.join(self.model_path, "rotate_checkpoint.pt"))
        except Exception as e:
            logger.warning(f"RotatE save failed: {e}")

    def load(self) -> None:
        try:
            import torch
            ckpt = torch.load(
                os.path.join(self.model_path, "rotate_checkpoint.pt"),
                map_location="cpu",
                weights_only=False,
            )
            self.entity_to_id   = ckpt.get("entity_to_id",   {})
            self.relation_to_id = ckpt.get("relation_to_id", {})
            self.embedding_dim  = ckpt.get("embedding_dim",  self.embedding_dim)
            self.model          = ckpt.get("model")
            self.available      = bool(self.entity_to_id) and self.model is not None
            logger.info(
                f"RotatE loaded: {len(self.entity_to_id)} entities, "
                f"model={'ok' if self.model else 'missing'}"
            )
        except Exception as e:
            raise RuntimeError(f"RotatE load failed: {e}")
