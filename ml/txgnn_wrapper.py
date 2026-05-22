"""
TxGNN Wrapper — Phase 2

Real integration with the Harvard Zitnik Lab TxGNN foundation model.
TxGNN is a zero-shot GNN trained on PrimeKG (129k nodes, 4M edges) for
drug repurposing across 17,080 diseases.

Installation:
    pip install txgnn

Weights (~2 GB): download via the Harvard Dataverse link provided in
    https://github.com/mims-harvard/TxGNN
Place in ./data/txgnn_weights/ and call setup:
    python scripts/setup_txgnn.py

Falls back to 0.5 if the package or weights are unavailable.
"""

import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# DrugBank ID aliases — TxGNN indexes drugs by DrugBank ID
_DRUG_TO_DB: Dict[str, str] = {
    "sildenafil":           "DB00203",
    "metformin":            "Compound::drugbank:DB00331",   # full DRKG-style
    "aspirin":              "DB00945",
    "atorvastatin":         "DB01076",
    "ibuprofen":            "DB01050",
    "thalidomide":          "DB01041",
    "methotrexate":         "DB00563",
    "gabapentin":           "DB00996",
    "minoxidil":            "DB00350",
    "bupropion":            "DB01156",
    "duloxetine":           "DB01020",
    "mebendazole":          "DB00643",
    "niclosamide":          "DB06811",
    "itraconazole":         "DB01167",
    "disulfiram":           "DB00822",
    "fenofibrate":          "DB01039",
    "auranofin":            "DB00199",
    "rapamycin":            "DB00877",
    "sirolimus":            "DB00877",
    "valproic acid":        "DB00313",
    "rituximab":            "DB00073",
    "imatinib":             "DB00619",
    "trastuzumab":          "DB00072",
    "adalimumab":           "DB00051",
    "infliximab":           "DB00065",
    "dexamethasone":        "DB01234",
    "tamoxifen":            "DB00675",
    "chloroquine":          "DB00608",
    "hydroxychloroquine":   "DB01611",
    "sunitinib":            "DB01268",
    "sorafenib":            "DB00398",
    "erlotinib":            "DB00530",
    "venetoclax":           "DB11733",
    "ibrutinib":            "DB09053",
    "remdesivir":           "DB14761",
    "ivermectin":           "DB00602",
    "colchicine":           "DB01394",
    "spironolactone":       "DB00421",
    "metformin":            "DB00331",
}

# OMIM / MONDO disease aliases — TxGNN uses disease ontology IDs
_DISEASE_TO_OMIM: Dict[str, str] = {
    "pulmonary arterial hypertension":      "MONDO:0015924",
    "type 2 diabetes":                      "MONDO:0005148",
    "type 2 diabetes mellitus":             "MONDO:0005148",
    "breast cancer":                        "MONDO:0007254",
    "prostate cancer":                      "MONDO:0008315",
    "colorectal cancer":                    "MONDO:0005575",
    "lung cancer":                          "MONDO:0008903",
    "non-small cell lung cancer":           "MONDO:0005233",
    "multiple myeloma":                     "MONDO:0009693",
    "rheumatoid arthritis":                 "MONDO:0008383",
    "alzheimer's disease":                  "MONDO:0004975",
    "alzheimers disease":                   "MONDO:0004975",
    "parkinson's disease":                  "MONDO:0005180",
    "parkinsons disease":                   "MONDO:0005180",
    "hypertension":                         "MONDO:0004979",
    "chronic myeloid leukemia":             "MONDO:0011996",
    "crohn's disease":                      "MONDO:0005011",
    "crohns disease":                       "MONDO:0005011",
    "multiple sclerosis":                   "MONDO:0005301",
    "heart failure":                        "MONDO:0005009",
    "ovarian cancer":                       "MONDO:0006046",
    "pancreatic cancer":                    "MONDO:0006047",
    "melanoma":                             "MONDO:0005012",
    "glioblastoma":                         "MONDO:0018177",
    "hepatocellular carcinoma":             "MONDO:0007256",
    "acute myeloid leukemia":               "MONDO:0018874",
    "chronic lymphocytic leukemia":         "MONDO:0004948",
    "inflammatory bowel disease":           "MONDO:0005265",
    "ulcerative colitis":                   "MONDO:0005101",
    "psoriasis":                            "MONDO:0005083",
    "psoriatic arthritis":                  "MONDO:0011890",
    "systemic lupus erythematosus":         "MONDO:0007263",
    "lupus":                                "MONDO:0007263",
    "amyotrophic lateral sclerosis":        "MONDO:0004976",
    "als":                                  "MONDO:0004976",
    "non-hodgkin lymphoma":                 "MONDO:0018908",
    "fibromyalgia":                         "MONDO:0005546",
    "obesity":                              "MONDO:0011122",
    "asthma":                               "MONDO:0004979",
    "copd":                                 "MONDO:0005002",
    "chronic obstructive pulmonary disease": "MONDO:0005002",
}


class TxGNNWrapper:
    """
    Zero-shot drug repurposing via TxGNN (Zitnik Lab, Harvard).

    predict(drug, disease) -> float [0,1]:
      Tries in order:
        1. TxGNN pretrained model (if installed + weights present)
        2. 0.5 fallback
    """

    def __init__(self, weights_path: str = "./data/txgnn_weights"):
        self.weights_path = weights_path
        self.model = None
        self.available = False
        self._drug_scores_cache: Dict[str, Dict[str, float]] = {}
        self._try_load()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _try_load(self) -> None:
        try:
            import txgnn  # noqa: F401
        except ImportError:
            logger.warning(
                "TxGNN not installed. Run: pip install txgnn  "
                "(then scripts/setup_txgnn.py for weights). Using 0.5 fallback."
            )
            return

        if (not os.path.exists(self.weights_path)
                or not os.listdir(self.weights_path)):
            logger.warning(
                f"TxGNN weights not found at '{self.weights_path}'. "
                "Run scripts/setup_txgnn.py. Using 0.5 fallback."
            )
            return

        try:
            from txgnn import TxGNN, TxData
            data_obj = TxData(data_folder_path=self.weights_path)
            data_obj.prepare_split(split="full_data", seed=42,
                                   no_kg=False)
            self.model = TxGNN(
                data=data_obj,
                weight_bias_track=False,
                proj_name="TxGNN_repurposing",
                exp_name="inference",
            )
            self.model.load_pretrained(self.weights_path)
            self.available = True
            logger.info("TxGNN model loaded successfully.")
        except Exception as e:
            logger.warning(f"TxGNN load failed: {e}. Using 0.5 fallback.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _get_drug_id(self, drug_name: str) -> Optional[str]:
        key = drug_name.lower().strip()
        raw = _DRUG_TO_DB.get(key, "")
        # Strip any Compound::drugbank: prefix if present
        if "::" in raw:
            raw = raw.rsplit(":", 1)[-1]
        return raw if raw else drug_name  # TxGNN sometimes accepts drug name directly

    def _get_disease_id(self, disease_name: str) -> str:
        return _DISEASE_TO_OMIM.get(disease_name.lower().strip(), disease_name)

    def _fetch_disease_topk(self, disease_name: str, topk: int = 200) -> Dict[str, float]:
        """
        Query TxGNN for top-k drugs for a disease and return a name→score dict.
        Results are cached per disease to avoid redundant queries.
        """
        if disease_name in self._drug_scores_cache:
            return self._drug_scores_cache[disease_name]

        try:
            disease_id = self._get_disease_id(disease_name)
            # TxGNN's predict_disease_head returns a DataFrame or dict
            result = self.model.predict_disease_head(disease_id, relation="indication",
                                                     topk=topk)
            scores: Dict[str, float] = {}

            if hasattr(result, "iterrows"):  # pandas DataFrame
                for _, row in result.iterrows():
                    name = str(row.get("drug_name", row.get("name", ""))).lower()
                    dbid = str(row.get("drug_id", row.get("drugbank_id", ""))).upper()
                    val  = float(row.get("score", 0.5))
                    if name:
                        scores[name] = val
                    if dbid:
                        scores[dbid] = val
            elif isinstance(result, (list, dict)):
                items = result if isinstance(result, list) else list(result.items())
                for item in items:
                    if isinstance(item, dict):
                        name = str(item.get("drug_name", item.get("name", ""))).lower()
                        val  = float(item.get("score", 0.5))
                        scores[name] = val
                    elif isinstance(item, (list, tuple)) and len(item) == 2:
                        scores[str(item[0]).lower()] = float(item[1])

            self._drug_scores_cache[disease_name] = scores
            return scores

        except Exception as e:
            logger.warning(f"TxGNN disease query failed ({disease_name}): {e}")
            return {}

    def predict(self, drug_name: str, disease_name: str) -> float:
        """Return a [0,1] repurposing score (0.5 = unknown/fallback)."""
        if not self.available:
            return 0.5

        try:
            # Strategy 1: disease→topk lookup (most reliable)
            disease_scores = self._fetch_disease_topk(disease_name)
            if disease_scores:
                drug_lower = drug_name.lower()
                drug_db    = (self._get_drug_id(drug_name) or "").upper()

                if drug_lower in disease_scores:
                    return max(0.0, min(1.0, disease_scores[drug_lower]))
                if drug_db and drug_db in disease_scores:
                    return max(0.0, min(1.0, disease_scores[drug_db]))

            # Strategy 2: direct pair scoring
            try:
                drug_id    = self._get_drug_id(drug_name)
                disease_id = self._get_disease_id(disease_name)
                raw = self.model.predict_drug_disease(
                    drug_id, disease_id, relation="indication"
                )
                if isinstance(raw, (int, float)):
                    return max(0.0, min(1.0, float(raw)))
            except Exception:
                pass

            return 0.3   # drug not in top-k but model ran → likely poor match

        except Exception as e:
            logger.warning(f"TxGNN predict failed ({drug_name}, {disease_name}): {e}")
            return 0.5

    def predict_batch(self, drug_name: str,
                      disease_list: List[str]) -> Dict[str, float]:
        if not self.available:
            return {d: 0.5 for d in disease_list}
        return {d: self.predict(drug_name, d) for d in disease_list}

    def top_diseases_for_drug(self, drug_name: str,
                              topk: int = 20) -> List[Dict]:
        """Return top-k predicted diseases for a drug (zero-shot scan)."""
        if not self.available:
            return []
        try:
            drug_id = self._get_drug_id(drug_name)
            result  = self.model.predict_drug_head(
                drug_id, relation="indication", topk=topk
            )
            if hasattr(result, "to_dict"):
                return result.to_dict(orient="records")
            return list(result) if isinstance(result, list) else []
        except Exception as e:
            logger.warning(f"TxGNN top_diseases failed ({drug_name}): {e}")
            return []

    @staticmethod
    def print_setup_instructions(path: str = "./data/txgnn_weights") -> None:
        print(
            "\nTo install TxGNN and download weights:\n"
            "  pip install txgnn\n"
            "  python scripts/setup_txgnn.py\n\n"
            "Weights (~2 GB) are downloaded from Harvard Dataverse.\n"
            f"They will be placed in: {path}\n"
            "See: https://github.com/mims-harvard/TxGNN for details.\n"
        )
