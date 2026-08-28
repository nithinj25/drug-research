import random
import logging
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]  # agent_only/
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from ml.ml_scoring_layer import MLScoringLayer

logger = logging.getLogger(__name__)


class TrainingDataGenerator:
    """
    Generates training data for the XGBoost meta-learner.

    WARNING: the feature vectors are mock (see generate_mock_features) — the agents
    are never run. Anything trained here is quarantined by META_LEARNER_TRUSTED in
    ml/ml_scoring_layer.py and cannot affect a reported score. Replace the mock
    generator with a real agent harvest to make the meta-learner usable.

    The meta-learner is trained on exactly 5 agent-derived features:
      [clinical_score, safety_score, literature_score, molecular_score, patent_score]

    ML model scores (TxGNN, RotatE, HGTDR) are NOT included — they are blended
    in separately at inference time only when genuinely available (not 0.5 fallbacks).
    This keeps training/inference aligned regardless of which models are installed.
    """

    KNOWN_POSITIVES = [
        ("sildenafil", "pulmonary arterial hypertension"),
        ("metformin", "type 2 diabetes"),
        ("aspirin", "cardiovascular disease"),
        ("atorvastatin", "hyperlipidemia"),
        ("thalidomide", "multiple myeloma"),
        ("methotrexate", "rheumatoid arthritis"),
        ("gabapentin", "neuropathic pain"),
        ("minoxidil", "androgenetic alopecia"),
        ("bupropion", "smoking cessation"),
        ("duloxetine", "fibromyalgia"),
        ("rituximab", "non-hodgkin lymphoma"),
        ("imatinib", "chronic myeloid leukemia"),
        ("trastuzumab", "breast cancer"),
        ("adalimumab", "psoriatic arthritis"),
        ("infliximab", "crohn's disease"),
    ]

    KNOWN_NEGATIVES = [
        ("metformin", "bacterial meningitis"),
        ("aspirin", "schizophrenia"),
        ("sildenafil", "tuberculosis"),
        ("atorvastatin", "malaria"),
        ("ibuprofen", "multiple myeloma"),
        ("gabapentin", "type 2 diabetes"),
        ("minoxidil", "tuberculosis"),
        ("duloxetine", "malaria"),
        ("bupropion", "bacterial meningitis"),
        ("thalidomide", "hypertension"),
    ]

    def __init__(self, master_agent=None):
        self.master_agent = master_agent
        self.ml_layer = MLScoringLayer()

    def generate_mock_features(self, drug: str, disease: str, label: int) -> dict:
        """
        Generate a MOCK 5-feature [clinical, safety, literature, molecular, patent]
        vector. No agent is run — every value is drawn from a range picked by the
        label, so the classes are separable by construction.

        A meta-learner fitted on this cannot score real candidates; see
        META_LEARNER_TRUSTED in ml/ml_scoring_layer.py and REPORT.md §6.11.
        """
        rng = random.Random(hash(drug + disease) & 0x7FFFFFFF)

        if label == 1:
            clinical   = rng.uniform(0.40, 1.00)
            safety     = rng.uniform(0.60, 1.00)
            literature = rng.uniform(0.50, 0.90)
            molecular  = rng.uniform(0.20, 0.80)
            patent     = rng.uniform(0.70, 1.00)
        else:
            clinical   = rng.uniform(0.00, 0.30)
            safety     = rng.uniform(0.30, 0.70)
            literature = rng.uniform(0.10, 0.40)
            molecular  = rng.uniform(0.00, 0.15)
            patent     = rng.uniform(0.50, 1.00)

        return {
            'features': [clinical, safety, literature, molecular, patent],
            'label': label,
            'drug': drug,
            'disease': disease,
        }

    def build_training_set(self) -> list:
        data = []
        for drug, disease in self.KNOWN_POSITIVES:
            data.append(self.generate_mock_features(drug, disease, 1))
        for drug, disease in self.KNOWN_NEGATIVES:
            data.append(self.generate_mock_features(drug, disease, 0))
        return data

    def train_and_save_meta_learner(self) -> str:
        training_data = self.build_training_set()
        self.ml_layer.train_meta_learner(training_data)
        return f"Meta-learner trained on {len(training_data)} examples with 5-feature agent vector"


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    gen = TrainingDataGenerator(master_agent=None)
    result = gen.train_and_save_meta_learner()
    print(result)
