import logging
import os
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

from ml.txgnn_wrapper import TxGNNWrapper
from ml.rotate_scorer import DRKGScorer, RotateScorer
from ml.knowledge_graph_builder import KnowledgeGraphBuilder
from ml.hgtdr_scorer import HGTDRScorer
from ml.mechanistic_explainer import MechanisticExplainer

_AGENT_FEATURE_NAMES = ['clinical_score', 'safety_score', 'literature_score', 'molecular_score', 'patent_score']


class MLScoringLayer:
    """
    Orchestrates TxGNN, HGTDR, and RotatE models plus an XGBoost meta-learner.

    Architecture:
      - Meta-learner: always trained on 5 *agent* features (clinical, safety,
        literature, molecular, patent). These are stable and don't depend on
        whether external ML models are installed.
      - ML model scores (TxGNN, RotatE, HGTDR): blended in additively when a
        model is truly available AND its score is not a 0.5 fallback. This
        prevents fallback values from polluting the meta-learner.
      - Final meta_score = 0.70 * agent_meta + 0.30 * ml_avg (when ML available),
        or pure agent_meta otherwise.
    """

    def __init__(self):
        self.txgnn = TxGNNWrapper()
        # Primary KG scorer: DRKG TransE_l2 (97k entities, 5.8M triples)
        # Fallback KG scorer: PyKEEN RotatE (toy scale, agent-derived triples)
        self.drkg   = DRKGScorer()
        self.rotate = RotateScorer() if not self.drkg.available else None
        self.hgtdr  = HGTDRScorer()
        self.explainer = MechanisticExplainer()
        self.meta_learner = None
        self.meta_learner_feature_count: Optional[int] = None
        self.meta_learner_path = './data/meta_learner.pkl'
        self.kg_builder = KnowledgeGraphBuilder()
        self.load_meta_learner()
        if self.drkg.available:
            logger.info("KG scorer: DRKG TransE_l2 (primary)")
        elif self.rotate and self.rotate.available:
            logger.info("KG scorer: PyKEEN RotatE (fallback — run setup_drkg.py for DRKG)")
        else:
            logger.info("KG scorer: none available (0.5 fallback)")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _kg_in_vocab(self, drug: str, disease: str) -> bool:
        """Return True when the active KG scorer can score this pair."""
        if self.drkg.available:
            return self.drkg.in_vocab(drug, disease)
        if self.rotate and self.rotate.available:
            return (drug in self.rotate.entity_to_id
                    and disease in self.rotate.entity_to_id
                    and 'treats' in self.rotate.relation_to_id)
        return False

    def _kg_score(self, drug: str, disease: str) -> float:
        """Score via DRKG (primary) or PyKEEN RotatE (fallback)."""
        if self.drkg.available:
            return self.drkg.score(drug, disease)
        if self.rotate and self.rotate.available:
            return self.rotate.score(drug, disease)
        return 0.5

    def _reliable_ml_scores(
        self, txgnn_score: float, kg_score: float, hgtdr_score: float,
        drug: str, disease: str
    ) -> List[float]:
        """Return ML model scores that are truly available (not 0.5 fallbacks)."""
        scores = []
        if self.txgnn.available:
            scores.append(txgnn_score)
        if self._kg_in_vocab(drug, disease):
            scores.append(kg_score)
        if self.hgtdr is not None and self.hgtdr.available and self.hgtdr.in_vocab(drug, disease):
            scores.append(hgtdr_score)
        return scores

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, drug_name: str, disease_name: str, agent_results: Dict[str, Any]) -> Dict[str, Any]:
        """Produce ML scores for a (drug, disease) pair given agent result dicts."""
        try:
            txgnn_score = self.txgnn.predict(drug_name, disease_name)
            # Unified KG score: DRKG (primary) or PyKEEN RotatE (fallback)
            kg_score    = self._kg_score(drug_name, disease_name)

            hgtdr_score = 0.5
            if self.hgtdr is not None and self.hgtdr.available:
                try:
                    hgtdr_score = self.hgtdr.score(drug_name, disease_name)
                except Exception as e:
                    logger.warning(f"HGTDR score failed: {e}")

            clinical_score   = min(1.0, agent_results.get('clinical', {}).get('trial_count', 0) / 10.0)
            safety_score     = float(agent_results.get('safety', {}).get('safety_score', 0.5))
            literature_score = float(agent_results.get('literature', {}).get(
                'sentiment_score', agent_results.get('literature', {}).get('grade_score', 0.5)))
            molecular_score  = float(agent_results.get('molecular', {}).get('overlap_score', 0.0))
            patent_score     = 0.0 if agent_results.get('patent', {}).get('hard_veto') else 1.0

            agent_features = [clinical_score, safety_score, literature_score, molecular_score, patent_score]

            shap_explanation: Dict = {}
            fallback_used = True

            # ----------------------------------------------------------
            # Step 1: score from agent features via meta-learner (always 5 features)
            # ----------------------------------------------------------
            if self.meta_learner is not None:
                expected = self.meta_learner_feature_count
                if expected is None or expected == len(agent_features):
                    try:
                        agent_meta = float(self.meta_learner.predict_proba([agent_features])[0][1])
                        shap_explanation = self._compute_shap(agent_features)
                        fallback_used = False
                    except Exception as e:
                        logger.warning(f"Meta-learner predict failed: {e}")
                        agent_meta = _weighted_agent_avg(agent_features)
                else:
                    logger.warning(
                        f"Meta-learner trained on {expected} features but agent vector "
                        f"has {len(agent_features)}. Re-run setup_ml.py. Using weighted avg."
                    )
                    agent_meta = _weighted_agent_avg(agent_features)
            else:
                agent_meta = _weighted_agent_avg(agent_features)

            # ----------------------------------------------------------
            # Step 2: blend in real KG + ML scores (only when not fallback)
            # ----------------------------------------------------------
            reliable_ml = self._reliable_ml_scores(txgnn_score, kg_score, hgtdr_score,
                                                    drug_name, disease_name)
            if reliable_ml and not fallback_used:
                ml_avg = sum(reliable_ml) / len(reliable_ml)
                meta_score = 0.70 * agent_meta + 0.30 * ml_avg
            else:
                meta_score = agent_meta

            ml_available = bool(reliable_ml)
            # Report which KG backend is active
            kg_backend = ("drkg" if self.drkg.available
                          else "rotate" if (self.rotate and self.rotate.available)
                          else "none")

            # Mechanistic explanation: drug→gene→disease paths from DRKG
            explanation = {}
            if self.explainer.ready:
                try:
                    explanation = self.explainer.explain(drug_name, disease_name)
                except Exception as e:
                    logger.debug(f"Explainer failed: {e}")

            return {
                'txgnn_score':      round(txgnn_score, 4),
                'kg_score':         round(kg_score, 4),
                'kg_backend':       kg_backend,
                'hgtdr_score':      round(hgtdr_score, 4),
                'meta_score':       round(meta_score, 4),
                'shap_explanation': shap_explanation,
                'ml_available':     ml_available,
                'fallback_used':    fallback_used,
                'explanation':      explanation,
                # Backward-compat alias so existing callers don't break
                'rotate_score':     round(kg_score, 4),
            }

        except Exception as e:
            logger.error(f"MLScoringLayer.score failed: {e}")
            return {
                'txgnn_score': 0.5, 'kg_score': 0.5, 'kg_backend': 'none',
                'rotate_score': 0.5, 'hgtdr_score': 0.5,
                'meta_score': 0.5, 'shap_explanation': {},
                'ml_available': False, 'fallback_used': True,
                'explanation': {}, 'error': str(e),
            }

    def train_meta_learner(self, training_data: List[Dict]) -> None:
        if len(training_data) < 20:
            raise ValueError(f"Need at least 20 training examples, got {len(training_data)}.")
        try:
            from xgboost import XGBClassifier
            import numpy as np

            X = np.array([d['features'] for d in training_data])
            y = np.array([d['label'] for d in training_data])
            n_features = X.shape[1]

            model = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                eval_metric='logloss', random_state=42,
            )
            model.fit(X, y)
            self.meta_learner = model
            self.meta_learner_feature_count = n_features

            import pickle
            os.makedirs(os.path.dirname(self.meta_learner_path) or '.', exist_ok=True)
            with open(self.meta_learner_path, 'wb') as f:
                pickle.dump({'model': model, 'n_features': n_features}, f)
            logger.info(f"Meta-learner trained on {len(training_data)} examples "
                        f"({n_features} features) and saved.")

        except ImportError:
            raise ImportError("xgboost not installed. Install with: pip install xgboost")

    def load_meta_learner(self) -> bool:
        if not os.path.exists(self.meta_learner_path):
            return False
        try:
            import pickle
            with open(self.meta_learner_path, 'rb') as f:
                data = pickle.load(f)

            if isinstance(data, dict) and 'model' in data:
                self.meta_learner = data['model']
                self.meta_learner_feature_count = data.get('n_features')
            else:
                self.meta_learner = data
                self.meta_learner_feature_count = None

            logger.info(f"Meta-learner loaded from '{self.meta_learner_path}' "
                        f"(n_features={self.meta_learner_feature_count})")
            return True
        except Exception as e:
            logger.warning(f"Meta-learner load failed: {e}")
            return False

    def _compute_shap(self, features: List[float]) -> Dict[str, float]:
        try:
            import shap
            import numpy as np
            explainer = shap.TreeExplainer(self.meta_learner)
            shap_values = explainer.shap_values(np.array([features]))
            vals = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
            names = _AGENT_FEATURE_NAMES[:len(vals)]
            return {name: round(float(v), 4) for name, v in zip(names, vals)}
        except Exception as e:
            logger.debug(f"SHAP computation failed: {e}")
            return {}


def _weighted_agent_avg(agent_features: List[float]) -> float:
    weights = [0.25, 0.25, 0.20, 0.20, 0.10]
    return float(sum(f * w for f, w in zip(agent_features, weights)))
