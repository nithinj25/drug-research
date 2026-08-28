import logging
import os
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

from ml.txgnn_wrapper import TxGNNWrapper
from ml.rotate_scorer import DRKGScorer, RotateScorer
from ml.knowledge_graph_builder import KnowledgeGraphBuilder
from ml.hgtdr_scorer import HGTDRScorer
from ml.mechanistic_explainer import MechanisticExplainer
from ml.feature_extraction import AGENT_FEATURE_NAMES, extract_agent_features

# Re-exported under the old private name so nothing that imported it breaks.
_AGENT_FEATURE_NAMES = AGENT_FEATURE_NAMES

# ---------------------------------------------------------------------------
# The shipped meta-learner is trained on FABRICATED features and must not move
# any reported score.
#
# data/meta_learner.pkl was fitted on data/training_data.json, which was written
# by scripts/build_ground_truth.py:to_feature_record. That function does not run
# the agents — it draws all five "agent scores" from label-conditioned uniform
# ranges (positives: molecular ~ U(0.20, 0.80); negatives: molecular ~ U(0.00,
# 0.15), and so on). The drug-disease pairs are real DRKG triples, but the
# features were generated *from the label*, so the model learned to invert a
# synthetic distribution rather than to weigh evidence.
#
# Real agent features are nothing like that distribution: patent_score is
# literally binary (0.0 or 1.0), molecular overlap was binary before the §6.8 fix
# and is an uncalibrated proportion after it, and clinical_score is
# min(1, trials/10), which clusters near zero. agent_meta is therefore an
# out-of-distribution guess, and it was carrying 70% of meta_score and thus 28%
# of every reported composite — the observed uniform downward drag on scores
# (0.472 → 0.327, 0.485 → 0.366).
#
# While this is False, agent_meta is still computed and reported for
# transparency, but only genuine model scores (DRKG / HGTDR / TxGNN) reach the
# composite. Flip to True only after retraining on feature vectors harvested
# from real pipeline runs. See REPORT.md §6.11.
META_LEARNER_TRUSTED = False


class MLScoringLayer:
    """
    Orchestrates TxGNN, HGTDR, and RotatE models plus an XGBoost meta-learner.

    Architecture:
      - Meta-learner: trained on 5 *agent* features (clinical, safety, literature,
        molecular, patent). Currently NOT trusted — see META_LEARNER_TRUSTED above.
      - ML model scores (TxGNN, RotatE, HGTDR): blended in additively when a
        model is truly available AND its score is not a 0.5 fallback. This
        prevents fallback values from polluting the meta-learner.
      - meta_score = ml_avg while the meta-learner is untrusted; once trusted,
        0.70 * agent_meta + 0.30 * ml_avg.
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

            # Single definition, shared with the batch harvester. A second copy
            # of this computation is how train/serve skew gets in — see
            # ml/feature_extraction.py and tests/test_feature_extraction.py.
            agent_features = extract_agent_features(agent_results)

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
            # A real DRKG/HGTDR/TxGNN score is valid regardless of whether the
            # meta-learner loaded — these are independent models. Gating the blend
            # on `not fallback_used` meant a missing xgboost silently threw away
            # genuine KG evidence, so the two are decoupled here. _reliable_ml_scores
            # already excludes 0.5 fallbacks, which is what the gate was guarding.
            reliable_ml = self._reliable_ml_scores(txgnn_score, kg_score, hgtdr_score,
                                                    drug_name, disease_name)
            ml_blended = bool(reliable_ml)
            # agent_meta may only enter meta_score if the meta-learner both ran and
            # is trustworthy. It is not (see META_LEARNER_TRUSTED), so meta_score
            # currently carries the model consensus alone.
            use_agent_meta = META_LEARNER_TRUSTED and not fallback_used
            if ml_blended:
                ml_avg = sum(reliable_ml) / len(reliable_ml)
                meta_score = (0.70 * agent_meta + 0.30 * ml_avg) if use_agent_meta else ml_avg
            else:
                meta_score = agent_meta

            ml_available = ml_blended
            # meta_score is worth folding into the composite only when it carries
            # signal the reasoning agent didn't already have. That means real KG/ML
            # model scores. It previously also fired whenever the meta-learner ran
            # (`or not fallback_used`), which pushed fabricated-feature output into
            # every composite; and without real model scores meta_score is just a
            # re-weighting of agent features the reasoning agent already used, so
            # folding it in would double-count them either way.
            affects_composite = ml_blended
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
                # Reported for transparency but excluded from meta_score while the
                # meta-learner is untrusted.
                'agent_meta':          round(agent_meta, 4),
                'meta_learner_trusted': META_LEARNER_TRUSTED,
                'agent_meta_used':      use_agent_meta,
                'shap_explanation': shap_explanation,
                # ml_available: >=1 model returned a real (non-0.5) score
                # ml_blended:   those scores actually moved meta_score
                # fallback_used: agent_meta came from the weighted average because
                #                the meta-learner was unavailable (needs xgboost)
                # affects_composite: caller should fold meta_score into its composite
                'ml_available':     ml_available,
                'ml_blended':       ml_blended,
                'fallback_used':    fallback_used,
                'affects_composite': affects_composite,
                'models_used':      len(reliable_ml),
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
                'agent_meta': 0.5, 'meta_learner_trusted': META_LEARNER_TRUSTED,
                'agent_meta_used': False,
                'ml_available': False, 'ml_blended': False,
                'fallback_used': True, 'affects_composite': False,
                'models_used': 0,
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
