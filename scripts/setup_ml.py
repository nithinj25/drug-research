"""
ML Setup Script — run from agent_only/: python scripts/setup_ml.py

Steps:
  1. Create data directories
  2. Check DRKG (Phase 1) — run setup_drkg.py if missing
  3. Train PyKEEN RotatE on mock triples (toy fallback, skipped if DRKG present)
  4. Train XGBoost meta-learner on 5-agent-feature vectors
  5. Smoke test: sildenafil → pulmonary arterial hypertension
"""

import os
import sys
import logging
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

logging.basicConfig(level=logging.WARNING)


def check(ok, detail=''):
    status = '[OK]' if ok else '[FAIL]'
    suffix = f' ({detail})' if detail else ''
    print(f"  {status}{suffix}")


def main():
    print("[1/5] Creating directories ...", end=' ', flush=True)
    try:
        os.makedirs('./data/txgnn_weights', exist_ok=True)
        os.makedirs('./data/rotate_model', exist_ok=True)
        os.makedirs('./data/drkg', exist_ok=True)
        check(True)
    except Exception as e:
        check(False, str(e))

    # --- Step 2: DRKG ---
    print("[2/5] Checking DRKG embeddings ...", end=' ', flush=True)
    drkg_available = False
    try:
        from ml.rotate_scorer import DRKGScorer
        drkg = DRKGScorer()
        drkg_available = drkg.available
        if drkg_available:
            check(True, f"{len(drkg.entity_to_id)} entities loaded")
        else:
            check(False, "not found — run: python scripts/setup_drkg.py")
    except Exception as e:
        check(False, str(e))

    # --- Step 3: PyKEEN RotatE (only if DRKG missing) ---
    if drkg_available:
        print("[3/5] PyKEEN RotatE skipped (DRKG is the primary KG scorer)")
        rotate_ok = False
    else:
        print("[3/5] Training PyKEEN RotatE (toy fallback) ...", end=' ', flush=True)
        rotate_ok = False
        try:
            from ml.rotate_scorer import RotateScorer
            scorer = RotateScorer(model_path='./data/rotate_model')
            mock_triples = [
                ('sildenafil', 'treats', 'pulmonary arterial hypertension'),
                ('sildenafil', 'targets', 'PDE5A'),
                ('metformin', 'treats', 'type 2 diabetes'),
                ('metformin', 'targets', 'AMPK'),
                ('aspirin', 'treats', 'cardiovascular disease'),
                ('aspirin', 'targets', 'PTGS1'),
                ('atorvastatin', 'treats', 'hyperlipidemia'),
                ('atorvastatin', 'targets', 'HMGCR'),
                ('thalidomide', 'treats', 'multiple myeloma'),
                ('VEGF', 'associated_with', 'multiple myeloma'),
                ('AMPK', 'associated_with', 'type 2 diabetes'),
                ('PDE5A', 'associated_with', 'pulmonary arterial hypertension'),
            ]
            scorer.train(mock_triples, epochs=30)
            rotate_ok = scorer.available
            check(rotate_ok)
        except ImportError as e:
            check(False, f'pykeen not installed: {e}')
        except Exception as e:
            check(False, str(e))

    # --- Step 4: Meta-learner ---
    print("[4/5] Training XGBoost meta-learner ...", end=' ', flush=True)
    try:
        from ml.training_data_generator import TrainingDataGenerator
        gen = TrainingDataGenerator(master_agent=None)
        msg = gen.train_and_save_meta_learner()
        check(True, msg)
    except ImportError as e:
        check(False, f'xgboost not installed: {e}')
    except Exception as e:
        check(False, str(e))

    # --- Step 5: Smoke test ---
    print("[5/5] Smoke test: sildenafil -> pulmonary arterial hypertension")
    try:
        from ml.ml_scoring_layer import MLScoringLayer
        ml = MLScoringLayer()
        mock_agents = {
            'clinical':   {'trial_count': 5, 'trials': [{'phase': 3}]},
            'safety':     {'safety_score': 0.8},
            'literature': {'sentiment_score': 0.72},
            'molecular':  {'overlap_score': 0.65},
            'patent':     {'hard_veto': False},
        }
        result = ml.score('sildenafil', 'pulmonary arterial hypertension', mock_agents)

        def fmt(val, is_fallback, label=''):
            prefix = f"FALLBACK: " if is_fallback else ""
            tag    = f" [{label}]" if label else ""
            return f"{prefix}{val:.4f}{tag}"

        kg_backend  = result.get('kg_backend', 'none')
        kg_fallback = (kg_backend == 'none')

        print(f"        TxGNN:    {fmt(result['txgnn_score'],  not ml.txgnn.available)}")
        print(f"        KG score: {fmt(result['kg_score'],     kg_fallback, kg_backend)}")
        print(f"        HGTDR:    {fmt(result['hgtdr_score'],  ml.hgtdr is None)}")
        print(f"        Meta:     {result['meta_score']:.4f}")
        print(f"        ML fully available: {result['ml_available']}")
        print(f"        Fallback used:      {result['fallback_used']}")
    except Exception as e:
        print(f"        ERROR: {e}")

    print("\n" + "=" * 60)
    print("Setup complete.\n")
    if not drkg_available:
        print(
            "  NOTE: DRKG embeddings not found.\n"
            "  For research-grade KG scoring, run:\n"
            "    python scripts/setup_drkg.py\n\n"
            "  This downloads pre-trained TransE_l2 embeddings covering\n"
            "  97,238 entities and 5.8M triples from 13 databases.\n"
        )
    print(
        "  Next steps for research-grade pipeline:\n"
        "    python scripts/setup_drkg.py          -- Phase 1: DRKG\n"
        "    python scripts/setup_txgnn.py         -- Phase 2: TxGNN\n"
        "    python scripts/build_ground_truth.py  -- Phase 4: real labels\n"
        "    python scripts/benchmark.py           -- Phase 5: RepoDB eval\n"
    )


if __name__ == '__main__':
    main()
