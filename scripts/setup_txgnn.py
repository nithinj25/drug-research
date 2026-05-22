"""
Phase 2 Setup: Install TxGNN and download pre-trained weights.

TxGNN (Zitnik Lab, Harvard) — zero-shot drug repurposing foundation model.
  - Trained on PrimeKG (129k nodes, 4M edges, 17k diseases)
  - Available for pip install

Run from agent_only/: python scripts/setup_txgnn.py

This script:
  1. Checks if txgnn is installed (prompts to install if not)
  2. Creates ./data/txgnn_weights/
  3. Downloads PrimeKG data (~500 MB) and pre-trained weights (~1.5 GB)
     from Harvard Dataverse via txgnn's built-in download helper
  4. Smoke-tests the model on (sildenafil, pulmonary arterial hypertension)
"""

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

WEIGHTS_DIR = AGENT_ROOT / "data" / "txgnn_weights"


def check_install() -> bool:
    try:
        import txgnn  # noqa: F401
        return True
    except ImportError:
        print(
            "\nTxGNN is not installed. Install it with:\n"
            "  pip install txgnn\n\n"
            "After installing, re-run this script.\n"
        )
        return False


def download_weights() -> bool:
    """
    Use TxGNN's built-in data download utility to fetch PrimeKG + weights.
    This mirrors what the TxGNN README prescribes.
    """
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from txgnn import TxData
        print(f"\nDownloading TxGNN data to {WEIGHTS_DIR} ...")
        print("(This will download ~2 GB from Harvard Dataverse)\n")
        data_obj = TxData(data_folder_path=str(WEIGHTS_DIR))
        data_obj.prepare_split(split="full_data", seed=42, no_kg=False)
        print("\n[OK] TxData downloaded and split prepared.")
        return True
    except Exception as e:
        logger.error(f"TxData download failed: {e}")
        return False


def download_pretrained() -> bool:
    """Download pretrained model checkpoint via TxGNN utilities."""
    try:
        from txgnn import TxGNN, TxData
        data_obj = TxData(data_folder_path=str(WEIGHTS_DIR))
        data_obj.prepare_split(split="full_data", seed=42, no_kg=False)

        model = TxGNN(
            data=data_obj,
            weight_bias_track=False,
            proj_name="TxGNN_setup",
            exp_name="setup",
        )
        # TxGNN provides a download_pretrained method
        if hasattr(model, "download_pretrained"):
            model.download_pretrained(path=str(WEIGHTS_DIR))
        else:
            print(
                "\n[MANUAL] TxGNN pretrained weights must be downloaded manually.\n"
                "Visit: https://github.com/mims-harvard/TxGNN\n"
                "Follow the 'Pretrained Model' section and place files in:\n"
                f"  {WEIGHTS_DIR}\n"
            )
            return False

        print("[OK] Pretrained weights downloaded.")
        return True
    except Exception as e:
        logger.error(f"Pretrained weight download failed: {e}")
        print(
            "\n[MANUAL] Please download pretrained weights manually:\n"
            "  1. Visit https://github.com/mims-harvard/TxGNN\n"
            "  2. Download weights from Harvard Dataverse (link in README)\n"
            f"  3. Place in: {WEIGHTS_DIR}\n"
        )
        return False


def smoke_test() -> None:
    """Quick end-to-end test: sildenafil → PAH score."""
    try:
        from ml.txgnn_wrapper import TxGNNWrapper
        wrapper = TxGNNWrapper(weights_path=str(WEIGHTS_DIR))

        if not wrapper.available:
            print(
                "\n[WARN] TxGNN model not loaded — weights may still be missing.\n"
                "Score will be 0.5 (fallback) until weights are in place.\n"
            )
            return

        score = wrapper.predict("sildenafil", "pulmonary arterial hypertension")
        print(f"\n  Smoke test — sildenafil → PAH: {score:.4f}")
        if score > 0.5:
            print("  [OK] TxGNN is producing meaningful scores (>0.5 for known indication).")
        else:
            print(
                "  [WARN] Score ≤0.5 for known indication — "
                "weights may be incomplete or entity IDs may differ."
            )
    except Exception as e:
        print(f"\n  Smoke test error: {e}")


def main():
    print("=" * 60)
    print("TxGNN Setup (Phase 2)")
    print("=" * 60)

    if not check_install():
        sys.exit(1)

    print("\n[1/3] Downloading TxData (PrimeKG) ...")
    ok_data = download_weights()

    print("\n[2/3] Downloading pretrained model weights ...")
    ok_model = download_pretrained()

    print("\n[3/3] Smoke test ...")
    smoke_test()

    if ok_data and ok_model:
        print("\nTxGNN setup complete. Re-run scripts/setup_ml.py to retrain "
              "the meta-learner with TxGNN in the loop.\n")
    else:
        print(
            "\nSetup incomplete — see manual steps above.\n"
            "TxGNN will return 0.5 (fallback) until weights are in place.\n"
            "The system still works with DRKG (Phase 1) as the primary KG scorer.\n"
        )


if __name__ == "__main__":
    main()
