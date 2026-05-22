"""
HGTDRScorer — inference wrapper for the trained HGTDR model.

Pre-computes all node embeddings at load time (one full graph forward pass),
then scores any drug-disease pair with a fast bilinear decode.

Requires:
  data/hgtdr/hgtdr_checkpoint.pt  — trained model weights
  data/hgtdr/hgtdr_graph.pt       — HeteroData + entity index maps
"""

import os
import logging
import math
from typing import Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
HGTDR_DIR  = AGENT_ROOT / "data" / "hgtdr"


class HGTDRScorer:
    """
    Scores drug-disease pairs using a trained HGTDR (HGT + bilinear decoder).

    Usage:
        scorer = HGTDRScorer()
        if scorer.available:
            score = scorer.score("metformin", "type 2 diabetes")
    """

    def __init__(self, hgtdr_dir: Optional[str] = None):
        self._dir = Path(hgtdr_dir) if hgtdr_dir else HGTDR_DIR
        self.available       = False
        self._drug_emb       = None   # Tensor [n_drugs, hidden_dim]
        self._disease_emb    = None   # Tensor [n_diseases, hidden_dim]
        self._decoder        = None   # nn.Bilinear
        self._compound_to_idx: Dict[str, int] = {}
        self._disease_to_idx:  Dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        ckpt = self._dir / "hgtdr_checkpoint.pt"
        graph = self._dir / "hgtdr_graph.pt"
        if not ckpt.exists() or not graph.exists():
            logger.info(
                f"HGTDR weights not found at {self._dir}. "
                "Run scripts/setup_hgtdr.py to train."
            )
            return
        try:
            import torch
            from ml.hgtdr_model import DrugRepurposingHGT

            # Load entity index maps and graph
            saved = torch.load(graph, map_location="cpu", weights_only=False)
            self._compound_to_idx = saved["compound_to_idx"]
            self._disease_to_idx  = saved["disease_to_idx"]
            hetero_data           = saved["hetero_data"]

            # Load model
            model = DrugRepurposingHGT.load(str(self._dir))
            model.projections.eval()
            model.convs.eval()
            model.decoder.eval()

            # Pre-compute all node embeddings (one full-graph forward)
            with torch.no_grad():
                embs = model.forward(hetero_data)

            self._drug_emb    = embs["drug"].detach()
            self._disease_emb = embs["disease"].detach()
            self._decoder     = model.decoder

            self.available = True
            logger.info(
                f"HGTDR loaded: {len(self._compound_to_idx)} drugs, "
                f"{len(self._disease_to_idx)} diseases, "
                f"emb_dim={self._drug_emb.shape[1]}"
            )
        except Exception as e:
            logger.warning(f"HGTDR load failed: {e}")

    # ------------------------------------------------------------------
    # Name resolution (mirrors DRKGScorer approach)
    # ------------------------------------------------------------------

    def _resolve_drug(self, drug_name: str) -> Optional[int]:
        from ml.rotate_scorer import DRUG_TO_DRKG
        drkg_key = DRUG_TO_DRKG.get(drug_name.lower().strip())
        if drkg_key and drkg_key in self._compound_to_idx:
            return self._compound_to_idx[drkg_key]
        # Direct entity lookup
        if drug_name in self._compound_to_idx:
            return self._compound_to_idx[drug_name]
        return None

    def _resolve_disease(self, disease_name: str) -> Optional[int]:
        from ml.rotate_scorer import DISEASE_TO_DRKG
        drkg_key = DISEASE_TO_DRKG.get(disease_name.lower().strip())
        if drkg_key and drkg_key in self._disease_to_idx:
            return self._disease_to_idx[drkg_key]
        if disease_name in self._disease_to_idx:
            return self._disease_to_idx[disease_name]
        return None

    def in_vocab(self, drug: str, disease: str) -> bool:
        return (self.available
                and self._resolve_drug(drug) is not None
                and self._resolve_disease(disease) is not None)

    def score(self, drug: str, disease: str) -> float:
        """Return calibrated [0, 1] score. Returns 0.5 if not in vocab."""
        if not self.available:
            return 0.5
        d_idx  = self._resolve_drug(drug)
        di_idx = self._resolve_disease(disease)
        if d_idx is None or di_idx is None:
            return 0.5
        try:
            import torch
            with torch.no_grad():
                h_d  = self._drug_emb[d_idx].unsqueeze(0)
                h_di = self._disease_emb[di_idx].unsqueeze(0)
                logit = float(self._decoder(h_d, h_di).item())
            # Calibrate: bilinear logits are large; use tanh to compress
            # then map to [0,1]. This preserves ordering while avoiding
            # all-near-1 outputs.
            return float(0.5 + 0.5 * math.tanh(logit / 20.0))
        except Exception as e:
            logger.warning(f"HGTDR score failed: {e}")
            return 0.5
