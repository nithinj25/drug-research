import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """Builds a PyTorch Geometric HeteroData graph from agent result dicts."""

    def build(self, drug_name: str, indication: str, agent_results: Optional[Dict[str, Any]] = None):
        """
        Build a HeteroData heterogeneous graph from agent outputs.
        Returns HeteroData if torch_geometric is available, else a lightweight dict summary.
        """
        try:
            import torch
            from torch_geometric.data import HeteroData
        except ImportError:
            logger.warning("torch_geometric not installed — returning dict summary instead of HeteroData")
            return self._build_dict_summary(drug_name, indication, agent_results or {})

        if agent_results is None:
            agent_results = {}

        molecular = agent_results.get('molecular', {})
        clinical = agent_results.get('clinical', {})
        safety = agent_results.get('safety', {})
        literature = agent_results.get('literature', {})

        drug_targets = molecular.get('overlapping_targets', molecular.get('drug_targets', []))
        disease_genes = molecular.get('disease_genes', [])
        safety_score = float(safety.get('safety_score', 0.7))
        papers_found = float(literature.get('paper_count', literature.get('papers_found', 0)))
        max_phase = float(clinical.get('max_phase', clinical.get('trial_count', 0)))
        clinical_score = min(1.0, max_phase / 10.0)
        red_flags = safety.get('red_flags', [])
        trials = clinical.get('trials', [])

        data = HeteroData()

        # Drug node features: [molecular_weight_proxy, safety_score, max_phase/4]
        drug_feats = torch.tensor([[0.5, safety_score, min(1.0, max_phase / 4.0)]], dtype=torch.float)
        data['drug'].x = drug_feats
        data['drug'].name = [drug_name]

        # Disease node features: [1.0, papers_found/100, clinical_score]
        disease_feats = torch.tensor([[1.0, min(1.0, papers_found / 100.0), clinical_score]], dtype=torch.float)
        data['disease'].x = disease_feats
        data['disease'].name = [indication]

        # Protein nodes from drug targets
        n_proteins = max(1, len(drug_targets))
        data['protein'].x = torch.ones((n_proteins, 1), dtype=torch.float)
        data['protein'].name = drug_targets if drug_targets else ['unknown']

        # Gene nodes from disease genes
        n_genes = max(1, len(disease_genes))
        data['gene'].x = torch.ones((n_genes, 1), dtype=torch.float)
        data['gene'].name = disease_genes if disease_genes else ['unknown']

        # Edge: drug → targets → protein
        src = torch.zeros(n_proteins, dtype=torch.long)
        dst = torch.arange(n_proteins, dtype=torch.long)
        data['drug', 'targets', 'protein'].edge_index = torch.stack([src, dst])

        # Edge: drug → tested_for → disease
        if trials:
            phases = [float(t.get('phase', 0)) if isinstance(t, dict) else 0.0 for t in trials]
            n_trials = len(trials)
            src_t = torch.zeros(n_trials, dtype=torch.long)
            dst_t = torch.zeros(n_trials, dtype=torch.long)
            data['drug', 'tested_for', 'disease'].edge_index = torch.stack([src_t, dst_t])
            data['drug', 'tested_for', 'disease'].edge_attr = torch.tensor(phases, dtype=torch.float).unsqueeze(1)
        else:
            data['drug', 'tested_for', 'disease'].edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Edge: gene → causes → disease
        src_g = torch.arange(n_genes, dtype=torch.long)
        dst_g = torch.zeros(n_genes, dtype=torch.long)
        data['gene', 'causes', 'disease'].edge_index = torch.stack([src_g, dst_g])

        # Edge: drug → co_occurs_with → disease
        if papers_found > 0:
            data['drug', 'co_occurs_with', 'disease'].edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        else:
            data['drug', 'co_occurs_with', 'disease'].edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Edge: drug → causes_adverse → symptom
        if red_flags:
            n_flags = len(red_flags)
            src_f = torch.zeros(n_flags, dtype=torch.long)
            dst_f = torch.arange(n_flags, dtype=torch.long)
            data['symptom'].x = torch.ones((n_flags, 1), dtype=torch.float)
            data['drug', 'causes_adverse', 'symptom'].edge_index = torch.stack([src_f, dst_f])

        return data

    def _build_dict_summary(self, drug_name: str, indication: str, agent_results: Dict) -> Dict:
        molecular = agent_results.get('molecular', {})
        return {
            'drug': drug_name,
            'indication': indication,
            'n_drug_targets': len(molecular.get('overlapping_targets', [])),
            'n_disease_genes': len(molecular.get('disease_genes', [])),
            'torch_geometric_available': False
        }

    def to_summary(self, data) -> None:
        if isinstance(data, dict):
            logger.info(f"Graph summary (dict fallback): {data}")
            return
        try:
            for node_type in data.node_types:
                n = data[node_type].x.shape[0] if hasattr(data[node_type], 'x') else 0
                logger.info(f"  Node type '{node_type}': {n} nodes")
            for edge_type in data.edge_types:
                ei = data[edge_type].edge_index
                logger.info(f"  Edge type {edge_type}: {ei.shape[1]} edges")
        except Exception as e:
            logger.warning(f"Could not summarize graph: {e}")
