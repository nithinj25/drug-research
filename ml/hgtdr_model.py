import logging
import os
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


def _require_torch_geometric():
    try:
        import torch
        import torch_geometric  # noqa: F401
        return torch
    except ImportError:
        raise ImportError(
            "torch_geometric is required. Install with:\n"
            "  pip install torch torch-geometric\n"
            "Or see https://data.pyg.org/whl/ for version-matched wheels."
        )


class DrugRepurposingHGT:
    """
    Heterogeneous Graph Transformer (HGT) for drug repurposing scoring.
    Based on HGTDR (Gharizadeh et al., Bioinformatics 2024).
    """

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, num_layers: int = 2,
                 metadata=None, in_dim: int = -1):
        torch = _require_torch_geometric()
        import torch.nn as nn
        from torch_geometric.nn import HGTConv, Linear

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self._torch = torch
        self._nn = nn

        if metadata is None:
            self._node_types = ['drug', 'disease', 'protein', 'gene']
            self._edge_types = [
                ('drug', 'targets', 'protein'),
                ('drug', 'tested_for', 'disease'),
                ('gene', 'causes', 'disease'),
                ('drug', 'co_occurs_with', 'disease'),
            ]
            metadata = (self._node_types, self._edge_types)
        else:
            self._node_types = metadata[0]
            self._edge_types = metadata[1]

        self.projections = nn.ModuleDict({
            nt: Linear(in_dim, hidden_dim) for nt in self._node_types
        })
        self.convs = nn.ModuleList([
            HGTConv(hidden_dim, hidden_dim, metadata, heads=num_heads)
            for _ in range(num_layers)
        ])
        self.decoder = nn.Bilinear(hidden_dim, hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
        self.r_treats = nn.Parameter(torch.randn(hidden_dim))
        self._optimizer = None
        self._criterion = nn.BCELoss()

    def _init_optimizer(self):
        import torch.optim as optim
        params = (
            list(self.projections.parameters())
            + list(self.convs.parameters())
            + list(self.decoder.parameters())
            + [self.r_treats]
        )
        self._optimizer = optim.Adam(params, lr=0.001)

    def forward(self, hetero_data) -> Dict:
        x_dict = {}
        for nt in self._node_types:
            if nt in hetero_data.node_types and hasattr(hetero_data[nt], 'x'):
                x_dict[nt] = self.projections[nt](hetero_data[nt].x)
            else:
                x_dict[nt] = self.projections[nt](self._torch.zeros(1, 3))

        edge_index_dict = {
            et: hetero_data[et].edge_index
            for et in self._edge_types
            if et in hetero_data.edge_types
        }

        for conv in self.convs:
            new_x = conv(x_dict, edge_index_dict)
            # HGTConv only returns dst-node features; carry forward src-only nodes
            for nt, feat in x_dict.items():
                if nt not in new_x:
                    new_x[nt] = feat
            x_dict = {k: v.relu() for k, v in new_x.items()}

        return x_dict

    def predict(self, hetero_data, drug_idx: int = 0, disease_idx: int = 0) -> float:
        try:
            embeddings = self.forward(hetero_data)
            h_drug = embeddings['drug'][drug_idx].unsqueeze(0)
            h_disease = embeddings['disease'][disease_idx].unsqueeze(0)
            logit = self.decoder(h_drug, h_disease)
            return float(self.sigmoid(logit).item())
        except Exception as e:
            logger.warning(f"HGTDR predict failed: {e}")
            return 0.5

    def train_on_pairs(self, hetero_data, positive_pairs: List[Tuple[int, int]],
                       negative_pairs: List[Tuple[int, int]], epochs: int = 50) -> None:
        import torch
        if self._optimizer is None:
            self._init_optimizer()

        for epoch in range(epochs):
            self._optimizer.zero_grad()
            embeddings = self.forward(hetero_data)
            loss = torch.tensor(0.0)
            for (d_idx, dis_idx), label in (
                [(p, 1.0) for p in positive_pairs] + [(n, 0.0) for n in negative_pairs]
            ):
                h_drug = embeddings['drug'][d_idx].unsqueeze(0)
                h_disease = embeddings['disease'][dis_idx].unsqueeze(0)
                logit = self.decoder(h_drug, h_disease)
                prob = self.sigmoid(logit)
                target = torch.tensor([[label]])
                bce = self._criterion(prob, target)
                rotate_loss = torch.norm(h_drug.squeeze() + self.r_treats - h_disease.squeeze())
                loss = loss + bce + 0.1 * rotate_loss
            loss.backward()
            self._optimizer.step()
            if epoch % 10 == 0:
                logger.debug(f"HGTDR epoch {epoch}/{epochs}, loss={loss.item():.4f}")

    def save(self, path: str) -> None:
        import torch
        os.makedirs(path, exist_ok=True)
        # Infer in_dim from first projection weight
        first_proj = next(iter(self.projections.values()))
        in_dim = getattr(first_proj, 'in_channels', -1)
        torch.save({
            'projections': self.projections.state_dict(),
            'convs': self.convs.state_dict(),
            'decoder': self.decoder.state_dict(),
            'r_treats': self.r_treats.data,
            'hidden_dim': self.hidden_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'node_types': self._node_types,
            'edge_types': self._edge_types,
            'in_dim': in_dim,
        }, os.path.join(path, 'hgtdr_checkpoint.pt'))
        logger.info(f"HGTDR model saved to '{path}'")

    @classmethod
    def load(cls, path: str) -> 'DrugRepurposingHGT':
        import torch
        checkpoint = torch.load(
            os.path.join(path, 'hgtdr_checkpoint.pt'),
            map_location='cpu',
            weights_only=False,
        )
        metadata = (checkpoint['node_types'], checkpoint['edge_types'])
        model = cls(
            hidden_dim=checkpoint['hidden_dim'],
            num_heads=checkpoint['num_heads'],
            num_layers=checkpoint['num_layers'],
            metadata=metadata,
            in_dim=checkpoint.get('in_dim', -1),
        )
        model.projections.load_state_dict(checkpoint['projections'])
        model.convs.load_state_dict(checkpoint['convs'])
        model.decoder.load_state_dict(checkpoint['decoder'])
        model.r_treats.data = checkpoint['r_treats']
        logger.info(f"HGTDR model loaded from '{path}'")
        return model
