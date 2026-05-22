"""
Phase 6: Train HGTDR (Heterogeneous Graph Transformer for Drug Repurposing).

Architecture (Gharizadeh et al., Bioinformatics 2024):
  - Node types: drug (Compound::DB*), disease (Disease::MESH:*)
  - Edge types: all compound-disease treatment relations from DRKG
  - Initial node features: DRKG TransE_l2 embeddings (400-dim, pre-trained)
  - 2-layer HGTConv + bilinear decoder
  - Trained on ground_truth.json (DRKG-derived, 4,968 pos + 4,968 neg)

Output:
  data/hgtdr/hgtdr_checkpoint.pt  — trained model weights
  data/hgtdr/hgtdr_graph.pt       — serialized HeteroData graph

Usage (from agent_only/):
  python scripts/setup_hgtdr.py
"""

import os
import sys
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Set

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

DATA_DIR  = AGENT_ROOT / "data"
DRKG_TSV  = DATA_DIR / "drkg.tsv"
DRKG_DIR  = DATA_DIR / "drkg"
HGTDR_DIR = DATA_DIR / "hgtdr"
GT_PATH   = DATA_DIR / "ground_truth.json"

# All compound-disease relation types to include as edges
CD_RELATIONS = {
    "DRUGBANK::treats::Compound:Disease",
    "GNBR::T::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
    "DRUGBANK::contraindication::Compound:Disease",
    "GNBR::C::Compound:Disease",          # cause/side effect
    "Hetionet::CcSE::Compound:SideEffect", # side effects (if present)
}

TREAT_RELATIONS = {
    "DRUGBANK::treats::Compound:Disease",
    "GNBR::T::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
}

COMPOUND_PREFIXES = ("Compound::DB", "Compound::MESH:")
DISEASE_PREFIXES  = ("Disease::MESH:", "Disease::DOID:")


def _is_compound(e: str) -> bool:
    return e.startswith(COMPOUND_PREFIXES)

def _is_disease(e: str) -> bool:
    return e.startswith(DISEASE_PREFIXES)


# ---------------------------------------------------------------------------
# Step 1: Extract compound-disease subgraph from DRKG
# ---------------------------------------------------------------------------

def build_subgraph() -> Tuple[
    Dict[str, int],      # compound entity → local index
    Dict[str, int],      # disease entity  → local index
    List[Tuple[int,int,str]],  # edges: (compound_idx, disease_idx, relation)
]:
    logger.info(f"Scanning {DRKG_TSV} for compound-disease edges ...")
    compound_set: Set[str] = set()
    disease_set:  Set[str] = set()
    raw_edges: List[Tuple[str, str, str]] = []

    with open(DRKG_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h, rel, t = parts
            if not _is_compound(h) or not _is_disease(t):
                continue
            if rel not in CD_RELATIONS:
                continue
            compound_set.add(h)
            disease_set.add(t)
            raw_edges.append((h, t, rel))

    compound_to_idx = {c: i for i, c in enumerate(sorted(compound_set))}
    disease_to_idx  = {d: i for i, d in enumerate(sorted(disease_set))}

    edges = [(compound_to_idx[h], disease_to_idx[t], rel) for h, t, rel in raw_edges]
    logger.info(f"  Compounds: {len(compound_to_idx):,}")
    logger.info(f"  Diseases:  {len(disease_to_idx):,}")
    logger.info(f"  Edges:     {len(edges):,}")
    return compound_to_idx, disease_to_idx, edges


# ---------------------------------------------------------------------------
# Step 2: Build PyG HeteroData
# ---------------------------------------------------------------------------

def build_hetero_data(
    compound_to_idx: Dict[str, int],
    disease_to_idx:  Dict[str, int],
    edges: List[Tuple[int, int, str]],
    entity_to_id: Dict[str, int],
    entity_emb,         # numpy array (97238, 400)
) -> "torch_geometric.data.HeteroData":
    import torch
    from torch_geometric.data import HeteroData

    n_drugs    = len(compound_to_idx)
    n_diseases = len(disease_to_idx)
    emb_dim    = entity_emb.shape[1]

    # Node features: DRKG TransE embeddings (zero if entity not in DRKG)
    logger.info("  Building node feature matrices ...")
    drug_feats = torch.zeros(n_drugs, emb_dim, dtype=torch.float32)
    for ename, local_idx in compound_to_idx.items():
        drkg_idx = entity_to_id.get(ename)
        if drkg_idx is not None:
            drug_feats[local_idx] = torch.tensor(entity_emb[drkg_idx], dtype=torch.float32)

    dis_feats = torch.zeros(n_diseases, emb_dim, dtype=torch.float32)
    for ename, local_idx in disease_to_idx.items():
        drkg_idx = entity_to_id.get(ename)
        if drkg_idx is not None:
            dis_feats[local_idx] = torch.tensor(entity_emb[drkg_idx], dtype=torch.float32)

    data = HeteroData()
    data["drug"].x    = drug_feats
    data["disease"].x = dis_feats

    # Build edge index per relation type
    from collections import defaultdict
    rel_edges: Dict[str, Tuple[List[int], List[int]]] = defaultdict(lambda: ([], []))
    for c_idx, d_idx, rel in edges:
        rel_edges[rel][0].append(c_idx)
        rel_edges[rel][1].append(d_idx)

    for rel, (src, dst) in rel_edges.items():
        # Shorten relation name to a valid PyG key
        rel_short = rel.split("::")[1].lower().replace("-", "_")
        edge_type = ("drug", rel_short, "disease")
        data[edge_type].edge_index = torch.tensor([src, dst], dtype=torch.long)
        logger.info(f"    {edge_type}: {len(src):,} edges")

    return data


# ---------------------------------------------------------------------------
# Step 3: Load ground truth → train/test split
# ---------------------------------------------------------------------------

def load_ground_truth(
    compound_to_idx: Dict[str, int],
    disease_to_idx:  Dict[str, int],
) -> Tuple[List[Tuple[int,int]], List[Tuple[int,int]],
           List[Tuple[int,int]], List[Tuple[int,int]]]:
    """Returns train_pos, train_neg, test_pos, test_neg as (drug_idx, dis_idx) pairs."""
    if not GT_PATH.exists():
        raise FileNotFoundError(f"ground_truth.json not found. Run scripts/build_ground_truth.py first.")

    with open(GT_PATH) as f:
        records = json.load(f)

    positives: List[Tuple[int,int]] = []
    negatives: List[Tuple[int,int]] = []

    for r in records:
        c_idx = compound_to_idx.get(r.get("drug_entity", ""))
        d_idx = disease_to_idx.get(r.get("dis_entity", ""))
        if c_idx is None or d_idx is None:
            continue
        if r["label"] == 1:
            positives.append((c_idx, d_idx))
        else:
            negatives.append((c_idx, d_idx))

    rng = random.Random(42)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    split_pos = int(len(positives) * 0.8)
    split_neg = int(len(negatives) * 0.8)
    train_pos = positives[:split_pos]
    test_pos  = positives[split_pos:]
    train_neg = negatives[:split_neg]
    test_neg  = negatives[split_neg:]

    logger.info(f"  Train: {len(train_pos)} pos, {len(train_neg)} neg")
    logger.info(f"  Test:  {len(test_pos)} pos, {len(test_neg)} neg")
    return train_pos, train_neg, test_pos, test_neg


# ---------------------------------------------------------------------------
# Step 4: Train HGTDR
# ---------------------------------------------------------------------------

def train_hgtdr(
    hetero_data,
    train_pos: List[Tuple[int,int]],
    train_neg: List[Tuple[int,int]],
    test_pos:  List[Tuple[int,int]],
    test_neg:  List[Tuple[int,int]],
    epochs: int = 80,
    hidden_dim: int = 128,
    batch_size: int = 256,
) -> "DrugRepurposingHGT":
    import torch
    import torch.nn as nn
    from ml.hgtdr_model import DrugRepurposingHGT

    # Keep on CPU — graph is small (7k + 3k nodes, 57k edges)
    # GPU device movement with lazy Linear causes initialization issues
    emb_dim = hetero_data["drug"].x.shape[1]  # 400
    metadata = (
        list(hetero_data.node_types),
        list(hetero_data.edge_types),
    )
    model = DrugRepurposingHGT(
        hidden_dim=hidden_dim, num_heads=4, num_layers=2,
        metadata=metadata, in_dim=emb_dim,
    )
    model._init_optimizer()
    criterion = nn.BCELoss()

    rng = random.Random(42)
    all_train = [(p, 1.0) for p in train_pos] + [(n, 0.0) for n in train_neg]
    logger.info(f"  Training on CPU, {len(all_train)} pairs, {epochs} epochs ...")

    best_test_auprc = 0.0

    # Pre-build full index tensors
    all_drug_idx = torch.tensor([p[0][0] for p in all_train], dtype=torch.long)
    all_dis_idx  = torch.tensor([p[0][1] for p in all_train], dtype=torch.long)
    all_labels   = torch.tensor([p[1]    for p in all_train], dtype=torch.float32)

    for epoch in range(1, epochs + 1):
        model.projections.train(); model.convs.train(); model.decoder.train()
        model._optimizer.zero_grad()

        # Full-graph forward, then gather node features for all pairs at once
        embeddings = model.forward(hetero_data)
        h_drug    = embeddings["drug"][all_drug_idx]
        h_disease = embeddings["disease"][all_dis_idx]
        logits    = model.decoder(h_drug, h_disease).squeeze(-1)
        probs     = torch.sigmoid(logits)
        loss      = criterion(probs, all_labels)
        loss.backward()
        model._optimizer.step()
        epoch_loss = loss.item()
        n_batches  = 1

        if epoch % 20 == 0 or epoch == epochs:
            model.projections.eval(); model.convs.eval(); model.decoder.eval()
            with torch.no_grad():
                embs = model.forward(hetero_data)
                y_true, y_score = [], []
                for pairs, lbl in [(test_pos, 1), (test_neg, 0)]:
                    for d_idx, di_idx in pairs:
                        h_d  = embs["drug"][d_idx].unsqueeze(0)
                        h_di = embs["disease"][di_idx].unsqueeze(0)
                        y_true.append(lbl)
                        y_score.append(float(torch.sigmoid(model.decoder(h_d, h_di)).item()))

            from sklearn.metrics import roc_auc_score, average_precision_score
            auroc = roc_auc_score(y_true, y_score)
            auprc = average_precision_score(y_true, y_score)
            logger.info(f"  Epoch {epoch:3d}/{epochs}  loss={epoch_loss/n_batches:.4f}  "
                        f"AUROC={auroc:.4f}  AUPRC={auprc:.4f}")
            if auprc > best_test_auprc:
                best_test_auprc = auprc

    logger.info(f"  Best test AUPRC: {best_test_auprc:.4f}")
    return model


# ---------------------------------------------------------------------------
# Step 5: Smoke test
# ---------------------------------------------------------------------------

def smoke_test(model, compound_to_idx, disease_to_idx, hetero_data):
    import torch
    known_pairs = [
        ("Compound::DB00331", "Disease::MESH:D003924", "metformin -> T2D",         1),
        ("Compound::DB00331", "Disease::MESH:D014376", "metformin -> tuberculosis", 0),
        ("Compound::DB00619", "Disease::MESH:D015464", "imatinib -> CML",           1),
        ("Compound::DB01041", "Disease::MESH:D009101", "thalidomide -> myeloma",    1),
        ("Compound::DB00199", "Disease::MESH:D003550", "auranofin -> CF",           1),
    ]
    model.projections.eval(); model.convs.eval(); model.decoder.eval()
    with torch.no_grad():
        embs = model.forward(hetero_data)

    print(f"\n  {'Pair':<35} {'Score':>6}  Label")
    print(f"  {'-'*50}")
    for c_eid, d_eid, label, expected in known_pairs:
        c_idx = compound_to_idx.get(c_eid)
        d_idx = disease_to_idx.get(d_eid)
        if c_idx is None or d_idx is None:
            print(f"  {label:<35} OOV")
            continue
        with torch.no_grad():
            h_d  = embs["drug"][c_idx].unsqueeze(0)
            h_di = embs["disease"][d_idx].unsqueeze(0)
            s = float(torch.sigmoid(model.decoder(h_d, h_di)).item())
        marker = "[+]" if expected == 1 else "[-]"
        print(f"  {label:<35} {s:>6.4f}  {marker}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  Phase 6: HGTDR Training")
    print("=" * 65)

    HGTDR_DIR.mkdir(parents=True, exist_ok=True)

    # Load DRKG embeddings
    print("\n[1/5] Loading DRKG embeddings ...")
    import numpy as np
    entity_emb   = np.load(DRKG_DIR / "DRKG_TransE_l2_entity.npy")
    entity_to_id: Dict[str, int] = {}
    with open(DRKG_DIR / "entities.tsv", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                name, idx = parts
                entity_to_id[name] = int(idx)
    print(f"  Loaded {len(entity_to_id):,} entities, emb_dim={entity_emb.shape[1]}")

    # Build subgraph
    print("\n[2/5] Building compound-disease subgraph from DRKG ...")
    compound_to_idx, disease_to_idx, edges = build_subgraph()

    # Build PyG HeteroData
    print("\n[3/5] Building PyG HeteroData (node features = TransE embeddings) ...")
    hetero_data = build_hetero_data(
        compound_to_idx, disease_to_idx, edges, entity_to_id, entity_emb
    )
    print(f"  Graph built: {hetero_data}")

    # Load ground truth
    print("\n[4/5] Loading ground truth pairs ...")
    train_pos, train_neg, test_pos, test_neg = load_ground_truth(
        compound_to_idx, disease_to_idx
    )
    if not train_pos:
        print("  No pairs found in subgraph — run scripts/build_ground_truth.py first.")
        sys.exit(1)

    # Train HGTDR
    print("\n[5/5] Training HGTDR ...")
    model = train_hgtdr(hetero_data, train_pos, train_neg, test_pos, test_neg, epochs=80)

    # Save
    model.save(str(HGTDR_DIR))

    # Also save graph metadata for inference
    import torch
    torch.save({
        "compound_to_idx": compound_to_idx,
        "disease_to_idx":  disease_to_idx,
        "hetero_data":     hetero_data.cpu(),
    }, HGTDR_DIR / "hgtdr_graph.pt")
    print(f"\n  Saved model + graph to {HGTDR_DIR}/")

    # Smoke test
    print("\n  Smoke test:")
    smoke_test(model, compound_to_idx, disease_to_idx, hetero_data.cpu())

    print(f"\nDone. Run scripts/setup_ml.py to load HGTDR into the scoring layer.\n")


if __name__ == "__main__":
    main()
