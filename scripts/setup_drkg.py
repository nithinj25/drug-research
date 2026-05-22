"""
Phase 1 Setup: Download DRKG pre-trained TransE_l2 embeddings.

DRKG (Drug Repurposing Knowledge Graph) — Ioannidis et al., 2020
  - 97,238 entities across 13 databases
  - 5,874,261 triples
  - 107 relation types
  - TransE_l2 embeddings, dim=400

Files downloaded to ./data/drkg/:
  DRKG_TransE_l2_entity.npy   — shape (97238, 400), float32
  DRKG_TransE_l2_relation.npy — shape (107,   400), float32
  entities.tsv                — "index<TAB>entity_name"
  relations.tsv               — "index<TAB>relation_name"

Run from agent_only/: python scripts/setup_drkg.py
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

DRKG_DIR = AGENT_ROOT / "data" / "drkg"

# The embeddings live inside the main DRKG tar.gz archive
DRKG_TAR_URL = "https://dgl-data.s3-us-west-2.amazonaws.com/dataset/DRKG/drkg.tar.gz"
DRKG_TAR_PATH = AGENT_ROOT / "data" / "drkg.tar.gz"

# Files we need — all inside embed/ within the tar
EMBED_FILES = [
    "DRKG_TransE_l2_entity.npy",
    "DRKG_TransE_l2_relation.npy",
    "entities.tsv",
    "relations.tsv",
]

EXPECTED_SHAPES = {
    "DRKG_TransE_l2_entity.npy":   (97238, 400),
    "DRKG_TransE_l2_relation.npy": (107,   400),
}


def download_tar(url: str, dest: Path, chunk_size: int = 1 << 20) -> bool:
    """Stream-download url to dest with a progress bar."""
    try:
        import requests
    except ImportError:
        logger.error("'requests' not installed. Run: pip install requests")
        return False
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            bar = "#" * int(pct // 2)
                            print(f"\r    [{bar:<50}] {pct:5.1f}%  "
                                  f"{downloaded/1e6:.0f}/{total/1e6:.0f} MB",
                                  end="", flush=True)
            print()
        return True
    except Exception as e:
        logger.warning(f"Download failed: {e}")
        return False


def extract_embed(tar_path: Path) -> bool:
    """Extract only the embed/ folder from drkg.tar.gz into DRKG_DIR."""
    import tarfile
    DRKG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            members = tar.getmembers()
            embed_members = [m for m in members
                             if "/embed/" in m.name or m.name.startswith("embed/")]
            if not embed_members:
                # Try flat listing (some tars put files at root)
                embed_members = [m for m in members
                                 if any(m.name.endswith(f) for f in EMBED_FILES)]
            if not embed_members:
                logger.error("Could not find embed/ folder in tar — check tar structure:")
                for m in members[:20]:
                    print(f"    {m.name}")
                return False

            for member in embed_members:
                filename = Path(member.name).name
                if filename not in EMBED_FILES:
                    continue
                dest = DRKG_DIR / filename
                if dest.exists():
                    print(f"    [SKIP] {filename} already extracted")
                    continue
                print(f"    Extracting {filename} ...")
                src = tar.extractfile(member)
                if src:
                    with open(dest, "wb") as f:
                        while True:
                            chunk = src.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
        return True
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False


def all_files_present() -> bool:
    return all((DRKG_DIR / f).exists() for f in EMBED_FILES)


def setup_drkg() -> bool:
    DRKG_DIR.mkdir(parents=True, exist_ok=True)

    if all_files_present():
        print("  All DRKG embed files already present — skipping download.")
        return True

    # Download tar if needed
    if not DRKG_TAR_PATH.exists():
        print(f"  Downloading drkg.tar.gz (~1.7 GB) from AWS S3 ...")
        ok = download_tar(DRKG_TAR_URL, DRKG_TAR_PATH)
        if not ok:
            return False
    else:
        sz = DRKG_TAR_PATH.stat().st_size / 1e9
        print(f"  drkg.tar.gz already downloaded ({sz:.1f} GB) — skipping download.")

    # Extract embed/ files
    print("  Extracting embed files from tar ...")
    return extract_embed(DRKG_TAR_PATH)


def verify_drkg() -> None:
    """Load and spot-check the DRKG embeddings."""
    try:
        import numpy as np
        entity_emb = np.load(DRKG_DIR / "DRKG_TransE_l2_entity.npy")
        rel_emb    = np.load(DRKG_DIR / "DRKG_TransE_l2_relation.npy")
        print(f"\n  entity_emb shape:   {entity_emb.shape}   (expected: (97238, 400))")
        print(f"  relation_emb shape: {rel_emb.shape}   (expected: (107, 400))")

        n_entities = 0
        with open(DRKG_DIR / "entities.tsv", encoding="utf-8") as f:
            for line in f:
                n_entities += 1
        print(f"  entities.tsv lines: {n_entities}   (expected: 97238)")

        # Spot-check sildenafil (DB00203)
        drug_entity   = "Compound::drugbank:DB00203"
        disease_entity = "Disease::MESH:D000081029"

        entity_to_id: dict = {}
        with open(DRKG_DIR / "entities.tsv", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    name, idx = parts
                    entity_to_id[name] = int(idx)

        if drug_entity in entity_to_id and disease_entity in entity_to_id:
            h = entity_emb[entity_to_id[drug_entity]]
            t = entity_emb[entity_to_id[disease_entity]]
            print(f"\n  Sildenafil emb L2 norm: {float(np.linalg.norm(h)):.4f}")
            print(f"  PAH      emb L2 norm: {float(np.linalg.norm(t)):.4f}")
            print("  [OK] Drug and disease entities found in DRKG.")
        else:
            print(f"\n  [WARN] Sildenafil ({drug_entity}) or PAH ({disease_entity}) "
                  "not found in entities.tsv — check DRKG version.")

    except Exception as e:
        print(f"\n  Verification error: {e}")


def main():
    print("=" * 60)
    print("DRKG TransE_l2 Embedding Setup")
    print("=" * 60)
    print(f"Target directory: {DRKG_DIR}\n")

    ok = setup_drkg()

    if ok:
        print("\n[1/2] Download + extraction complete. Verifying...")
        verify_drkg()
        print("\n[2/2] Done. DRKG scorer is ready.")
        print(
            "\nNext step: run scripts/setup_ml.py to smoke-test "
            "with DRKG as the active KG scorer.\n"
        )
    else:
        print(
            "\n[FAIL] Setup incomplete. Try manually:\n"
            "  wget https://dgl-data.s3-us-west-2.amazonaws.com/dataset/DRKG/drkg.tar.gz\n"
            "  tar xzf drkg.tar.gz embed/\n"
            "  mv embed/*.npy embed/*.tsv data/drkg/\n"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
