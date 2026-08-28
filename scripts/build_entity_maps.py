"""
Build human-readable name maps for DRKG entities.

Replaces the hand-typed DRUG_TO_DRKG (127 entries) / DISEASE_TO_DRKG (151 entries)
dicts in ml/rotate_scorer.py, which capped discovery to a curated list even though
DRKG carries 5,103 disease entities and ~39k genes.

Resolution is deterministic — no search step needed:
    MeSH descriptor  D003550  ->  NCBI mesh UID  68003550
    MeSH supplementary C063419 ->  NCBI mesh UID  67063419
    Entrez gene      7157     ->  NCBI gene  UID  7157
    DOID:1612                 ->  Disease Ontology release (offline, no API)

DOID matters because the DRKG walk traverses DOID disease nodes as well as
MeSH ones. With MeSH-only maps, disease_name() returned the bare identifier
("DOID:4321") and those leaked into candidate lists as if they were names.
Resolving them from the offline DO release costs no API budget, and its
MeSH/UMLS xrefs are recorded on the way through — that crosswalk is needed
later anyway.

Output: data/entity_maps.json
    {
      "diseases": {"Disease::MESH:D003550": {"name": "Cystic Fibrosis",
                                             "synonyms": [...]},
                   "Disease::DOID:1612":    {"name": "breast cancer",
                                             "synonyms": [...],
                                             "xrefs": ["MESH:D001943", ...]}},
      "genes":    {"Gene::7157": {"symbol": "TP53",
                                  "description": "tumor protein p53"}},
      "disease_name_to_entity": {"cystic fibrosis": "Disease::MESH:D003550", ...}
    }

The script is resumable: re-running only fetches entities missing from the
existing output, so an interrupted run costs nothing.

Usage (from agent_only/):
    python scripts/build_entity_maps.py            # diseases + genes
    python scripts/build_entity_maps.py --diseases-only
    python scripts/build_entity_maps.py --fetch-doid   # download the DO release
    python scripts/build_entity_maps.py --output /tmp/probe.json   # don't clobber
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

ENTITIES_TSV = AGENT_ROOT / "data" / "drkg" / "entities.tsv"
OUTPUT_JSON = AGENT_ROOT / "data" / "entity_maps.json"

# Disease Ontology release, OBO Graphs JSON. A fixed, citable artifact rather
# than a live API, which is what a reproducible run needs.
DOID_JSON = AGENT_ROOT / "data" / "doid.json"
DOID_URL = "https://purl.obolibrary.org/obo/doid.json"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
BATCH_SIZE = 200
MAX_RETRIES = 3

# NCBI allows 3 req/s anonymously, 10 req/s with an API key.
import os
_API_KEY = os.getenv("NCBI_API_KEY", "")
_DELAY = 0.11 if _API_KEY else 0.36


def _fetch(db: str, uids: List[str]) -> Dict:
    """One esummary call. Returns the 'result' dict, or {} on persistent failure."""
    params = {"db": db, "id": ",".join(uids), "retmode": "json"}
    if _API_KEY:
        params["api_key"] = _API_KEY
    url = f"{EUTILS}?{urllib.parse.urlencode(params)}"

    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.load(resp).get("result", {})
        except Exception as exc:
            if attempt == MAX_RETRIES - 1:
                print(f"    ! batch failed after {MAX_RETRIES} tries: {exc}")
                return {}
            time.sleep(2 ** attempt)
    return {}


def _batched(items: List, size: int) -> Iterable[List]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def mesh_uid(mesh_id: str) -> str:
    """D003550 -> 68003550 (descriptor);  C063419 -> 67063419 (supplementary)."""
    prefix, digits = mesh_id[0], mesh_id[1:]
    if prefix == "D":
        return "68" + digits
    if prefix == "C":
        return "67" + digits
    return ""


def load_entities() -> Dict[str, List[str]]:
    """Split entities.tsv into disease / gene buckets."""
    if not ENTITIES_TSV.exists():
        raise FileNotFoundError(
            f"{ENTITIES_TSV} not found. Run scripts/setup_drkg.py first."
        )

    diseases, doid_diseases, genes = [], [], []
    with open(ENTITIES_TSV, encoding="utf-8") as fh:
        for line in fh:
            entity = line.split("\t")[0].strip()
            if entity.startswith("Disease::MESH:"):
                diseases.append(entity)
            elif entity.startswith("Disease::DOID:"):
                doid_diseases.append(entity)
            elif entity.startswith("Gene::"):
                gid = entity[6:]
                if gid.isdigit():          # Entrez only; skips Gene::drugbank:* ids
                    genes.append(entity)
    return {"diseases": diseases, "doid_diseases": doid_diseases, "genes": genes}


def fetch_doid_release(dest: Path = DOID_JSON) -> Path:
    """Download the DO release once. ~30MB, no key, no rate limit."""
    print(f"  downloading Disease Ontology release -> {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with urllib.request.urlopen(DOID_URL, timeout=120) as response:
        tmp.write_bytes(response.read())
    tmp.replace(dest)                       # atomic; a killed download leaves no half-file
    print(f"  wrote {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def load_doid_release(path: Path = DOID_JSON) -> Dict[str, Dict]:
    """Parse the DO release into DOID id -> {name, synonyms, xrefs}.

    Obsolete classes are skipped: they still carry labels, and letting a
    deprecated term win a name lookup is how a retired disease name ends up
    on a candidate.
    """
    if not path.exists():
        return {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    resolved: Dict[str, Dict] = {}

    for graph in payload.get("graphs", []):
        for node in graph.get("nodes", []):
            node_id = node.get("id", "")
            if "DOID_" not in node_id or node.get("type") != "CLASS":
                continue

            meta = node.get("meta") or {}
            if meta.get("deprecated"):
                continue

            label = node.get("lbl")
            if not label:
                continue

            doid = "DOID:" + node_id.rsplit("DOID_", 1)[1]
            synonyms = [
                s["val"] for s in meta.get("synonyms", [])
                if s.get("val") and s.get("pred") in ("hasExactSynonym", "hasNarrowSynonym")
            ]
            xrefs = [x["val"] for x in meta.get("xrefs", []) if x.get("val")]

            resolved[doid] = {
                "name": label,
                "synonyms": synonyms,
                "xrefs": xrefs,
            }

    return resolved


def resolve_doid_diseases(entities: List[str], existing: Dict, doid_map: Dict) -> Dict:
    """DOID entity -> {name, synonyms, xrefs}, entirely offline."""
    if not entities:
        return existing

    todo = [e for e in entities if e not in existing]
    print(f"  DOID diseases: {len(entities):,} total, {len(todo):,} to resolve")
    if not todo:
        return existing

    if not doid_map:
        print(f"    no {DOID_JSON.name} present — run with --fetch-doid to resolve these")
        return existing

    resolved = dict(existing)
    for entity in todo:
        info = doid_map.get(entity.split("Disease::", 1)[1])
        if info:
            resolved[entity] = info

    print(f"    resolved {len(resolved) - len(existing):,} of {len(todo):,}")
    return resolved


def resolve_diseases(entities: List[str], existing: Dict) -> Dict:
    """MeSH entity -> {name, synonyms}. Only fetches what's missing."""
    todo = [e for e in entities if e not in existing]
    print(f"  diseases: {len(entities):,} total, {len(todo):,} to fetch")
    if not todo:
        return existing

    uid_to_entity = {}
    for entity in todo:
        uid = mesh_uid(entity.split("MESH:")[1])
        if uid:
            uid_to_entity[uid] = entity

    resolved = dict(existing)
    uids = list(uid_to_entity)
    for n, batch in enumerate(_batched(uids, BATCH_SIZE), 1):
        result = _fetch("mesh", batch)
        for uid in batch:
            rec = result.get(uid)
            if not isinstance(rec, dict):
                continue
            terms = rec.get("ds_meshterms") or []
            if not terms:
                continue
            resolved[uid_to_entity[uid]] = {
                "name": terms[0],
                "synonyms": terms[1:],
            }
        print(f"    batch {n}/{(len(uids) + BATCH_SIZE - 1) // BATCH_SIZE} "
              f"-> {len(resolved):,} named")
        time.sleep(_DELAY)
    return resolved


def resolve_genes(entities: List[str], existing: Dict) -> Dict:
    """Entrez entity -> {symbol, description}. Only fetches what's missing."""
    todo = [e for e in entities if e not in existing]
    print(f"  genes: {len(entities):,} total, {len(todo):,} to fetch")
    if not todo:
        return existing

    resolved = dict(existing)
    total_batches = (len(todo) + BATCH_SIZE - 1) // BATCH_SIZE
    for n, batch in enumerate(_batched(todo, BATCH_SIZE), 1):
        uids = [e[6:] for e in batch]
        result = _fetch("gene", uids)
        for entity, uid in zip(batch, uids):
            rec = result.get(uid)
            if not isinstance(rec, dict):
                continue
            symbol = rec.get("name")
            if not symbol:
                continue
            resolved[entity] = {
                "symbol": symbol,
                "description": rec.get("description", ""),
                # DRKG mixes species; taxid is the only reliable way to tell
                # human genes from rodent orthologs (symbol casing is not).
                "taxid": (rec.get("organism") or {}).get("taxid"),
            }
        if n % 10 == 0 or n == total_batches:
            print(f"    batch {n}/{total_batches} -> {len(resolved):,} named")
        time.sleep(_DELAY)
    return resolved


def build_reverse_index(diseases: Dict) -> Dict[str, str]:
    """name/synonym (lowercased) -> entity. Canonical names win over synonyms."""
    index: Dict[str, str] = {}
    for entity, info in diseases.items():
        for syn in info.get("synonyms", []):
            index.setdefault(syn.lower().strip(), entity)
    for entity, info in diseases.items():
        index[info["name"].lower().strip()] = entity   # canonical overwrites
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diseases-only", action="store_true")
    parser.add_argument("--fetch-doid", action="store_true",
                        help="download the Disease Ontology release first")
    parser.add_argument("--output", type=Path, default=OUTPUT_JSON,
                        help="write elsewhere instead of clobbering data/entity_maps.json")
    args = parser.parse_args()

    output = args.output

    print(f"Building entity maps from {ENTITIES_TSV.name}")
    if not _API_KEY:
        print("  (no NCBI_API_KEY set — throttling to 3 req/s)")

    buckets = load_entities()

    existing = {}
    if output.exists():
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
            print(f"  resuming from existing {output.name}")
        except Exception as exc:
            print(f"  could not read existing map ({exc}) — rebuilding")

    if args.fetch_doid and not DOID_JSON.exists():
        fetch_doid_release()

    doid_map = load_doid_release()
    if doid_map:
        print(f"  Disease Ontology release: {len(doid_map):,} live classes")

    diseases = resolve_diseases(buckets["diseases"], existing.get("diseases", {}))
    diseases = resolve_doid_diseases(buckets["doid_diseases"], diseases, doid_map)
    genes = (existing.get("genes", {}) if args.diseases_only
             else resolve_genes(buckets["genes"], existing.get("genes", {})))

    payload = {
        "diseases": diseases,
        "genes": genes,
        "disease_name_to_entity": build_reverse_index(diseases),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload), encoding="utf-8")

    total_diseases = len(buckets["diseases"]) + len(buckets["doid_diseases"])
    named_doid = sum(1 for k in diseases if k.startswith("Disease::DOID:"))
    print(f"\nWrote {output}")
    print(f"  diseases named: {len(diseases):,} / {total_diseases:,} "
          f"({named_doid:,} DOID)")
    print(f"  genes named:    {len(genes):,} / {len(buckets['genes']):,}")
    print(f"  searchable disease names/synonyms: {len(payload['disease_name_to_entity']):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
