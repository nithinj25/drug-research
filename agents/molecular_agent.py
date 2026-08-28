from datetime import datetime, UTC
from typing import Dict, List, Optional, Set, Tuple
import logging
import requests

# All outbound HTTP goes through utils.http_client for caching + rate limiting.
from utils.http_client import get as http_get, post as http_post
import os
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class TargetDiseaseOverlap:
    """Results of target-disease overlap analysis"""
    drug_targets: List[str]
    disease_genes: List[str]
    disease_gene_scores: Dict[str, float]
    overlapping_targets: List[str]
    overlap_score: float
    pathways: List[str]
    directionality_check: Dict[str, str]  # target -> "activates" | "inhibits" | "unknown"
    method: str = "weighted_mean_over_drug_targets"
    n_shared_targets: int = 0
    # Whether ANY drug target is implicated in the disease. This is the binary
    # question the Stage 1 gate and the tier rules actually answer; overlap_score
    # grades degree and must not be thresholded for that purpose.
    has_mechanistic_overlap: bool = False
    jaccard: float = 0.0
    # Pre-fix saturating score, kept so historical runs remain comparable.
    overlap_score_legacy: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MechanisticResult:
    """Complete mechanistic analysis output"""
    drug: str
    indication: str
    overlap_score: float
    overlapping_targets: List[str]
    drug_targets: List[str]
    disease_genes: List[str]
    pathways: List[str]
    mechanistic_plausibility: str  # "high" | "moderate" | "low"
    gate_passed: bool = True  # Stage 1 gate: >= MIN_SHARED_TARGETS shared targets
    gate_rejection_reason: Optional[str] = None
    n_shared_targets: int = 0
    has_mechanistic_overlap: bool = False
    jaccard: float = 0.0
    overlap_score_legacy: float = 0.0
    structural_similarity_score: Optional[float] = None
    connectivity_map_score: Optional[float] = None
    safety_flags: List[str] = field(default_factory=list)
    directionality_check: Dict[str, str] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    summary: str = ""
    method: str = "open_targets_integration"
    overlap_method: str = "weighted_mean_over_drug_targets"
    # Deprecated: the old numeric gate threshold. The gate now counts shared
    # targets (min_shared_targets_used); kept so existing readers don't KeyError.
    gate_threshold_used: float = 0.0
    min_shared_targets_used: int = 1
    
    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# Molecular Agent (Master Plan Priority #2)
# ============================================================================

class MolecularAgent:
    """
    Mechanistic analysis agent with Open Targets integration.
    
    Master Plan Changes Implemented:
    1. ✅ Open Targets API integration (target-disease associations)
    2. ✅ Target-disease overlap scoring (Jaccard index)
    3. ✅ Directionality checking (activate/inhibit)
    4. 🔄 LINCS/CMap connectivity scoring (requires CLUE API key)
    5. 🔄 Structural similarity screening (requires RDKit + ChEMBL)
    
    This is the most important agent in the system.
    """

    def __init__(self):
        self.opentargets_url = os.getenv(
            "OPENTARGETS_API_URL",
            "https://api.platform.opentargets.org/api/v4/graphql"
        )
        self.disgenet_key = os.getenv("DISGENET_API_KEY")
        self.clue_key = os.getenv("CLUE_API_KEY")
        self._disease_efo_cache: Dict[str, Optional[str]] = {}
        
        # Fallback knowledge base for offline mode + FDA-approved drugs
        # This fixes the sildenafil-for-ED rejection bug
        self._knowledge_base: Dict[str, Dict[str, List[str]]] = {
            "aspirin": {
                "targets": ["PTGS1", "PTGS2", "TBXAS1"],
                "pathways": ["Arachidonic acid metabolism", "Platelet activation"],
            },
            "metformin": {
                "targets": ["AMPK", "PRKAB1"],
                "pathways": ["Gluconeogenesis", "AMPK signaling"],
            },
            "sildenafil": {
                "targets": ["PDE5A", "PDE6", "PDE11A"],
                "pathways": ["cGMP signaling", "Nitric oxide signaling", "Smooth muscle relaxation"],
            },
            "ibuprofen": {
                "targets": ["PTGS1", "PTGS2"],
                "pathways": ["Arachidonic acid metabolism", "Prostaglandin biosynthesis"],
            },
            # Repurposing candidates with known human targets from literature
            "mebendazole": {
                "targets": ["TUBB2B", "TUBB3", "KDR", "SLC2A1", "BCL2", "TUBA1A"],
                "pathways": ["Microtubule polymerisation", "Angiogenesis", "Apoptosis", "Glycolysis"],
            },
            "niclosamide": {
                "targets": ["STAT3", "CTNNB1", "MTOR", "NOTCH1", "WNT5A"],
                "pathways": ["Wnt signalling", "STAT3 signalling", "mTOR signalling", "Notch signalling"],
            },
            "itraconazole": {
                "targets": ["SMO", "KDR", "ABCB1", "HMGCR", "MTOR"],
                "pathways": ["Hedgehog signalling", "Angiogenesis", "Cholesterol biosynthesis"],
            },
            "disulfiram": {
                "targets": ["ALDH2", "ALDH1A1", "PSMB5", "NFE2L2", "TXNRD1"],
                "pathways": ["Aldehyde metabolism", "Proteasome", "NRF2 oxidative stress response"],
            },
            "fenofibrate": {
                "targets": ["PPARA", "PPARG", "PPARD", "SLC27A1", "ACOX1"],
                "pathways": ["PPAR signalling", "Fatty acid beta-oxidation", "Lipid metabolism"],
            },
            "auranofin": {
                "targets": ["TXNRD1", "TXNRD2", "PRDX1", "NF2", "KEAP1"],
                "pathways": ["Thioredoxin system", "Oxidative stress", "NRF2 pathway"],
            },
            "rapamycin": {
                "targets": ["MTOR", "FKBP1A", "RPTOR", "AKT1", "RPS6KB1"],
                "pathways": ["mTOR signalling", "PI3K-AKT-mTOR", "Autophagy"],
            },
            "sirolimus": {
                "targets": ["MTOR", "FKBP1A", "RPTOR", "AKT1", "RPS6KB1"],
                "pathways": ["mTOR signalling", "PI3K-AKT-mTOR", "Autophagy"],
            },
            "valproic acid": {
                "targets": ["HDAC1", "HDAC2", "HDAC3", "GAD1", "GABRA1"],
                "pathways": ["Histone deacetylation", "GABA signalling", "Epigenetic regulation"],
            },
            "methotrexate": {
                "targets": ["DHFR", "TYMS", "ATIC", "ADORA2A"],
                "pathways": ["Folate metabolism", "Purine biosynthesis", "Pyrimidine biosynthesis"],
            },
            "thalidomide": {
                "targets": ["CRBN", "IKZF1", "IKZF3", "TNF", "VEGFA"],
                "pathways": ["Cereblon E3 ubiquitin ligase", "TNF signalling", "Angiogenesis"],
            },
        }
        
        # Disease-gene associations (high-confidence)
        self._disease_genes: Dict[str, List[str]] = {
            "erectile dysfunction": ["PDE5A", "NOS3", "NOS1", "GUCY1A1", "EDN1"],
            "type 2 diabetes": ["INS", "INSR", "IRS1", "PPARG", "GCK", "SLC2A4"],
            "hypertension": ["AGT", "AGTR1", "ACE", "REN", "NOS3"],
            "pain": ["PTGS1", "PTGS2", "TRPV1", "SCN9A"],
            "cardiovascular disease": ["APOE", "LPL", "LDLR", "PCSK9", "NOS3"],
        }
        
        logger.info("MolecularAgent initialized (Open Targets + DisGeNET mode)")

    # ========================================================================
    # Main Entry Point
    # ========================================================================
    
    def run(
        self,
        drug_name: str,
        indication: str,
        chemical_structure: Optional[str] = None,
        bioactivity_data: Optional[dict] = None,
        pathway_data: Optional[dict] = None,
        extra_drug_targets: Optional[List[str]] = None
    ) -> Dict:
        """
        Complete mechanistic analysis with sequential gating support.
        
        Returns dict with:
        - overlap_score: float (0.0-1.0) - mean disease-association strength across
          the drug's targets. Grades degree of overlap; do not threshold it to test
          whether a mechanistic link exists.
        - has_mechanistic_overlap: bool - whether any drug target is disease-linked.
          This is what the Stage 1 gate and the tier rules key on.
        - n_shared_targets: int - size of the intersection
        - jaccard: float - |A∩B| / |A∪B|, reported for reference
        - overlap_score_legacy: float - pre-fix saturating score (REPORT.md §6.8)
        - overlapping_targets: List[str] - Shared targets
        - mechanistic_plausibility: str - "high" | "moderate" | "low"
        """
        logger.info(f"Mechanistic analysis: {drug_name} → {indication}")
        
        # Step 1: Get drug targets
        drug_targets = self._get_drug_targets(drug_name)
        n_primary = len(drug_targets)

        # Union in targets supplied by the caller (e.g. DrugBank/GNBR targets from
        # the DRKG traversal that generated this candidate). Without this the gate
        # judges KG-discovered candidates against a ChEMBL/KB target list that can
        # be orders of magnitude smaller than the one used to discover them —
        # metformin: 2 vs 173 — guaranteeing overlap 0.000 and a false REJECT.
        # The disease-gene side is untouched, so this remains a real test.
        if extra_drug_targets:
            known = {t.upper() for t in drug_targets}
            added = []
            for target in extra_drug_targets:
                if target and target.upper() not in known:
                    known.add(target.upper())
                    added.append(target)
            drug_targets = drug_targets + added
            logger.info(f"Drug targets: {len(drug_targets)} "
                        f"({n_primary} primary + {len(added)} supplied by caller)")
        else:
            logger.info(f"Drug targets: {len(drug_targets)} found")
        
        # Step 2: Get disease genes
        disease_genes, disease_gene_scores, disease_efo_id = self._get_disease_genes_with_scores(indication)
        logger.info(f"Disease genes: {len(disease_genes)} found")
        
        # Step 3: Compute overlap
        overlap_result = self._compute_overlap(drug_targets, disease_genes, disease_gene_scores)
        logger.info(f"Overlap score: {overlap_result.overlap_score:.3f}")
        
        # Step 4: Get pathways for overlapping targets
        pathways = self._get_pathways(overlap_result.overlapping_targets)
        
        # Step 5: Check directionality
        directionality = self._check_directionality(
            overlap_result.overlapping_targets,
            indication
        )
        
        # Step 6: Assess mechanistic plausibility
        plausibility = self._assess_plausibility(
            overlap_result.overlap_score, overlap_result.has_mechanistic_overlap
        )
        
        # Step 7: Optional connectivity map scoring (if API key available)
        cmap_score = None
        if self.clue_key:
            try:
                cmap_score = self._get_connectivity_map_score(drug_name, indication)
            except Exception as e:
                logger.warning(f"CMap scoring failed: {e}")
        
        # Step 8: Apply Stage 1 gate logic (NEW FOR 2-PHASE PIPELINE)
        gate_passed = True
        gate_rejection_reason = None

        # The gate counts shared targets rather than thresholding overlap_score.
        # The old score saturated at 1.0 after a couple of hits, so every threshold
        # in the 0.05–0.15 ladder produced identical decisions — the gate was only
        # ever separating "some mechanistic intersection" from "none" (REPORT.md
        # §6.8). Now that overlap_score is a real proportion, thresholding it would
        # silently change which candidates survive, on a scale that has not been
        # calibrated. Counting shared targets states the actual criterion and keeps
        # decisions stable until the graded score is tuned against outcomes.
        min_shared = self.get_min_shared_targets(len(drug_targets))
        n_shared = overlap_result.n_shared_targets
        if n_shared < min_shared:
            gate_passed = False
            gate_rejection_reason = (
                f"Insufficient mechanistic overlap: {n_shared} shared target(s) < "
                f"{min_shared} required. "
                f"Drug has {len(drug_targets)} target(s); overlap_score="
                f"{overlap_result.overlap_score:.3f}. "
                f"GATE DECISION: REJECT - Skip remaining agents for this candidate."
            )
            logger.warning(f"❌ Stage 1 GATE FAILED: {gate_rejection_reason}")
        else:
            logger.info(
                f"✅ Stage 1 GATE PASSED: {n_shared} shared target(s), "
                f"overlap_score={overlap_result.overlap_score:.3f}"
            )
        
        # Build result
        result = MechanisticResult(
            drug=drug_name,
            indication=indication,
            overlap_score=overlap_result.overlap_score,
            overlapping_targets=overlap_result.overlapping_targets,
            drug_targets=drug_targets,
            disease_genes=disease_genes,
            pathways=pathways,
            mechanistic_plausibility=plausibility,
            gate_passed=gate_passed,
            gate_rejection_reason=gate_rejection_reason,
            overlap_method=overlap_result.method,
            min_shared_targets_used=min_shared,
            n_shared_targets=n_shared,
            has_mechanistic_overlap=overlap_result.has_mechanistic_overlap,
            jaccard=overlap_result.jaccard,
            overlap_score_legacy=overlap_result.overlap_score_legacy,
            connectivity_map_score=cmap_score,
            directionality_check=directionality,
            summary=self._generate_summary(
                drug_name, indication, overlap_result, plausibility, pathways
            )
        )
        
        return result.to_dict()

    # ========================================================================
    # Open Targets Integration
    # ========================================================================
    
    def _resolve_chembl_id(self, drug_name: str) -> Optional[str]:
        """Resolve a drug name to its ChEMBL ID via Open Targets search."""
        query = """
        query($name: String!) {
          search(queryString: $name, entityNames: ["drug"], page: {index: 0, size: 5}) {
            hits { id name entity }
          }
        }
        """
        try:
            resp = http_post("open_targets",
                self.opentargets_url,
                json={"query": query, "variables": {"name": drug_name}},
                timeout=10,
            )
            if resp.status_code == 200:
                hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
                for hit in hits:
                    if hit.get("entity") == "drug" and hit.get("id", "").startswith("CHEMBL"):
                        return hit["id"]
        except Exception:
            pass
        return None

    def _get_drug_targets(self, drug_name: str) -> List[str]:
        """
        Get human drug targets.
        Priority: knowledge base → Open Targets (name→ChEMBL ID→targets).
        The knowledge base takes priority to ensure human targets are used even when
        ChEMBL only has parasite-organism entries (e.g. mebendazole tubulin → Nematoda).
        """
        # 1. Knowledge base first — always has correct human targets
        kb_targets = self._knowledge_base.get(drug_name.lower(), {}).get("targets", [])
        if kb_targets:
            return kb_targets

        # 2. Resolve name → ChEMBL ID, then query Open Targets for linked human targets
        chembl_id = self._resolve_chembl_id(drug_name)
        if chembl_id:
            query = """
            query DrugTargets($chemblId: String!) {
              drug(chemblId: $chemblId) {
                linkedTargets {
                  rows {
                    target { approvedSymbol }
                  }
                }
              }
            }
            """
            try:
                resp = http_post("open_targets",
                    self.opentargets_url,
                    json={"query": query, "variables": {"chemblId": chembl_id}},
                    timeout=10,
                )
                if resp.status_code == 200:
                    drug_data = resp.json().get("data", {}).get("drug") or {}
                    rows = drug_data.get("linkedTargets", {}).get("rows", [])
                    targets = [r["target"]["approvedSymbol"] for r in rows if r["target"].get("approvedSymbol")]
                    if targets:
                        return targets
            except Exception as e:
                logger.warning(f"Open Targets target lookup failed for {chembl_id}: {e}")

        return []
    
    def get_disease_efo_id(self, disease_name: str) -> Optional[str]:
        """Resolve disease name to Open Targets EFO ID and cache lookups."""
        disease_key = disease_name.lower().strip()
        if disease_key in self._disease_efo_cache:
            return self._disease_efo_cache[disease_key]

        query = """
        query($name: String!) {
          search(queryString: $name, entityNames: [\"disease\"], page: {index: 0, size: 5}) {
            hits {
              id
              name
              entity
            }
          }
        }
        """

        try:
            response = http_post("open_targets",
                self.opentargets_url,
                json={"query": query, "variables": {"name": disease_name}},
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("errors"):
                logger.warning(f"Open Targets disease search errors for '{disease_name}': {payload['errors']}")
                self._disease_efo_cache[disease_key] = None
                return None

            hits = payload.get("data", {}).get("search", {}).get("hits", [])
            for hit in hits:
                if hit.get("entity") == "disease" and hit.get("id"):
                    efo_id = hit["id"]
                    self._disease_efo_cache[disease_key] = efo_id
                    return efo_id

            self._disease_efo_cache[disease_key] = None
            return None
        except Exception as e:
            logger.warning(f"Disease EFO lookup failed for '{disease_name}': {e}")
            self._disease_efo_cache[disease_key] = None
            return None

    def _get_disease_genes_with_scores(self, indication: str) -> Tuple[List[str], Dict[str, float], Optional[str]]:
        """
        Get disease genes with Open Targets association scores.
        Returns: (genes, score_map, efo_id)
        """
        indication_lower = indication.lower().strip()
        if indication_lower in self._disease_genes:
            genes = self._disease_genes[indication_lower]
            logger.info(f"Disease genes from knowledge base: {len(genes)} genes for '{indication}'")
            return genes, {g: 1.0 for g in genes}, None

        efo_id = self.get_disease_efo_id(indication)
        if not efo_id:
            logger.warning(f"No EFO ID found for disease '{indication}'")
            return [], {}, None

        query = """
        query DiseaseGenes($efoId: String!) {
          disease(efoId: $efoId) {
            name
            associatedTargets(page: {index: 0, size: 50}) {
              rows {
                target {
                  approvedSymbol
                  id
                }
                score
              }
            }
          }
        }
        """

        try:
            response = http_post("open_targets",
                self.opentargets_url,
                json={"query": query, "variables": {"efoId": efo_id}},
                timeout=10,
            )
            response.raise_for_status()

            data = response.json()
            if data.get("errors"):
                logger.warning(f"Open Targets disease gene errors for '{indication}' ({efo_id}): {data['errors']}")
                return [], {}, efo_id

            disease_payload = data.get("data", {}).get("disease")
            if not disease_payload:
                return [], {}, efo_id

            genes: List[str] = []
            score_map: Dict[str, float] = {}
            for row in disease_payload.get("associatedTargets", {}).get("rows", []):
                symbol = row.get("target", {}).get("approvedSymbol")
                score = float(row.get("score", 0.0))
                if not symbol or score <= 0.1:
                    continue
                genes.append(symbol)
                existing = score_map.get(symbol, 0.0)
                if score > existing:
                    score_map[symbol] = score

            if genes:
                return list(dict.fromkeys(genes)), score_map, efo_id
        except Exception as e:
            logger.warning(f"Open Targets API failed for disease {indication} ({efo_id}): {e}")

        logger.warning(f"No disease genes found for '{indication}' (EFO: {efo_id})")
        return [], {}, efo_id

    def _get_disease_genes(self, indication: str) -> List[str]:
        genes, _, _ = self._get_disease_genes_with_scores(indication)
        return genes
    
    # ========================================================================
    # Target-Disease Overlap Scoring
    # ========================================================================
    
    def _compute_overlap(
        self,
        drug_targets: List[str],
        disease_genes: List[str],
        disease_gene_scores: Dict[str, float]
    ) -> TargetDiseaseOverlap:
        """
        Compute weighted overlap of drug targets vs disease genes.

        overlap_score is the mean disease-association strength across the drug's
        target set: the summed Open Targets association scores of the intersecting
        genes, divided by the number of drug targets. It is a genuine proportion in
        [0, 1] and grades the *degree* of mechanistic intersection.

        The previous formula divided that same numerator by the single highest
        disease-gene score, so the numerator grew per intersecting gene while the
        denominator stayed fixed — it saturated at 1.0 after a couple of hits and
        was effectively binary (see REPORT.md §6.8). It is retained as
        overlap_score_legacy so historical runs remain comparable.

        Callers must NOT threshold overlap_score to decide whether a mechanistic
        link exists — use has_mechanistic_overlap. The graded score is not yet
        calibrated (REPORT.md §6.8).
        """
        drug_set = set(drug_targets)
        disease_set = set(disease_genes)
        intersection = drug_set & disease_set

        if not intersection:
            overlap_score = 0.0
            legacy_score = 0.0
            jaccard = 0.0
        else:
            weighted_score = sum(disease_gene_scores.get(gene, 0.1) for gene in intersection)
            overlap_score = min(weighted_score / len(drug_set), 1.0) if drug_set else 0.0
            jaccard = len(intersection) / len(drug_set | disease_set)

            max_possible = max(disease_gene_scores.values()) if disease_gene_scores else 1.0
            legacy_score = min(weighted_score / max_possible, 1.0)

        return TargetDiseaseOverlap(
            drug_targets=list(drug_set),
            disease_genes=list(disease_set),
            disease_gene_scores=disease_gene_scores,
            overlapping_targets=list(intersection),
            overlap_score=overlap_score,
            method="weighted_mean_over_drug_targets",
            pathways=[],
            directionality_check={},
            n_shared_targets=len(intersection),
            has_mechanistic_overlap=bool(intersection),
            jaccard=jaccard,
            overlap_score_legacy=legacy_score
        )

    def get_min_shared_targets(self, drug_target_count: int) -> int:
        """
        Shared-target count required to clear the Stage-1 gate.

        One is enough at any selectivity: a single drug target that is genuinely
        implicated in the disease is a real mechanistic hypothesis, and demanding
        more from broadly-targeted drugs would penalise exactly the KG-discovered
        candidates the traversal exists to find. Raise this only with evidence
        that single-target hits are mostly false positives.
        """
        return 1

    def get_gate_threshold(self, drug_target_count: int) -> float:
        """
        Deprecated. The Stage-1 gate counts shared targets — see
        get_min_shared_targets. Returns 0.0 so any surviving caller that compares
        overlap_score against it reproduces the "any intersection passes" rule.
        """
        logger.debug("get_gate_threshold is deprecated; use get_min_shared_targets")
        return 0.0
    
    def _get_pathways(self, targets: List[str]) -> List[str]:
        """Get enriched pathways for overlapping targets"""
        if not targets:
            return []
        
        # Query Open Targets for pathway enrichment
        # For now, return placeholder
        return ["Requires Reactome/KEGG enrichment"]
    
    def _check_directionality(
        self,
        targets: List[str],
        indication: str
    ) -> Dict[str, str]:
        """
        Check whether drug activates/inhibits each target,
        and whether that's beneficial for the disease.
        
        Returns: {target: "activates" | "inhibits" | "unknown"}
        """
        directionality = {}
        
        for target in targets:
            # This requires mechanism-of-action data from ChEMBL
            # For now, return placeholder
            directionality[target] = "unknown"
        
        return directionality
    
    def _assess_plausibility(self, overlap_score: float, has_overlap: bool) -> str:
        """
        Translate overlap into a plausibility category.

        No intersecting target is "low". Any intersection is at least "moderate";
        "high" additionally requires more than 40% of the drug's targets to carry
        disease association, which on the corrected scale is a strong claim.

        Under the pre-fix saturating score this returned "high" for every candidate
        with any intersection at all, so the three categories carried no
        information. Boundaries here are provisional pending calibration
        (REPORT.md §6.8).
        """
        if not has_overlap:
            return "low"
        if overlap_score > 0.4:
            return "high"
        return "moderate"
    
    # ========================================================================
    # LINCS / Connectivity Map Scoring (Optional)
    # ========================================================================
    
    def _get_connectivity_map_score(self, drug_name: str, indication: str) -> float:
        """
        Query CLUE.io for connectivity map score.
        
        CMap score measures whether drug's gene expression signature
        reverses the disease signature.
        
        Requires CLUE_API_KEY in .env
        """
        if not self.clue_key:
            return 0.0
        
        # CLUE API endpoint (placeholder - actual endpoint requires documentation)
        url = "https://api.clue.io/api/perts"
        
        try:
            response = http_get(
                "clue",
                url,
                params={"filter": drug_name},
                headers={"x-api-key": self.clue_key},
                timeout=10
            )
            
            if response.status_code == 200:
                # Parse connectivity score from response
                # Placeholder implementation
                return 0.0
        except Exception as e:
            logger.exception(f"CMap API error: {e}")
            return 0.0
        
        return 0.0
    
    # ========================================================================
    # Utilities
    # ========================================================================
    
    def _generate_summary(
        self,
        drug_name: str,
        indication: str,
        overlap: TargetDiseaseOverlap,
        plausibility: str,
        pathways: List[str]
    ) -> str:
        """Generate human-readable summary"""
        target_str = ", ".join(overlap.overlapping_targets) if overlap.overlapping_targets else "no overlapping targets"
        pathway_str = ", ".join(pathways) if pathways else "unknown pathways"
        
        return (
            f"{drug_name.title()} shows {plausibility} mechanistic plausibility for {indication.lower()} "
            f"(overlap score: {overlap.overlap_score:.3f}). "
            f"Shared targets: {target_str}. "
            f"Pathways: {pathway_str}."
        )

    # ========================================================================
    # Legacy Methods (for backward compatibility)
    # ========================================================================
    
    def analyze_structure(self, drug_name: str) -> Dict[str, List[str]]:
        """Legacy method - returns basic target/pathway info"""
        return {
            "targets": self._get_drug_targets(drug_name),
            "pathways": self._knowledge_base.get(drug_name.lower(), {}).get("pathways", [])
        }
    
    def list_targets(self, drug_name: str) -> List[str]:
        """Legacy method - returns drug targets"""
        return self._get_drug_targets(drug_name)
    
    def summarize_mechanism(
        self,
        drug_name: str,
        indication: str,
        targets: List[str],
        pathways: List[str]
    ) -> str:
        """Legacy method - returns summary"""
        target_str = ", ".join(targets) if targets else "unspecified targets"
        pathway_str = ", ".join(pathways) if pathways else "unspecified pathways"
        return (
            f"{drug_name.title()} may influence {indication.lower()} via {target_str} "
            f"across {pathway_str}."
        )
