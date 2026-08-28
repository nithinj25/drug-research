"""
FDA-Approved Drug-Indication Database

Purpose: Track known FDA-approved drug-indication pairs to distinguish
         baseline validation (approved) vs true repurposing cases.
         
This fixes the critical bug where sildenafil-for-ED was rejected
despite being an approved indication.
"""

from typing import Dict, List, Set, Tuple
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Approved Drug-Indication Pairs (High-Confidence Cases)
# ============================================================================

# Format: (drug_name_normalized, indication_normalized) -> approval_info
APPROVED_DRUGS: Dict[Tuple[str, str], Dict] = {
    # PDE-5 Inhibitors
    ("sildenafil", "erectile dysfunction"): {
        "approval_year": 1998,
        "trade_name": "Viagra",
        "sponsor": "Pfizer",
        "mechanism": "PDE5A inhibitor",
        "baseline_case": True,
    },
    ("sildenafil", "pulmonary arterial hypertension"): {
        "approval_year": 2005,
        "trade_name": "Revatio",
        "sponsor": "Pfizer",
        "mechanism": "PDE5A inhibitor",
        "baseline_case": True,
    },
    ("tadalafil", "erectile dysfunction"): {
        "approval_year": 2003,
        "trade_name": "Cialis",
        "sponsor": "Lilly",
        "mechanism": "PDE5A inhibitor",
        "baseline_case": True,
    },
    
    # Antidiabetic Agents
    ("metformin", "type 2 diabetes"): {
        "approval_year": 1995,
        "trade_name": "Glucophage",
        "sponsor": "Bristol-Myers Squibb",
        "mechanism": "AMPK activator / gluconeogenesis inhibitor",
        "baseline_case": True,
    },
    ("metformin", "type 2 diabetes mellitus"): {
        "approval_year": 1995,
        "trade_name": "Glucophage",
        "sponsor": "Bristol-Myers Squibb",
        "mechanism": "AMPK activator / gluconeogenesis inhibitor",
        "baseline_case": True,
    },
    
    # NSAIDs
    ("ibuprofen", "pain"): {
        "approval_year": 1974,
        "trade_name": "Motrin",
        "sponsor": "Boots",
        "mechanism": "COX-1/COX-2 inhibitor",
        "baseline_case": True,
    },
    ("ibuprofen", "inflammation"): {
        "approval_year": 1974,
        "trade_name": "Motrin",
        "sponsor": "Boots",
        "mechanism": "COX-1/COX-2 inhibitor",
        "baseline_case": True,
    },
    ("aspirin", "pain"): {
        "approval_year": 1899,
        "trade_name": "Aspirin",
        "sponsor": "Bayer",
        "mechanism": "COX inhibitor",
        "baseline_case": True,
    },
    ("aspirin", "cardiovascular disease"): {
        "approval_year": 1985,
        "trade_name": "Aspirin",
        "sponsor": "Bayer",
        "mechanism": "Platelet aggregation inhibitor",
        "baseline_case": True,
    },
    
    # Statins
    ("atorvastatin", "hyperlipidemia"): {
        "approval_year": 1996,
        "trade_name": "Lipitor",
        "sponsor": "Pfizer",
        "mechanism": "HMG-CoA reductase inhibitor",
        "baseline_case": True,
    },
    ("atorvastatin", "cardiovascular disease"): {
        "approval_year": 1996,
        "trade_name": "Lipitor",
        "sponsor": "Pfizer",
        "mechanism": "HMG-CoA reductase inhibitor",
        "baseline_case": True,
    },
}


# ============================================================================
# Indication Normalization
# ============================================================================

# Map alternative names to canonical forms.
#
# TRUE SYNONYMS ONLY. Entries that mapped a *specific* disease onto a *broader*
# one were removed, because collapsing them made a genuine repurposing candidate
# look like an already-approved indication and skipped its evaluation entirely:
#
#   "coronary artery disease" -> "cardiovascular disease"   (removed)
#   "heart disease"           -> "cardiovascular disease"   (removed)
#   "diabetes"                -> "type 2 diabetes"          (removed)
#   "pulmonary hypertension"  -> "pulmonary arterial hypertension" (removed)
#
# Aspirin is approved for cardiovascular disease broadly; that does not make
# aspirin -> coronary artery disease an approved indication, and it is exactly
# the kind of candidate the pipeline exists to score. Narrowing is not synonymy.
INDICATION_ALIASES: Dict[str, str] = {
    "ed": "erectile dysfunction",
    "impotence": "erectile dysfunction",
    "male erectile disorder": "erectile dysfunction",

    "diabetes mellitus type 2": "type 2 diabetes",
    "t2dm": "type 2 diabetes",
    "type ii diabetes": "type 2 diabetes",

    "high cholesterol": "hyperlipidemia",
    "hypercholesterolemia": "hyperlipidemia",

    "cvd": "cardiovascular disease",

    "pah": "pulmonary arterial hypertension",
}


# ============================================================================
# Approved Indication Detector
# ============================================================================

class ApprovedIndicationDetector:
    """
    Detects whether a drug-indication pair is FDA-approved.
    
    Critical for distinguishing:
    - Baseline validation cases (already approved)
    - True repurposing candidates (new indication)
    """
    
    def __init__(self, enabled: bool = True):
        """
        Args:
            enabled: when False, is_approved always returns False.

                APPROVED_DRUGS is 11 hand-written pairs across 6 drugs — useful as
                demo baselines, but not a source of truth. A hit short-circuits the
                whole evaluation with a fixed composite of 0.95, so on any drug list
                beyond those 6 it produces unearned scores for whatever happens to
                collide with the table. Evaluation runs must leave this off and rely
                on ChEMBL's approved_indications (max_phase_for_ind >= 4) instead,
                which the candidate merge already filters against.
        """
        self.enabled = enabled
        self.approved_pairs = APPROVED_DRUGS
        self.indication_aliases = INDICATION_ALIASES
        if enabled:
            logger.info(f"ApprovedIndicationDetector: Loaded {len(self.approved_pairs)} approved drug-indication pairs")
        else:
            logger.info("ApprovedIndicationDetector: DISABLED (evaluation mode) — no baseline short-circuit")

    def is_approved(self, drug_name: str, indication: str) -> bool:
        """
        Check if drug-indication pair is FDA-approved.

        Returns:
            True if approved, False if repurposing candidate (always False when
            the detector is disabled).
        """
        if not self.enabled:
            return False

        drug_norm = self._normalize_drug(drug_name)
        indication_norm = self._normalize_indication(indication)
        
        pair = (drug_norm, indication_norm)
        is_approved = pair in self.approved_pairs
        
        if is_approved:
            info = self.approved_pairs[pair]
            logger.info(
                f"✅ BASELINE CASE DETECTED: {drug_name} for {indication} "
                f"(approved {info['approval_year']}, {info['trade_name']})"
            )
        else:
            logger.info(
                f"🆕 REPURPOSING CANDIDATE: {drug_name} for {indication} "
                f"(not an approved indication)"
            )
        
        return is_approved
    
    def get_approval_info(self, drug_name: str, indication: str) -> Dict:
        """Get approval information if available"""
        drug_norm = self._normalize_drug(drug_name)
        indication_norm = self._normalize_indication(indication)
        pair = (drug_norm, indication_norm)
        return self.approved_pairs.get(pair, {})
    
    def _normalize_drug(self, drug_name: str) -> str:
        """Normalize drug name to lowercase, strip whitespace"""
        return drug_name.lower().strip()
    
    def _normalize_indication(self, indication: str) -> str:
        """Normalize indication using alias map"""
        indication_lower = indication.lower().strip()
        
        # Check aliases
        if indication_lower in self.indication_aliases:
            return self.indication_aliases[indication_lower]
        
        return indication_lower
    
    def get_calibration_test_cases(self) -> List[Dict]:
        """
        Return known positive test cases for calibration.
        
        These MUST be accepted by the system or scoring is broken.
        """
        return [
            {
                "drug": "sildenafil",
                "indication": "erectile dysfunction",
                "expected_decision": "accept",
                "reason": "FDA-approved 1998, Viagra, baseline case",
            },
            {
                "drug": "metformin",
                "indication": "type 2 diabetes",
                "expected_decision": "accept",
                "reason": "FDA-approved 1995, Glucophage, baseline case",
            },
            {
                "drug": "ibuprofen",
                "indication": "pain",
                "expected_decision": "accept",
                "reason": "FDA-approved 1974, Motrin, baseline case",
            },
            {
                "drug": "atorvastatin",
                "indication": "cardiovascular disease",
                "expected_decision": "accept",
                "reason": "FDA-approved 1996, Lipitor, baseline case",
            },
        ]


# ============================================================================
# Singleton Instance
# ============================================================================

_detector = None

def get_detector(enabled: bool = True) -> ApprovedIndicationDetector:
    """
    Get the singleton detector instance.

    Args:
        enabled: passed through on first construction. Callers that need the
            short-circuit disabled for an evaluation run should use
            ApprovedIndicationDetector(enabled=False) directly rather than relying
            on which caller happened to build the singleton first.
    """
    global _detector
    if _detector is None:
        _detector = ApprovedIndicationDetector(enabled=enabled)
    return _detector
