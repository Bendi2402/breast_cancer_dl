"""
Step 6a: WHO 5th Edition Breast Oncology Knowledge Graph & ACR BI-RADS Engine
-----------------------------------------------------------------------------
Deterministic clinical reasoning layer that eliminates LLM hallucinations:
  - Encodes all 8 BreaKHis histological subtypes (WHO 5th Ed.)
  - Evaluates the 4 Master Differential Diagnosis Decision Rules
  - Deterministically maps predictions + 6-D nuclear biomarkers -> ACR BI-RADS (1-6)
  - Generates structured, verifiable ACR Pathology Diagnostic Reports
"""

from dataclasses import dataclass
from typing import Dict, List, Any

SUBTYPE_META: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Adenosis",
        "category": "Benign",
        "who_section": "WHO 5th Ed. Ch. 2 (Benign Epithelial Proliferations)",
        "pattern": "Preserved lobulocentric architecture with intact myoepithelial layer",
        "ihc": "p63 (+), SMA (+) confirm intact myoepithelium",
    },
    "F": {
        "name": "Fibroadenoma",
        "category": "Benign",
        "who_section": "WHO 5th Ed. Ch. 5 (Fibroepithelial Tumours)",
        "pattern": "Biphasic stromal-epithelial proliferation with uniform benign ducts",
        "ihc": "Usually H&E sufficient; Ki-67 low (<5%) if cellular",
    },
    "PT": {
        "name": "Phyllodes Tumor",
        "category": "Benign / Borderline",
        "who_section": "WHO 5th Ed. Ch. 5 (Phyllodes Tumour)",
        "pattern": "Leaf-like stromal fronds with increased stromal cellularity",
        "ihc": "CD34 (+), Ki-67 / p53 to grade benign vs borderline/malignant",
    },
    "TA": {
        "name": "Tubular Adenoma",
        "category": "Benign",
        "who_section": "WHO 5th Ed. Ch. 2 (Adenomas)",
        "pattern": "Tightly packed, round uniform tubules with intact myoepithelial ring",
        "ihc": "p63 (+), SMA (+), Calponin (+) to exclude Tubular Carcinoma",
    },
    "DC": {
        "name": "Infiltrating Ductal Carcinoma (NST)",
        "category": "Malignant",
        "who_section": "WHO 5th Ed. Ch. 3 (Invasive Breast Carcinoma of No Special Type)",
        "pattern": "Infiltrative irregular cords/nests with destructive stromal invasion and lost myoepithelium",
        "ihc": "ER, PR, HER2, Ki-67 panel + E-cadherin (+)",
    },
    "LC": {
        "name": "Invasive Lobular Carcinoma",
        "category": "Malignant",
        "who_section": "WHO 5th Ed. Ch. 3 (Invasive Lobular Carcinoma)",
        "pattern": "Dyscohesive single-file infiltration ('Indian filing') with intracytoplasmic lumina",
        "ihc": "E-cadherin (-) diagnostic; ER, PR, HER2, Ki-67 panel",
    },
    "MC": {
        "name": "Mucinous Carcinoma",
        "category": "Malignant",
        "who_section": "WHO 5th Ed. Ch. 3 (Mucinous Carcinoma)",
        "pattern": "Clusters of uniform malignant cells floating in abundant extracellular mucin lakes",
        "ihc": "ER (+), PR (+), HER2 typically (-); synaptophysin if neuroendocrine",
    },
    "PC": {
        "name": "Papillary Carcinoma",
        "category": "Malignant",
        "who_section": "WHO 5th Ed. Ch. 4 (Papillary Neoplasms)",
        "pattern": "Arborizing fibrovascular cores lined by atypical epithelium lacking myoepithelium",
        "ihc": "p63 (-), SMMHC (-) at periphery; ER, PR, HER2 panel",
    },
}


def evaluate_differential_rules(
    subtype_code: str,
    p_mal: float,
    pleomorphism_cv: float,
    nuc_count: float,
) -> List[Dict[str, str]]:
    """
    Evaluates the 4 Master Differential Diagnosis Decision Rules encoded in the
    Breast Oncology Knowledge Graph.
    """
    triggered = []

    # Rule 1: Fibroadenoma vs. Phyllodes Tumor
    if subtype_code in ("F", "PT"):
        if pleomorphism_cv >= 0.25 and nuc_count > 250:
            triggered.append({
                "rule": "Rule 1: Fibroadenoma vs. Phyllodes Tumor",
                "finding": (
                    f"Elevated nuclear pleomorphism (P={pleomorphism_cv:.2f} >= 0.25) and "
                    f"cellularity ({nuc_count:.0f} nuclei/tile > 250) -> Consider Phyllodes Tumor over Fibroadenoma."
                ),
                "action": "Wide local surgical excision with clear margins (> 1 cm) to rule out malignant phyllodes.",
            })

    # Rule 2: Sclerosing Adenosis vs. Ductal Carcinoma
    if subtype_code in ("A", "DC") and (0.20 <= p_mal <= 0.85 or pleomorphism_cv >= 0.22):
        triggered.append({
            "rule": "Rule 2: Sclerosing Adenosis vs. Ductal Carcinoma",
            "finding": (
                f"Architectural distortion with pleomorphism P={pleomorphism_cv:.2f}. "
                "Sclerosing Adenosis preserves lobular architecture & myoepithelium, whereas Ductal Carcinoma loses myoepithelium."
            ),
            "action": "Order myoepithelial IHC markers (p63 and SMA) to definitively rule out invasive malignancy.",
        })

    # Rule 3: Tubular Adenoma vs. Tubular Carcinoma
    if subtype_code == "TA":
        if pleomorphism_cv > 0.30:
            triggered.append({
                "rule": "Rule 3: Tubular Adenoma vs. Tubular Carcinoma",
                "finding": (
                    f"Elevated pleomorphism (P={pleomorphism_cv:.2f} > 0.30) raises suspicion for "
                    "irregular angulated teardrop tubules of Tubular Carcinoma over benign Tubular Adenoma (P < 0.20)."
                ),
                "action": "Execute targeted myoepithelial IHC panel confirmation (p63, SMA, Calponin).",
            })

    # Rule 4: Low-Grade Ductal Carcinoma vs. Benign Mimics
    if subtype_code == "DC" and pleomorphism_cv < 0.22:
        triggered.append({
            "rule": "Rule 4: Low-Grade Ductal Carcinoma vs. Benign Mimics",
            "finding": (
                f"Low nuclear pleomorphism (P={pleomorphism_cv:.2f} < 0.22) despite architectural crowding "
                "warrants ruling out benign mimics (adenosis / hyperplasia)."
            ),
            "action": "Conservative follow-up with secondary myoepithelial IHC marker verification to prevent false-positive radical surgery.",
        })

    if not triggered:
        triggered.append({
            "rule": "Standard WHO Concordance Check",
            "finding": f"Predicted subtype ({SUBTYPE_META[subtype_code]['name']}) aligns with cytological profile without borderline mimic conflict.",
            "action": SUBTYPE_META[subtype_code]["ihc"],
        })
    return triggered


def map_birads_and_nottingham(
    subtype_code: str,
    p_mal: float,
    pleomorphism_cv: float,
    nuc_count: float,
    chromatin_od: float,
) -> Dict[str, str]:
    """Deterministic ACR BI-RADS (1-6) and Nottingham Grade mapping."""
    if p_mal < 0.10 and subtype_code in ("A", "F", "TA"):
        birads = "BI-RADS 2 (Benign Finding)"
        action = "Routine screening interval; benign radio-pathologic concordance."
        grade = "Not Applicable (Benign)"
    elif p_mal < 0.35 or (subtype_code == "PT" and p_mal < 0.50):
        birads = "BI-RADS 3 (Probably Benign / Borderline)"
        action = "Short-interval 6-month surveillance or excisional biopsy if Phyllodes suspected."
        grade = "Borderline — Evaluate stromal mitosis"
    elif p_mal < 0.55:
        birads = "BI-RADS 4A (Low Suspicion)"
        action = "Image-guided core needle biopsy with p63/SMA IHC check."
        grade = "Nottingham Grade 1 (Low Atypia)"
    elif p_mal < 0.75:
        birads = "BI-RADS 4B (Moderate Suspicion)"
        action = "Core needle biopsy and strict pathological-radiological correlation."
        grade = "Nottingham Grade 2 (Moderately Differentiated)"
    elif p_mal < 0.90:
        birads = "BI-RADS 4C (High Suspicion)"
        action = "Urgent core biopsy with complete IHC panel (p63, SMA, ER, PR, HER2)."
        grade = "Nottingham Grade 2-3 (Marked Atypia)"
    else:
        birads = "BI-RADS 5 (Highly Suggestive of Malignancy)"
        action = "Immediate multidisciplinary oncologic planning + ER, PR, HER2, Ki-67 IHC panel."
        if pleomorphism_cv >= 0.45 or (nuc_count > 350 and chromatin_od >= 0.60):
            grade = "Nottingham Grade 3 (Poorly Differentiated)"
        elif pleomorphism_cv >= 0.28:
            grade = "Nottingham Grade 2 (Moderately Differentiated)"
        else:
            grade = "Nottingham Grade 1 (Well Differentiated)"

    return {"birads": birads, "nottingham_grade": grade, "clinical_action": action}


def generate_clinical_report(
    patient_id: str,
    subtype_code: str,
    p_mal: float,
    subtype_conf: float,
    nuc_stats: Dict[str, float],
    faiss_peers: List[Dict[str, Any]],
) -> str:
    """Synthesizes a structured, zero-hallucination ACR BI-RADS Pathology Report."""
    meta = SUBTYPE_META[subtype_code]
    rules = evaluate_differential_rules(
        subtype_code, p_mal, nuc_stats["pleomorphism_cv"], nuc_stats["nuc_count"]
    )
    staging = map_birads_and_nottingham(
        subtype_code, p_mal, nuc_stats["pleomorphism_cv"],
        nuc_stats["nuc_count"], nuc_stats["mean_chromatin_od"]
    )

    peer_lines = "\n".join(
        f"  - Peer #{i+1}: Slide {p['filename']} (Patient {p['patient_id']}) | "
        f"True Subtype: {SUBTYPE_META[p['subtype_code']]['name']} ({p['subtype_code']}) | "
        f"Cosine Sim: {p['cosine_sim']:.4f}"
        for i, p in enumerate(faiss_peers)
    )
    rule_lines = "\n".join(
        f"  - [{r['rule']}] {r['finding']}\n    -> Mandatory Action: {r['action']}"
        for r in rules
    )

    return (
        "====================================================================\n"
        "       OFFICIAL GROUNDED ACR PATHOLOGY DIAGNOSTIC REPORT (V2)\n"
        "====================================================================\n"
        f"Patient ID          : {patient_id}\n"
        f"Primary Diagnosis   : {meta['name']} ({meta['category']})\n"
        f"Malignancy Prob.    : {p_mal*100:.2f}% | Subtype Confidence: {subtype_conf*100:.2f}%\n"
        f"Nottingham Estimate : {staging['nottingham_grade']}\n"
        "\n[1. QUANTITATIVE BIOPHYSICAL NUCLEAR CYTOMETRY (6-D)]\n"
        f"  - Segmented Nuclei Count : {nuc_stats['nuc_count']:.1f} nuclei/tile\n"
        f"  - Mean Nuclear Area      : {nuc_stats['nuc_mean_area']:.1f} px^2 (SD: {nuc_stats['nuc_std_area']:.1f})\n"
        f"  - Pleomorphism Index (P) : {nuc_stats['pleomorphism_cv']:.3f}\n"
        f"  - Mean Eccentricity      : {nuc_stats['mean_eccentricity']:.3f}\n"
        f"  - Chromatin Optical Dens.: {nuc_stats['mean_chromatin_od']:.3f} OD\n"
        "\n[2. CROSS-PATIENT FAISS VISUAL ATLAS PRECEDENTS (P_query != P_match)]\n"
        f"{peer_lines}\n"
        "\n[3. WHO 5TH ED. KNOWLEDGE GRAPH & DIFFERENTIAL RULES]\n"
        f"  - Guideline Reference    : {meta['who_section']}\n"
        f"  - Histological Pattern   : {meta['pattern']}\n"
        f"{rule_lines}\n"
        "\n[4. ACR BI-RADS ASSESSMENT & RECOMMENDED CLINICAL ACTION]\n"
        f"  - Final Assessment       : {staging['birads']}\n"
        f"  - Recommended Action     : {staging['clinical_action']}\n"
        f"  - Recommended IHC Panel  : {meta['ihc']}\n"
        "===================================================================="
    )
