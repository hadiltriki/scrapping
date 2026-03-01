"""
matcher.py — Fine-tuned CV/Job matching model + Skills gap analysis

KEY FIX vs previous version:
  compute_skills_gap() now uses job_details["all_skills_list"] (extracted
  from the ENTIRE job text) instead of just skills_req.

  Priority for gap analysis:
    1. all_skills_list  ← all skills found anywhere in the job text
    2. skills_req list  ← fallback if all_skills_list empty
    3. []               ← nothing found, gap = empty (shows N/A on card)

  predict() uses build_job_text() which now injects "all_skills" field
  into the formatted text → model gets richer context → higher scores.

Model architecture (notebook cell 11):
  BiEncoderRegressorFineTuned:
    self.encoder  = AutoModel('sentence-transformers/all-MiniLM-L6-v2')  hidden=384
    self.regressor = Sequential(
      Linear(1536,768), BatchNorm1d(768), ReLU, Dropout(0.2),
      Linear(768,256),  BatchNorm1d(256), ReLU, Dropout(0.2),
      Linear(256,64),   ReLU,
      Linear(64,1),     Sigmoid  → [0,1]
    )
"""

from __future__ import annotations
import logging
import re
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

BASE_DIR      = Path(__file__).parent
MODEL_DIR     = BASE_DIR / "jobscan_model"
MODEL_PATH    = MODEL_DIR / "finetuned_model.pt"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"

BACKBONE_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH    = 256
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
#  Model architecture — exact copy from notebook cell 11
# ─────────────────────────────────────────────────────────────────────────────

class BiEncoderRegressorFineTuned(nn.Module):
    def __init__(self, model_name: str = BACKBONE_NAME,
                 dropout: float = 0.2, freeze_layers: int = 4):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size   # 384 for MiniLM

        for param in self.encoder.embeddings.parameters():
            param.requires_grad = False
        for i, layer in enumerate(self.encoder.encoder.layer):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        self.regressor = nn.Sequential(
            nn.Linear(hidden * 4, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def mean_pool(self, token_embeds: torch.Tensor,
                  attention_mask: torch.Tensor) -> torch.Tensor:
        mask_exp = attention_mask.unsqueeze(-1).float()
        sum_emb  = (token_embeds * mask_exp).sum(dim=1)
        sum_mask = mask_exp.sum(dim=1).clamp(min=1e-9)
        return sum_emb / sum_mask

    def encode_text(self, input_ids: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pool(out.last_hidden_state, attention_mask)

    def forward(self, r_input_ids, r_attention_mask,
                j_input_ids, j_attention_mask) -> torch.Tensor:
        r = self.encode_text(r_input_ids, r_attention_mask)
        j = self.encode_text(j_input_ids, j_attention_mask)
        f = torch.cat([r, j, torch.abs(r - j), r * j], dim=1)
        return self.regressor(f).squeeze()


# ─────────────────────────────────────────────────────────────────────────────
#  Load model + tokenizer
# ─────────────────────────────────────────────────────────────────────────────

def load_model() -> tuple:
    if not MODEL_PATH.exists():
        logger.error(
            f"[matcher] Missing: {MODEL_PATH}\n"
            f"  Expected:\n"
            f"    {MODEL_DIR}/finetuned_model.pt\n"
            f"    {MODEL_DIR}/tokenizer/\n"
        )
        return None, None

    if not TOKENIZER_DIR.exists():
        logger.error(f"[matcher] Missing tokenizer dir: {TOKENIZER_DIR}")
        return None, None

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        logger.info("[matcher] Tokenizer loaded ✓")
    except Exception as e:
        logger.error(f"[matcher] Tokenizer error: {e}")
        return None, None

    try:
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    except Exception as e:
        logger.error(f"[matcher] Cannot read checkpoint: {e}")
        return None, None

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state_dict = ckpt["model_state"]
        cfg        = ckpt.get("config", {})
        dropout    = cfg.get("dropout", 0.2)
        freeze     = cfg.get("freeze_layers", 4)
    elif isinstance(ckpt, dict):
        state_dict      = ckpt
        dropout, freeze = 0.2, 4
    elif isinstance(ckpt, BiEncoderRegressorFineTuned):
        ckpt.to(DEVICE).eval()
        return ckpt, tokenizer
    else:
        logger.error(f"[matcher] Unknown checkpoint format: {type(ckpt)}")
        return None, None

    model = BiEncoderRegressorFineTuned(BACKBONE_NAME, dropout=dropout, freeze_layers=freeze)
    try:
        model.load_state_dict(state_dict, strict=True)
        logger.info("[matcher] Weights loaded (strict=True) ✓")
    except RuntimeError as e:
        logger.warning(f"[matcher] strict=True failed, trying strict=False: {e}")
        try:
            model.load_state_dict(state_dict, strict=False)
        except Exception as e2:
            logger.error(f"[matcher] Load failed: {e2}")
            return None, None

    model.to(DEVICE).eval()
    logger.info(f"[matcher] Model ready on {DEVICE} ✓")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
#  Text formatting — MUST MATCH training format (notebook cell 9)
# ─────────────────────────────────────────────────────────────────────────────

def build_resume_text(structured: dict) -> str:
    """
    Format structured CV fields into EXACT training format:
    "Role: X | Seniority: Y | Experience: N years | Industry: Z |
     Education: E | Skills: A, B, C | Summary: ..."
    """
    def v(key, default=""):
        val = structured.get(key, default)
        if not val or str(val).strip().lower() in ("", "not specified", "unknown"):
            return default
        return str(val).strip()

    parts = [
        f"Role: {v('role', 'Software Engineer')}",
        f"Seniority: {v('seniority', 'Mid')}",
        f"Experience: {v('years_experience', '3')} years",
        f"Industry: {v('industry', 'Technology')}",
        f"Education: {v('education', 'Bachelor')}",
        f"Skills: {v('skills')}",
        f"Summary: {v('summary')}",
    ]
    bullets = v("bullets")
    if bullets:
        parts.append(bullets)

    return " | ".join(p for p in parts if p and not p.endswith(": "))


def build_job_text(details: dict) -> str:
    """
    Format job details into EXACT training format.

    KEY CHANGE: Now uses "all_skills" (from ENTIRE job text) in the
    "Must have" and "Requirements" fields when skills_req is empty.
    This gives the model much richer context → higher/more accurate scores.

    Training format:
    "Title: X | Seniority: Y | Industry: Z | Must have: A, B, C |
     Nice to have: D, E | ... | Responsibilities: ... | Requirements: ..."
    """
    def v(key):
        val = details.get(key, "")
        if not val:
            return ""
        s = str(val).strip()
        return "" if s.lower() in ("not specified", "non renseigné", "") else s

    title       = v("title")
    seniority   = v("experience")
    industry    = v("tags") or "Technology"
    description = v("description")
    education   = v("education")
    nice        = v("skills_bon")

    # KEY: use all_skills if skills_req is empty/generic
    skills_req  = v("skills_req")
    all_skills  = v("all_skills")
    must_have   = skills_req if skills_req and skills_req != "not specified" else all_skills

    parts = []
    if title:       parts.append(f"Title: {title}")
    if seniority:   parts.append(f"Seniority: {seniority}")
    if industry:    parts.append(f"Industry: {industry}")
    if must_have:   parts.append(f"Must have: {must_have}")
    if nice:        parts.append(f"Nice to have: {nice}")
    if description: parts.append(description)
    if description: parts.append(f"Responsibilities: {description}")
    if must_have:   parts.append(f"Requirements: {must_have}")
    if education:   parts.append(f"Education: {education}")

    return " | ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
#  Skills gap analysis
# ─────────────────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    """Normalize a skill for comparison: lowercase, collapse separators."""
    return re.sub(r'[\s\-_./]+', '', s.lower().strip())


def _skill_found_in_cv(job_skill: str, cv_tokens: list[str]) -> bool:
    """
    Fuzzy match: check if a job skill appears in the CV skills list.
    Uses substring in both directions:
      "AWS"  ↔ "amazonwebservices"
      "k8s"  ↔ "kubernetes"
      "Node" ↔ "nodejs"
    """
    j = _norm(job_skill)
    if not j or len(j) < 2:
        return False
    for c in cv_tokens:
        if j == c:                         return True
        if len(j) >= 3 and j in c:        return True
        if len(c) >= 3 and c in j:        return True
    return False


def compute_skills_gap(cv_structured: dict, job_details: dict) -> dict:
    """
    Compute skills gap between CV and job.

    Job skills source priority (first non-empty wins):
      1. job_details["all_skills_list"]  — all skills extracted from full text
      2. job_details["skills_req"] CSV   — explicit required skills (fallback)
      3. []                              — nothing found → empty gap

    CV skills source:
      cv_structured["skills"]  — comma-separated skills from structure_cv_for_model()

    Returns:
        {
          "missing":   ["Kafka", "dbt"],     ← job skills absent from CV
          "matched":   ["Python", "SQL"],    ← job skills present in CV
          "coverage":  0.67,                 ← matched/total ∈ [0,1]
          "total":     3
        }
    """
    # ── 1. Get job skills (all_skills_list is the comprehensive source) ─────
    job_skills: list[str] = []

    # Priority 1: all_skills_list (extracted from entire job page)
    all_list = job_details.get("all_skills_list", [])
    if isinstance(all_list, list) and all_list:
        job_skills = [s.strip() for s in all_list if s.strip()]

    # Priority 2: skills_req CSV fallback
    if not job_skills:
        req_csv = job_details.get("skills_req", "") or ""
        job_skills = [s.strip() for s in req_csv.split(",") if s.strip()
                      and s.strip().lower() != "not specified"]

    if not job_skills:
        return {"missing": [], "matched": [], "coverage": 1.0, "total": 0}

    # ── 2. Get CV skills ──────────────────────────────────────────────────
    cv_raw    = cv_structured.get("skills", "") or ""
    cv_tokens = [_norm(s) for s in cv_raw.split(",") if s.strip()]
    cv_tokens = [t for t in cv_tokens if t]

    # ── 3. Classify each job skill ────────────────────────────────────────
    missing: list[str] = []
    matched: list[str] = []

    for skill in job_skills:
        if _skill_found_in_cv(skill, cv_tokens):
            matched.append(skill)
        else:
            missing.append(skill)

    total    = len(job_skills)
    coverage = round(len(matched) / total, 3) if total > 0 else 1.0

    logger.info(
        f"[gap] {len(matched)}/{total} matched ({coverage:.0%}) | "
        f"missing sample: {missing[:4]}"
    )

    return {
        "missing":  missing,
        "matched":  matched,
        "coverage": coverage,
        "total":    total,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict(model, tokenizer,
            cv_structured: dict,
            job_details:   dict) -> float:
    """
    Compute AI matching score [0,1] between structured CV and job.
    Returns -1.0 if model unavailable or inference failed.
    """
    if model is None or tokenizer is None:
        return -1.0

    resume_text = build_resume_text(cv_structured)
    job_text    = build_job_text(job_details)   # now uses all_skills → richer

    if not resume_text.strip() or not job_text.strip():
        return -1.0

    logger.debug(f"[predict] resume: {resume_text[:80]}")
    logger.debug(f"[predict] job:    {job_text[:80]}")

    try:
        def tok(text: str) -> dict:
            return tokenizer(
                text,
                max_length     = MAX_LENGTH,
                padding        = "max_length",
                truncation     = True,
                return_tensors = "pt",
            )

        r_enc = tok(resume_text)
        j_enc = tok(job_text)

        with torch.no_grad():
            score = model(
                r_input_ids      = r_enc["input_ids"].to(DEVICE),
                r_attention_mask = r_enc["attention_mask"].to(DEVICE),
                j_input_ids      = j_enc["input_ids"].to(DEVICE),
                j_attention_mask = j_enc["attention_mask"].to(DEVICE),
            )

        value = float(score.item() if hasattr(score, "item") else score)
        return max(0.0, min(1.0, value))

    except Exception as e:
        logger.error(f"[matcher] predict() failed: {e}")
        return -1.0