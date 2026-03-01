"""
main.py — JobScan FastAPI backend

Full pipeline for POST /scan:
  0.  Detect CV language → translate to English if needed
  1.  LLM extracts cv_title from (translated) CV text
  2.  LLM structures CV → exact training format dict
  3.  Encode cv_title → embedding vector (all-MiniLM-L6-v2)
  4.  Scrape aijobs.ai + remoteok in parallel
  5.  Per job passing cosine filter (≥ 0.50):
        a. LLM extracts full job details + all_skills (from entire page text)
        b. model.predict(cv_structured, job_details) → AI match score
        c. compute_skills_gap(cv_structured, job_details) → missing skills
        d. SSE {"event":"job", ...all fields + gap...}
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import aiohttp
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncAzureOpenAI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

import matcher as mtch
from llm_extractor import extract_with_llm
from scraper import scrape_aijobs, scrape_remoteok

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="JobScan")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── Models loaded at startup ──────────────────────────────────────────────────
logger.info("Loading sentence-transformer (cosine filter)...")
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
logger.info("Sentence-transformer ready ✓")

logger.info("Loading fine-tuned matching model...")
MATCH_MODEL, MATCH_TOKENIZER = mtch.load_model()
if MATCH_MODEL is None:
    logger.warning(
        "⚠  Fine-tuned model not found.\n"
        "   Place files in:\n"
        "     jobscan_model/finetuned_model.pt\n"
        "     jobscan_model/tokenizer/\n"
    )
else:
    logger.info("Fine-tuned model ready ✓")

# ── Config ────────────────────────────────────────────────────────────────────
COSINE_THRESHOLD = 0.50
MAX_AGE_DAYS     = 45
LLM_CONCURRENCY  = 4

SHARED_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


# ── Request schema ────────────────────────────────────────────────────────────
class ScanRequest(BaseModel):
    cv_text: str


# ── Utilities ─────────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def pct(score: float) -> str:
    return f"{score * 100:.2f}"


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _azure_client() -> AsyncAzureOpenAI:
    return AsyncAzureOpenAI(
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_key        = os.getenv("AZURE_OPENAI_API_KEY",  ""),
        api_version    = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_index():
    return HTMLResponse((BASE_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/scan")
async def scan(req: ScanRequest):
    return StreamingResponse(
        pipeline(req.cv_text.strip()),
        media_type = "text/event-stream",
        headers    = {
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":        "keep-alive",
        },
    )


# ── LLM helpers ───────────────────────────────────────────────────────────────

async def detect_and_translate_cv(cv_text: str) -> tuple[str, str, str]:
    """
    Detect the language of the CV text.
    If NOT English → translate the full text to English.

    Returns:
        (cv_text_english, detected_lang, translated: "yes"|"no"|"error")
    """
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
    excerpt    = cv_text.strip()[:600]

    # ── Step 1: Detect language ───────────────────────────────────────────────
    try:
        async with _azure_client() as az:
            resp = await az.chat.completions.create(
                model       = deployment,
                max_tokens  = 8,
                temperature = 0,
                messages    = [
                    {
                        "role":    "system",
                        "content": (
                            "Detect the language of the text. "
                            "Reply with ONLY the language name in English. "
                            "Examples: English, French, Spanish, Arabic, German, Italian"
                        ),
                    },
                    {"role": "user", "content": excerpt},
                ],
            )
        detected_lang = resp.choices[0].message.content.strip().strip(".").strip()
        logger.info(f"[lang] Detected: '{detected_lang}'")
    except Exception as e:
        logger.error(f"[lang] Detection failed: {e}")
        return cv_text, "Unknown", "no"

    if detected_lang.lower() in ("english", "en"):
        return cv_text, "English", "no"

    # ── Step 2: Translate to English ──────────────────────────────────────────
    logger.info(f"[lang] Translating from {detected_lang} to English...")
    try:
        chunk_size       = 2000
        chunks           = [cv_text[i:i+chunk_size] for i in range(0, len(cv_text), chunk_size)]
        translated_parts = []

        for chunk in chunks:
            async with _azure_client() as az:
                resp = await az.chat.completions.create(
                    model       = deployment,
                    max_tokens  = 1000,
                    temperature = 0,
                    messages    = [
                        {
                            "role":    "system",
                            "content": (
                                f"Translate the following {detected_lang} resume text to English. "
                                "Preserve all structure, formatting, bullet points, dates, and names. "
                                "Translate professional terms accurately. "
                                "Reply with ONLY the translated text, nothing else."
                            ),
                        },
                        {"role": "user", "content": chunk},
                    ],
                )
            translated_parts.append(resp.choices[0].message.content.strip())

        cv_translated = "\n".join(translated_parts)
        logger.info(f"[lang] Translation complete ({len(cv_text)} → {len(cv_translated)} chars)")
        return cv_translated, detected_lang, "yes"

    except Exception as e:
        logger.error(f"[lang] Translation failed: {e}")
        return cv_text, detected_lang, "error"


async def extract_cv_title(cv_text: str) -> str:
    """Fast LLM call: extract the main job title from raw CV text."""
    try:
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
        excerpt    = cv_text.strip()[:800]
        async with _azure_client() as az:
            resp = await az.chat.completions.create(
                model       = deployment,
                max_tokens  = 15,
                temperature = 0,
                messages    = [
                    {
                        "role":    "system",
                        "content": (
                            "Extract the main job title from the resume. "
                            "Reply with ONLY the title (1-5 words, English). "
                            "Examples: 'Data Engineer', 'ML Engineer', 'Backend Developer'"
                        ),
                    },
                    {"role": "user", "content": f"Resume:\n{excerpt}"},
                ],
            )
        title = resp.choices[0].message.content.strip().strip('"\'')
        logger.info(f"[cv_title] '{title}'")
        return title or "Software Engineer"
    except Exception as e:
        logger.error(f"[cv_title] failed: {e}")
        for line in cv_text.split("\n"):
            line = line.strip()
            if 3 <= len(line) <= 60:
                return line
        return "Software Engineer"


async def structure_cv_for_model(cv_title: str, cv_text: str) -> dict:
    """
    Structure raw CV into EXACT training format fields.
    The "skills" field must list ALL technical skills from the CV
    — used for gap calculation.
    """
    try:
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
        excerpt    = cv_text.strip()[:2000]
        async with _azure_client() as az:
            resp = await az.chat.completions.create(
                model           = deployment,
                max_tokens      = 400,
                temperature     = 0,
                response_format = {"type": "json_object"},
                messages        = [
                    {
                        "role":    "system",
                        "content": (
                            "You extract structured fields from a resume. "
                            "Respond ONLY with a valid JSON object. "
                            "For the 'skills' field: list EVERY technical skill, "
                            "tool, language, framework, and technology mentioned "
                            "ANYWHERE in the resume — be comprehensive."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"""Extract these fields from the resume as JSON:
{{
  "role":             "main job title (e.g. 'Data Engineer')",
  "seniority":        "Junior | Mid | Senior | Lead",
  "years_experience": "number only (e.g. '5')",
  "industry":         "sector (e.g. 'Finance', 'Healthcare', 'Technology')",
  "education":        "highest degree (e.g. 'Master', 'Bachelor', 'PhD')",
  "skills":           "ALL technical skills: 'Python, SQL, AWS, Spark, Docker, TensorFlow, ...'",
  "summary":          "1 sentence professional summary",
  "bullets":          "2-3 key achievements, space-separated"
}}

Resume:
{excerpt}""",
                    },
                ],
            )
        data = json.loads(resp.choices[0].message.content.strip())
        data["role"] = cv_title
        logger.info(
            f"[cv_struct] role={data.get('role')} | "
            f"seniority={data.get('seniority')} | "
            f"skills={str(data.get('skills',''))[:80]}"
        )
        return data
    except Exception as e:
        logger.error(f"[cv_struct] failed: {e}")
        return {
            "role":             cv_title,
            "seniority":        "Mid",
            "years_experience": "3",
            "industry":         "Technology",
            "education":        "Bachelor",
            "skills":           "",
            "summary":          cv_title,
            "bullets":          "",
        }


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def pipeline(cv_text: str):
    cutoff    = datetime.now() - timedelta(days=MAX_AGE_DAYS)
    llm_sem   = asyncio.Semaphore(LLM_CONCURRENCY)
    has_model = MATCH_MODEL is not None

    # ── 0. Detect language + translate to English if needed ───────────────────
    if cv_text:
        yield sse({"event": "lang_detecting"})
        cv_text, detected_lang, translated = await detect_and_translate_cv(cv_text)
        yield sse({
            "event":      "lang_ready",
            "lang":       detected_lang,
            "translated": translated,
        })
        logger.info(f"[pipeline] Language: {detected_lang}, translated: {translated}")

    # ── 1. Extract CV title ───────────────────────────────────────────────────
    cv_title = await extract_cv_title(cv_text) if cv_text else "Software Engineer"
    yield sse({"event": "cv_title", "title": cv_title})

    # ── 2. Structure CV ───────────────────────────────────────────────────────
    cv_structured: dict = {}
    if cv_text:
        yield sse({"event": "cv_structuring"})
        cv_structured = await structure_cv_for_model(cv_title, cv_text)
        yield sse({
            "event":     "cv_ready",
            "role":      cv_structured.get("role", cv_title),
            "seniority": cv_structured.get("seniority", ""),
            "skills":    cv_structured.get("skills", ""),
        })

    # ── 3. Encode cv_title vector ─────────────────────────────────────────────
    cv_vec: np.ndarray = await asyncio.to_thread(
        lambda: EMBED_MODEL.encode(cv_title, convert_to_numpy=True)
    )

    # ── Shared state ──────────────────────────────────────────────────────────
    result_q   = asyncio.Queue()
    src_done_q = asyncio.Queue()
    pending    = {"n": 0}
    scrapers   = {"done": 0}
    all_done   = {"v": False}

    connector = aiohttp.TCPConnector(limit=30)
    async with aiohttp.ClientSession(headers=SHARED_HEADERS, connector=connector) as session:

        # ── 4. Per-job handler ────────────────────────────────────────────────
        async def handle_job(job: dict, source: str):
            job["source"] = source
            job_vec = await asyncio.to_thread(
                lambda: EMBED_MODEL.encode(job["title"], convert_to_numpy=True)
            )
            cosine = cosine_sim(cv_vec, job_vec)
            if cosine < COSINE_THRESHOLD:
                return
            pending["n"] += 1
            asyncio.create_task(enrich(job, cosine))

        # ── 5. Full enrichment: LLM + score + gap ────────────────────────────
        async def enrich(job: dict, cosine: float):
            async with llm_sem:
                try:
                    # a. LLM extraction — returns all_skills from full page text
                    details = await extract_with_llm(
                        url     = job["url"],
                        session = session,
                        cutoff  = cutoff,
                    )
                    if details is None:
                        return

                    # b. AI match score (uses all_skills in build_job_text)
                    match_score = -1.0
                    if has_model and cv_structured:
                        match_score = await asyncio.to_thread(
                            lambda: mtch.predict(
                                MATCH_MODEL, MATCH_TOKENIZER,
                                cv_structured, details,
                            )
                        )

                    # c. Skills gap (uses all_skills_list)
                    gap = {"missing": [], "matched": [], "coverage": 1.0, "total": 0}
                    if cv_structured:
                        gap = await asyncio.to_thread(
                            lambda: mtch.compute_skills_gap(cv_structured, details)
                        )

                    logger.info(
                        f"  ✦ {job['title'][:38]:38s} "
                        f"cos={cosine:.2f} ai={match_score:.2f} "
                        f"cov={gap['coverage']:.0%} miss={gap['missing'][:3]}"
                    )

                    # d. Complete SSE card
                    card = {
                        "event":  "job",
                        "url":    job["url"],
                        "source": job["source"],
                        "title":    details.get("title")    or job["title"],
                        "company":  details.get("company")  or job.get("company", ""),
                        "location": details.get("location") or job.get("location", ""),
                        "remote":   details.get("remote")   or job.get("remote", ""),
                        "salary":   details.get("salary")   or job.get("salary", "Not specified"),
                        "time_ago": job.get("time_ago", ""),
                        # Scores
                        "cosine":              cosine,
                        "cosine_display":      pct(cosine),
                        "match_score":         match_score,
                        "match_score_display": pct(match_score) if match_score >= 0 else "—",
                        # Skills gap
                        "gap_missing":  gap["missing"],
                        "gap_matched":  gap["matched"],
                        "gap_coverage": gap["coverage"],
                        "gap_total":    gap["total"],
                        # Contract details
                        "contract":    details.get("contract", ""),
                        "experience":  details.get("experience", ""),
                        "education":   details.get("education", ""),
                        "pub_date":    details.get("pub_date", ""),
                        "expired":     details.get("expired", ""),
                        "description": details.get("description", ""),
                        "skills_req":  details.get("skills_req", ""),
                        "skills_bon":  details.get("skills_bon", ""),
                        "all_skills":  details.get("all_skills", ""),
                        "tags":        details.get("tags", ""),
                    }
                    await result_q.put(card)

                except Exception as e:
                    logger.error(f"  [enrich] {job['url'][:60]}: {e}")
                finally:
                    pending["n"] -= 1
                    if all_done["v"] and pending["n"] <= 0:
                        await result_q.put(None)

        # ── Scrapers ──────────────────────────────────────────────────────────
        async def run_aijobs():
            try:
                jobs = await scrape_aijobs(cv_title, session)
                for job in jobs:
                    await handle_job(job, "aijobs")
            except Exception as e:
                logger.error(f"[aijobs] scraper error: {e}")
            finally:
                await src_done_q.put(sse({"event": "source_done", "source": "aijobs"}))

        async def run_remoteok():
            try:
                jobs = await scrape_remoteok(cv_title, session)
                for job in jobs:
                    await handle_job(job, "remoteok")
            except Exception as e:
                logger.error(f"[remoteok] scraper error: {e}")
            finally:
                await src_done_q.put(sse({"event": "source_done", "source": "remoteok"}))

        asyncio.create_task(run_aijobs())
        asyncio.create_task(run_remoteok())

        # ── 6. Streaming loop ─────────────────────────────────────────────────
        job_count = 0

        while True:
            while not src_done_q.empty():
                yield src_done_q.get_nowait()
                scrapers["done"] += 1

            while not result_q.empty():
                item = result_q.get_nowait()
                if item is None:
                    yield sse({"event": "done", "total": job_count})
                    logger.info(f"[pipeline] Done — {job_count} jobs streamed.")
                    return
                job_count += 1
                yield sse(item)

            if scrapers["done"] >= 2:
                all_done["v"] = True
                if pending["n"] <= 0:
                    yield sse({"event": "done", "total": job_count})
                    logger.info(f"[pipeline] Done — {job_count} jobs streamed.")
                    return

            await asyncio.sleep(0.05)