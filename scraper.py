"""
scraper.py — Job listing scrapers

aijobs.ai  : SerpApi Google Search (si SERPAPI_API_KEY dispo)
             → Fallback automatique : scraping HTTP direct /jobs?page=N
remoteok   : /remote-{tag}-jobs HTML + fallback JSON API

Stratégie aijobs :
  1. SERPAPI_API_KEY présente  → SerpApi (fiable, pas de blocage)
  2. Clé absente ou erreur     → Scraping HTTP direct page par page
"""

import asyncio
import os
import re
from datetime import datetime, timedelta

import aiohttp
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

# SerpApi optionnel
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "")
try:
    from serpapi import GoogleSearch as _SerpApiSearch
    _SERPAPI_AVAILABLE = True
except ImportError:
    _SERPAPI_AVAILABLE = False

AIJOBS_BASE   = "https://aijobs.ai"
REMOTEOK_BASE = "https://remoteok.com"
REMOTEOK_API  = "https://remoteok.com/api"
MAX_AGE_DAYS  = 45

BROWSER_HEADERS = {
    "User-Agent":                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept":                    "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language":           "en-US,en;q=0.9",
    "Accept-Encoding":           "gzip, deflate, br",
    "Referer":                   "https://aijobs.ai/",
    "Connection":                "keep-alive",
    "sec-ch-ua":                 '"Chromium";v="122", "Google Chrome";v="122"',
    "sec-ch-ua-mobile":          "?0",
    "sec-ch-ua-platform":        '"Windows"',
    "sec-fetch-dest":            "document",
    "sec-fetch-mode":            "navigate",
    "sec-fetch-site":            "same-origin",
    "sec-fetch-user":            "?1",
    "upgrade-insecure-requests": "1",
    "Cache-Control":             "max-age=0",
}

HTTP_TIMEOUT = aiohttp.ClientTimeout(total=30)
DELAY_PAGES  = 2.0
WARMUP_DELAY = 3.0


# ─────────────────────────────────────────────────────────────────────────────
#  DATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _parse_date(text: str) -> datetime | None:
    if not text:
        return None
    s   = text.strip()
    now = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    m = re.match(r'^(\d+)\s*([DdWwMmHhYy])$', s)
    if m:
        n, unit = int(m.group(1)), m.group(2).upper()
        if unit == 'H': return now - timedelta(hours=n)
        if unit == 'D': return now - timedelta(days=n)
        if unit == 'W': return now - timedelta(weeks=n)
        if unit == 'M': return now - timedelta(days=n * 30)
        if unit == 'Y': return now - timedelta(days=n * 365)

    low = s.lower()
    if any(w in low for w in ('just now', 'today', 'hour', 'minute')): return now
    if 'yesterday' in low: return now - timedelta(days=1)

    m = re.search(r'(\d+)\s+day',   low)
    if m: return now - timedelta(days=int(m.group(1)))
    m = re.search(r'(\d+)\s+week',  low)
    if m: return now - timedelta(weeks=int(m.group(1)))
    m = re.search(r'(\d+)\s+month', low)
    if m: return now - timedelta(days=int(m.group(1)) * 30)

    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",     "%Y-%m-%d",
        "%B %d, %Y",             "%b %d, %Y",
    ):
        try:
            return datetime.strptime(s[:len(fmt)], fmt)
        except (ValueError, TypeError):
            pass

    try:
        ts = int(float(s))
        if ts > 1_000_000_000:
            return datetime.fromtimestamp(ts)
    except (ValueError, TypeError):
        pass

    return None


def _age_label(dt: datetime | None) -> str:
    if dt is None:
        return ""
    days = max(0, (datetime.now() - dt).days)
    if days <= 0:  return "today"
    if days == 1:  return "1 day ago"
    if days <  7:  return f"{days} days ago"
    if days < 14:  return "1 week ago"
    if days < 30:  return f"{days // 7} weeks ago"
    if days < 60:  return "1 month ago"
    return f"{days // 30} months ago"


def _too_old(dt: datetime | None) -> bool:
    return dt is not None and (datetime.now() - dt).days > MAX_AGE_DAYS


def _infer_remote(text: str) -> str:
    t = text.lower()
    if "fully remote" in t or "100% remote" in t: return "Full Remote 🌍"
    if "hybrid"  in t:                            return "Hybrid 🏠🏢"
    if "on-site" in t or "on site" in t:          return "On-site 🏢"
    if "remote"  in t or "worldwide" in t:        return "Remote 🌍"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
#  TAG EXTRACTION (remoteok)
# ─────────────────────────────────────────────────────────────────────────────

_SENIORITY  = {"senior", "junior", "mid", "lead", "staff", "principal",
               "associate", "head", "chief", "director", "vp", "manager", "sr", "jr"}
_ROLE_WORDS = {"engineer", "developer", "programmer", "specialist", "analyst",
               "architect", "consultant", "expert", "scientist", "researcher",
               "and", "or", "the", "of", "for", "a", "an", "in", "with"}

_TECH_MAP = {
    "python": "python", "javascript": "javascript", "typescript": "typescript",
    "react": "react", "node": "nodejs", "nodejs": "nodejs", "vue": "vue",
    "angular": "angular", "java": "java", "golang": "golang", "go": "golang",
    "rust": "rust", "ruby": "ruby", "php": "php", "scala": "scala",
    "kotlin": "kotlin", "swift": "swift", "dotnet": "dotnet", "devops": "devops",
    "aws": "aws", "gcp": "gcp", "azure": "azure", "docker": "docker",
    "kubernetes": "kubernetes", "k8s": "kubernetes", "terraform": "terraform",
    "mlops": "mlops", "ml": "machine-learning", "ai": "ai",
    "backend": "backend", "frontend": "frontend", "fullstack": "fullstack",
    "mobile": "mobile", "ios": "ios", "android": "android", "qa": "qa",
    "security": "security", "blockchain": "blockchain", "web3": "web3",
    "cloud": "cloud", "data": "data", "sql": "sql", "embedded": "embedded",
    "saas": "saas", "machine learning": "machine-learning",
    "data science": "data-science", "data scientist": "data-science",
    "data engineer": "data-engineer", "full stack": "fullstack",
    "full-stack": "fullstack", "ml engineer": "machine-learning", "ai engineer": "ai",
}


def _cv_title_to_tags(cv_title: str) -> list[str]:
    lower = cv_title.lower().strip()
    tags: list[str] = []
    for phrase, tag in _TECH_MAP.items():
        if " " in phrase and phrase in lower and tag not in tags:
            tags.append(tag)
            lower = lower.replace(phrase, " ")
    for word in re.findall(r'[a-z0-9#+.]+', lower):
        if word in _SENIORITY or word in _ROLE_WORDS:
            continue
        mapped = _TECH_MAP.get(word)
        if mapped and mapped not in tags:
            tags.append(mapped)
        elif len(word) >= 3 and word not in tags and word not in _SENIORITY and word not in _ROLE_WORDS:
            tags.append(word)
    if not tags:
        for word in re.findall(r'[a-z]+', cv_title.lower()):
            if word not in _SENIORITY and word not in _ROLE_WORDS and len(word) >= 3:
                tags.append(word)
                break
    return tags[:3]


# ─────────────────────────────────────────────────────────────────────────────
#  aijobs.ai — MÉTHODE 1 : SerpApi Google Search
# ─────────────────────────────────────────────────────────────────────────────

async def _scrape_aijobs_serpapi(query: str) -> list[dict]:
    """Scrape aijobs.ai via SerpApi. Retourne [] si erreur."""
    listings:   list[dict] = []
    seen_slugs: set[str]   = set()
    stopped_early = False

    search_query = f'site:aijobs.ai/job/ "{query}"'
    print(f"  [aijobs/serpapi] query: '{search_query}'")

    for page_num in range(0, 10):
        if stopped_early:
            break
        try:
            params = {
                "engine":  "google",
                "q":       search_query,
                "api_key": SERPAPI_API_KEY,
                "num":     10,
                "start":   page_num * 10,
                "hl":      "en",
                "gl":      "us",
            }
            results = await asyncio.to_thread(
                lambda p=params: _SerpApiSearch(p).get_dict()
            )
            items = results.get("organic_results", [])
            print(f"  [aijobs/serpapi] page {page_num+1}: {len(items)} results")

            if not items:
                err = results.get("error", "")
                if err:
                    print(f"  [aijobs/serpapi] error: {err}")
                break

            new_count = 0
            for item in items:
                url = item.get("link", "")
                if "/job/" not in url or "aijobs.ai" not in url:
                    continue

                slug = url.rstrip("/").split("/job/")[-1].split("?")[0]
                if not slug or slug in seen_slugs:
                    continue
                seen_slugs.add(slug)

                title = item.get("title", "")
                for sep in (" - ", " | ", " – "):
                    if sep in title:
                        title = title.split(sep)[0].strip()
                        break

                snippet  = item.get("snippet", "")
                time_ago = ""
                pub_dt   = None

                date_match = re.search(
                    r'(\d+\s+(?:day|week|month|hour)s?\s+ago'
                    r'|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+,\s+\d{4}'
                    r'|\d{4}-\d{2}-\d{2})',
                    snippet, re.I
                )
                if date_match:
                    pub_dt   = _parse_date(date_match.group(0))
                    time_ago = _age_label(pub_dt) if pub_dt else date_match.group(0)

                if pub_dt and _too_old(pub_dt):
                    print(f"  [aijobs/serpapi] date cutoff, stopping")
                    stopped_early = True
                    break

                company = ""
                co_match = re.search(r'\bat\s+([A-Z][^\.\n,]{2,40})', snippet)
                if co_match:
                    company = co_match.group(1).strip()

                listings.append({
                    "title":    title or slug.replace("-", " ").title(),
                    "slug":     slug,
                    "url":      url,
                    "company":  company,
                    "location": "",
                    "salary":   "Not specified",
                    "time_ago": time_ago,
                    "remote":   _infer_remote(snippet),
                })
                new_count += 1

            print(f"  [aijobs/serpapi] +{new_count} kept (total {len(listings)})")

            if not results.get("serpapi_pagination", {}).get("next"):
                break

            await asyncio.sleep(0.5)

        except Exception as e:
            print(f"  [aijobs/serpapi] exception: {type(e).__name__}: {e}")
            return []   # signal fallback needed

    return listings


# ─────────────────────────────────────────────────────────────────────────────
#  aijobs.ai — MÉTHODE 2 : Scraping HTTP direct page par page
# ─────────────────────────────────────────────────────────────────────────────

async def _scrape_aijobs_direct(
    session:   aiohttp.ClientSession,
    max_pages: int = 8,
) -> list[dict]:
    """Scrape aijobs.ai en HTTP direct. Fallback si pas de SerpApi."""
    listings:   list[dict] = []
    seen_slugs: set[str]   = set()

    print(f"  [aijobs/direct] warm-up {AIJOBS_BASE} ...")
    try:
        async with session.get(
            AIJOBS_BASE,
            headers         = BROWSER_HEADERS,
            timeout         = HTTP_TIMEOUT,
            allow_redirects = True,
            ssl             = False,
        ) as resp:
            _ = await resp.text()
            print(f"  [aijobs/direct] warm-up OK ({resp.status})")
    except Exception as e:
        print(f"  [aijobs/direct] warm-up warning: {e}")

    await asyncio.sleep(WARMUP_DELAY)

    for page_num in range(1, max_pages + 1):
        url = (
            f"{AIJOBS_BASE}/jobs"
            if page_num == 1
            else f"{AIJOBS_BASE}/jobs?page={page_num}"
        )

        html = await _fetch_page_with_retry(session, url)
        if not html:
            print(f"  [aijobs/direct] page {page_num}: fetch failed, stopping")
            break

        page_jobs = _parse_job_links(html)
        if not page_jobs:
            print(f"  [aijobs/direct] page {page_num}: 0 jobs found, stopping")
            break

        new_count     = 0
        stopped_early = False

        for job in page_jobs:
            slug = job["slug"]
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)

            pub_dt = _parse_date(job.get("time_ago", ""))
            if _too_old(pub_dt):
                age_days = (datetime.now() - pub_dt).days if pub_dt else "?"
                print(f"  [aijobs/direct] date cutoff ({age_days}d), stopping")
                stopped_early = True
                break

            if pub_dt:
                job["time_ago"] = _age_label(pub_dt)

            listings.append(job)
            new_count += 1

        print(f"  [aijobs/direct] page {page_num}: +{new_count} (total {len(listings)})")

        if stopped_early or new_count == 0:
            break

        await asyncio.sleep(DELAY_PAGES)

    return listings


async def _fetch_page_with_retry(session: aiohttp.ClientSession, url: str) -> str | None:
    MAX_RETRIES = 3
    RETRY_WAIT  = 10

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with session.get(
                url,
                headers         = BROWSER_HEADERS,
                timeout         = HTTP_TIMEOUT,
                allow_redirects = True,
                ssl             = False,
            ) as resp:
                if resp.status == 200:
                    print(f"  [aijobs/direct] ✅ {url}")
                    return await resp.text()
                if resp.status == 403:
                    print(f"  [aijobs/direct] 403 Forbidden — site blocking")
                    return None
                if resp.status == 429:
                    wait = RETRY_WAIT * attempt
                    print(f"  [aijobs/direct] 429 — wait {wait}s (attempt {attempt}/{MAX_RETRIES})")
                    await asyncio.sleep(wait)
                    continue
                print(f"  [aijobs/direct] HTTP {resp.status}")
                return None

        except aiohttp.ClientConnectorError as e:
            print(f"  [aijobs/direct] connection error (attempt {attempt}): {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_WAIT * attempt)
        except aiohttp.ClientSSLError as e:
            print(f"  [aijobs/direct] SSL error (attempt {attempt}): {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_WAIT)
        except Exception as e:
            print(f"  [aijobs/direct] unexpected: {e}")
            return None

    return None


def _parse_job_links(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")

    job_links = soup.find_all("a", href=re.compile(r'^/job/[^/"\\s]+'))
    if not job_links:
        job_links = [
            a for a in soup.find_all("a", href=True)
            if a.get("href", "").startswith(f"{AIJOBS_BASE}/job/")
        ]

    SKIP = {
        "post a job", "home", "jobs", "companies", "pricing", "blog",
        "sign in", "post job", "full time", "part time", "contract",
        "remote", "search", "filter", "load more", "back", "see more",
        "apply now", "job details", "freelance", "internship",
    }

    results:    list[dict] = []
    seen_slugs: set[str]   = set()

    for link in job_links:
        href = link.get("href", "")
        if href.startswith("http"):
            slug = href.rstrip("/").split("/job/")[-1]
        else:
            slug = href.replace("/job/", "").split("?")[0].rstrip("/")

        if not slug or slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        job_url = f"{AIJOBS_BASE}/job/{slug}"

        title = ""
        for tag_name in ("h2", "h3", "h4", "h1", "span", "p", "div"):
            elem = link.find(tag_name)
            if elem:
                t = elem.get_text(separator=" ", strip=True)
                if t and len(t) > 3 and t.lower() not in SKIP:
                    title = t[:120]
                    break
        if not title:
            title = " ".join(link.get_text(separator=" ", strip=True).split())[:120]
        if not title or len(title) < 3 or title.lower() in SKIP:
            continue

        company  = ""
        time_ago = ""
        parent   = link.parent
        if parent:
            for node_text in parent.find_all(string=True):
                t = node_text.strip()
                if not t or t == title:
                    continue
                if re.search(r'\d+[dwmhDWMH]|\bday|\bweek|\bmonth|\btoday|\byesterday|\bhour', t, re.I):
                    if not time_ago:
                        time_ago = t
                elif not company and 2 < len(t) < 60 and t.lower() not in SKIP:
                    company = t

        if not time_ago:
            for attr in ("data-date", "data-time", "datetime", "data-posted", "data-age"):
                val = link.get(attr, "")
                if val:
                    time_ago = str(val).strip()
                    break

        results.append({
            "title":    title,
            "slug":     slug,
            "url":      job_url,
            "company":  company,
            "location": "",
            "salary":   "Not specified",
            "time_ago": time_ago,
            "remote":   _infer_remote(link.get_text(" ", strip=True)),
        })

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  POINT D'ENTRÉE PRINCIPAL : scrape_aijobs
#  SerpApi → fallback HTTP direct automatique
# ─────────────────────────────────────────────────────────────────────────────

async def scrape_aijobs(
    query:   str,
    session: aiohttp.ClientSession,
) -> list[dict]:
    """
    Scrape aijobs.ai :
      1. Si SERPAPI_API_KEY présente ET serpapi installé → SerpApi
      2. Sinon (ou si SerpApi retourne 0 résultats)    → HTTP direct
    """
    use_serpapi = _SERPAPI_AVAILABLE and bool(SERPAPI_API_KEY)

    if use_serpapi:
        print(f"  [aijobs] Mode: SerpApi")
        listings = await _scrape_aijobs_serpapi(query)
        if listings:
            print(f"[aijobs] TOTAL (serpapi): {len(listings)}")
            return listings
        print(f"  [aijobs] SerpApi returned 0 results → fallback HTTP direct")

    print(f"  [aijobs] Mode: HTTP direct scraping")
    listings = await _scrape_aijobs_direct(session, max_pages=8)
    print(f"[aijobs] TOTAL (direct): {len(listings)}")
    return listings


# ─────────────────────────────────────────────────────────────────────────────
#  remoteok.com
# ─────────────────────────────────────────────────────────────────────────────

async def scrape_remoteok(
    query:   str,
    session: aiohttp.ClientSession,
) -> list[dict]:
    cutoff = datetime.now() - timedelta(days=MAX_AGE_DAYS)
    tags   = _cv_title_to_tags(query)
    print(f"  [remoteok] tags: {tags}")

    urls_to_try = []
    for tag in tags:
        urls_to_try.append({
            "url":     f"{REMOTEOK_BASE}/remote-{tag.replace(' ','-').lower()}-jobs",
            "is_json": False,
        })
    urls_to_try.append({"url": REMOTEOK_API, "is_json": True})

    raw_jobs: list[dict] = []
    used_url = ""

    for entry in urls_to_try:
        api_url = entry["url"]
        is_json = entry["is_json"]
        try:
            headers = {
                "User-Agent": BROWSER_HEADERS["User-Agent"],
                "Accept":     "application/json" if is_json else "text/html",
                "Referer":    "https://remoteok.com",
            }
            async with session.get(api_url, headers=headers,
                                   timeout=aiohttp.ClientTimeout(total=25),
                                   ssl=False) as resp:
                if resp.status == 200:
                    if is_json:
                        data     = await resp.json(content_type=None)
                        raw_jobs = [j for j in (data[1:] if isinstance(data, list) else [])
                                    if isinstance(j, dict)]
                    else:
                        raw_jobs = _parse_remoteok_html(await resp.text())
                    print(f"  [remoteok] {len(raw_jobs)} raw from {api_url}")
                    if raw_jobs:
                        used_url = api_url
                        break
                else:
                    print(f"  [remoteok] HTTP {resp.status} → {api_url}")
        except Exception as e:
            print(f"  [remoteok] error ({api_url}): {e}")

    listings: list[dict] = []
    for job in raw_jobs:
        if not isinstance(job, dict):
            continue
        title   = (job.get("position") or job.get("title") or "").strip()
        company = (job.get("company")  or "").strip()
        job_url = (job.get("url")      or "").strip()
        if not title or not job_url:
            continue
        if job_url.startswith("/"):
            job_url = f"{REMOTEOK_BASE}{job_url}"

        time_ago = job.get("time_ago", "")
        epoch    = job.get("epoch") or job.get("date")
        if epoch:
            try:
                pub_dt = datetime.fromtimestamp(int(epoch))
                if pub_dt < cutoff:
                    continue
                time_ago = _age_label(pub_dt)
            except (ValueError, TypeError):
                pass

        lo, hi, sal = job.get("salary_min"), job.get("salary_max"), job.get("salary", "")
        if lo and hi:
            try:    salary = f"${int(float(lo)):,} – ${int(float(hi)):,} / yr"
            except: salary = sal or "Not specified"
        elif lo:
            try:    salary = f"${int(float(lo)):,}+ / yr"
            except: salary = sal or "Not specified"
        else:
            salary = sal or "Not specified"

        listings.append({
            "title":    title,
            "url":      job_url,
            "company":  company,
            "salary":   salary,
            "location": job.get("location", "Worldwide / Remote") or "Worldwide / Remote",
            "remote":   "Full Remote 🌍",
            "time_ago": time_ago,
        })

    print(f"[remoteok] TOTAL: {len(listings)} (via: {used_url or 'none'})")
    return listings


def _parse_remoteok_html(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for tr in soup.find_all("tr", class_=re.compile(r'\bjob\b')):
        title_el = (tr.find(itemprop="title") or
                    tr.find(class_=re.compile(r'title|position', re.I)) or
                    tr.find(["h2", "h3"]))
        if not title_el:
            continue
        title = title_el.get_text(strip=True)
        if not title:
            continue

        job_url = ""
        link    = tr.find("a", href=re.compile(r'/[^/]+-\d+'))
        if link:
            href    = link.get("href", "")
            job_url = f"{REMOTEOK_BASE}{href}" if href.startswith("/") else href
        if not job_url:
            continue

        company_el = tr.find(itemprop="name") or tr.find(class_=re.compile(r'company', re.I))
        company    = company_el.get_text(strip=True) if company_el else ""

        epoch, time_ago = 0, ""
        date_el = tr.find("time")
        if date_el:
            try:
                pub_dt   = datetime.fromisoformat(date_el.get("datetime","").replace("Z","+00:00"))
                pub_dt_n = pub_dt.replace(tzinfo=None)
                epoch    = int(pub_dt_n.timestamp())
                time_ago = _age_label(pub_dt_n)
            except Exception:
                pass

        salary_el = tr.find(class_=re.compile(r'salary', re.I))
        salary    = salary_el.get_text(strip=True) if salary_el else "Not specified"

        jobs.append({
            "position": title, "company": company, "url": job_url,
            "salary": salary, "epoch": epoch, "time_ago": time_ago,
            "tags": [t.get_text(strip=True) for t in tr.find_all(class_=re.compile(r'\btag\b', re.I))],
        })
    return jobs