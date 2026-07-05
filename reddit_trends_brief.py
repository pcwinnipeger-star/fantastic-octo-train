"""
Reddit Trends Brief
-------------------
Pulls rising + top-of-day posts from a configured list of subreddits via
Reddit's public JSON endpoints (no OAuth needed at this volume), flags posts
that hit your watchlist keywords, pulls top comments for high-engagement
posts, then sends the whole batch to Claude for a synthesized daily brief.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python reddit_trends_brief.py

Output: prints brief to console and writes reddit_brief_YYYY-MM-DD.md

Dependencies: requests, anthropic  (pip install requests anthropic)
"""

import os
import time
import datetime
import requests

# ---------------------------------------------------------------------------
# CONFIG — edit these
# ---------------------------------------------------------------------------

SUBREDDITS = [
    "CanadianInvestor",
    "pennystocks",
    "mining",
    "Commodities",
    "UraniumSqueeze",
    "Junior_Miners",       # exists but low volume; harmless if quiet
    "Gold",
    "investing",
]

# Watchlist: any post title/body containing one of these gets flagged HIGH
# priority regardless of score. Case-insensitive substring match.
WATCHLIST = [
    "northisle", "surge copper", "getty copper", "west haven",
    "scandium", "copper", "palladium", "junior miner", "drill result",
    "teck", "highland valley", "critical mineral", "TSXV",
]

POSTS_PER_SUB = 15        # per endpoint (rising + top), pre-dedupe
COMMENT_THRESHOLD = 50    # posts with score >= this get top comments pulled
COMMENTS_PER_POST = 5
MIN_SCORE_GENERIC = 25    # ignore low-traction posts unless watchlist hit

# Model choice: Sonnet 5 = current-gen, near-Opus quality on this kind of
# bounded summarization at a fraction of the cost. Swap to "claude-haiku-4-5"
# if daily cost matters more than nuance, or "claude-opus-4-8" if you want
# deeper skeptical analysis. "claude-fable-5" works but is priced for
# multi-hour agentic work — overkill for a one-shot daily brief.
CLAUDE_MODEL = "claude-sonnet-5"

# Reddit blocks default python user-agents. Any descriptive custom string works.
HEADERS = {"User-Agent": "trends-brief/1.0 (personal research script)"}

# ---------------------------------------------------------------------------
# FETCH LAYER
# ---------------------------------------------------------------------------

def fetch_json(url, params=None):
    """GET a reddit .json endpoint with basic retry/backoff.

    Logic: unauthenticated access is rate-limited (~10 req/min is safe).
    We sleep 1.5s between calls and back off on 429. Returns None on
    persistent failure so one dead sub doesn't kill the run.
    """
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=15)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            time.sleep(1.5)  # polite pacing
            return r.json()
        except requests.RequestException as e:
            print(f"  ! fetch failed ({url}): {e}")
            time.sleep(3)
    return None


def get_posts(subreddit):
    """Pull rising + top(day) listings for one subreddit, dedupe by post id.

    Logic: 'rising' catches velocity (new posts gaining traction fast —
    your early-signal source). 'top?t=day' catches the settled consensus
    of the last 24h. Union of both = momentum + magnitude.
    """
    posts = {}
    for endpoint, params in [
        ("rising", {"limit": POSTS_PER_SUB}),
        ("top", {"limit": POSTS_PER_SUB, "t": "day"}),
    ]:
        data = fetch_json(
            f"https://www.reddit.com/r/{subreddit}/{endpoint}.json", params
        )
        if not data:
            continue
        for child in data.get("data", {}).get("children", []):
            p = child["data"]
            posts[p["id"]] = {
                "id": p["id"],
                "sub": subreddit,
                "title": p.get("title", ""),
                "body": (p.get("selftext") or "")[:1500],  # cap token cost
                "score": p.get("score", 0),
                "comments": p.get("num_comments", 0),
                "url": "https://reddit.com" + p.get("permalink", ""),
                "source": endpoint,
                "top_comments": [],
            }
    return list(posts.values())


def get_top_comments(post):
    """Fetch top-level comments for one post, sorted by score.

    Logic: comments often contain the actual signal (someone posting a
    drill-result interpretation, insider context, contrarian take). We only
    do this for high-engagement or watchlist posts to stay under rate limits.
    """
    data = fetch_json(
        f"https://www.reddit.com/comments/{post['id']}.json",
        {"limit": COMMENTS_PER_POST, "sort": "top", "depth": 1},
    )
    if not data or len(data) < 2:
        return []
    out = []
    for child in data[1].get("data", {}).get("children", []):
        c = child.get("data", {})
        body = c.get("body")
        if body and body not in ("[deleted]", "[removed]"):
            out.append({"score": c.get("score", 0), "text": body[:600]})
    return out[:COMMENTS_PER_POST]


# ---------------------------------------------------------------------------
# FILTER LAYER
# ---------------------------------------------------------------------------

def hits_watchlist(post):
    text = (post["title"] + " " + post["body"]).lower()
    return [kw for kw in WATCHLIST if kw.lower() in text]


def filter_and_rank(all_posts):
    """Keep: any watchlist hit, OR generic posts above MIN_SCORE_GENERIC.

    Logic: two-tier filter. Watchlist hits bypass the score gate because a
    5-upvote post mentioning one of your holdings is worth more to you than
    a 500-upvote meme. Everything else needs real traction to survive.
    """
    keep = []
    for p in all_posts:
        hits = hits_watchlist(p)
        if hits:
            p["watchlist_hits"] = hits
            p["priority"] = "HIGH"
            keep.append(p)
        elif p["score"] >= MIN_SCORE_GENERIC:
            p["watchlist_hits"] = []
            p["priority"] = "normal"
            keep.append(p)
    # HIGH first, then by score
    keep.sort(key=lambda p: (p["priority"] != "HIGH", -p["score"]))
    return keep


# ---------------------------------------------------------------------------
# SYNTHESIS LAYER
# ---------------------------------------------------------------------------

def build_prompt(posts):
    """Serialize posts into a compact block for Claude.

    Logic: we hand Claude structured raw material and a tight instruction,
    rather than asking it open-ended questions. Deterministic input format
    = consistent brief structure day over day, which makes trends across
    days comparable.
    """
    lines = []
    for p in posts:
        lines.append(
            f"[{p['priority']}] r/{p['sub']} | score {p['score']} | "
            f"{p['comments']} comments | via {p['source']}"
        )
        if p["watchlist_hits"]:
            lines.append(f"  WATCHLIST: {', '.join(p['watchlist_hits'])}")
        lines.append(f"  TITLE: {p['title']}")
        if p["body"]:
            lines.append(f"  BODY: {p['body']}")
        for c in p["top_comments"]:
            lines.append(f"  COMMENT ({c['score']}): {c['text']}")
        lines.append(f"  LINK: {p['url']}")
        lines.append("")
    return "\n".join(lines)


def synthesize(posts_block, date_str):
    from anthropic import Anthropic

    client = Anthropic()  # reads ANTHROPIC_API_KEY from env
    system = (
        "You are an investment intelligence analyst producing a daily Reddit "
        "monitoring brief for a self-directed investor focused on Canadian "
        "junior resource equities (copper, gold, scandium, palladium) and "
        "critical minerals. Be terse and signal-focused. Skepticism is "
        "mandatory: Reddit posts about microcaps are frequently pumps — flag "
        "promotional language, single-account hype, and unverifiable claims."
    )
    user = (
        f"Reddit monitoring data for {date_str}:\n\n{posts_block}\n\n"
        "Produce a brief with these sections:\n"
        "1. WATCHLIST MENTIONS — anything touching flagged tickers/keywords, "
        "with a one-line credibility read on each.\n"
        "2. EMERGING THEMES — topics appearing across multiple subs/posts.\n"
        "3. SENTIMENT SHIFTS — notable bullish/bearish tone changes.\n"
        "4. WORTH A CLICK — max 3 links actually worth reading, with why.\n"
        "5. NOISE — one line on what dominated volume but carries no signal.\n"
        "If a section is empty, say 'Nothing today.' Do not pad."
    )
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


# ---------------------------------------------------------------------------
# HTML RENDER LAYER
# ---------------------------------------------------------------------------

import html as html_mod


def md_to_html(text):
    """Convert Claude's markdown brief to HTML.

    Logic: use the 'markdown' package if installed (pip install markdown),
    otherwise fall back to escaped <pre> so the script never hard-fails on
    a missing optional dependency. Escaping matters: never trust LLM output
    or Reddit content as raw HTML.
    """
    try:
        import markdown
        return markdown.markdown(text, extensions=["nl2br"])
    except ImportError:
        return "<pre>" + html_mod.escape(text) + "</pre>"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reddit Brief — {{DATE}}</title>
<style>
  :root {
    --ink: #1c2530; --muted: #66707c; --line: #dde1e6;
    --bg: #fafbfc; --card: #ffffff;
    --high: #b3261e; --high-bg: #fdeceb;
    --norm: #0a6e4f; --norm-bg: #e8f3ee;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  .wrap { max-width: 860px; margin: 0 auto; padding: 28px 20px 60px; }
  .mono { font-family: ui-monospace, "Cascadia Code", Menlo, monospace; }
  header { border-bottom: 2px solid var(--ink); padding-bottom: 14px; }
  header h1 { margin: 0; font-size: 22px; letter-spacing: -0.01em; }
  header .meta { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
  h2.sec {
    font-size: 12px; letter-spacing: 0.09em; text-transform: uppercase;
    color: var(--muted); margin: 34px 0 10px;
    border-bottom: 1px solid var(--line); padding-bottom: 6px;
  }
  .brief { background: var(--card); border: 1px solid var(--line);
    border-radius: 6px; padding: 4px 20px; }
  .brief h1, .brief h2, .brief h3 { font-size: 15px; margin: 18px 0 6px; }
  .post { padding: 12px 2px; border-bottom: 1px solid var(--line); }
  .post .row1 { font-size: 12px; color: var(--muted); }
  .post .title { display: block; margin: 3px 0 2px; font-size: 15px;
    font-weight: 600; color: var(--ink); text-decoration: none; }
  .post .title:hover { text-decoration: underline; }
  .badge { display: inline-block; font-size: 10.5px; font-weight: 700;
    letter-spacing: 0.05em; padding: 1px 7px; border-radius: 3px;
    vertical-align: 1px; margin-right: 6px; }
  .badge.high { color: var(--high); background: var(--high-bg); }
  .badge.norm { color: var(--norm); background: var(--norm-bg); }
  .hits { font-size: 12px; color: var(--high); }
  footer { margin-top: 40px; font-size: 11.5px; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Reddit Trends Brief</h1>
    <div class="meta mono">{{DATE}} &middot; {{N_POSTS}} posts kept &middot; {{N_HIGH}} watchlist hits &middot; subs: {{SUBS}}</div>
  </header>
  <h2 class="sec">Synthesis</h2>
  <div class="brief">{{BRIEF}}</div>
  <h2 class="sec">Source posts</h2>
  {{POSTS}}
  <footer class="mono">Generated by reddit_trends_brief.py &middot; monitoring output, not investment advice</footer>
</div>
</body>
</html>
"""


def render_post(p):
    """One post row. Everything from Reddit gets escaped — post titles are
    user-generated content and would otherwise inject straight into HTML."""
    esc = html_mod.escape
    badge = ('<span class="badge high">WATCHLIST</span>'
             if p["priority"] == "HIGH"
             else '<span class="badge norm">' + esc(p["source"]) + "</span>")
    hits = ""
    if p["watchlist_hits"]:
        hits = ('<div class="hits mono">&#9654; ' +
                esc(", ".join(p["watchlist_hits"])) + "</div>")
    return (
        '<div class="post">'
        f'<div class="row1 mono">{badge}r/{esc(p["sub"])} &middot; '
        f'{p["score"]} pts &middot; {p["comments"]} comments</div>'
        f'<a class="title" href="{esc(p["url"])}">{esc(p["title"])}</a>'
        f"{hits}</div>"
    )


def render_html(posts, brief_md, date_str, subs):
    n_high = sum(1 for p in posts if p["priority"] == "HIGH")
    return (
        HTML_TEMPLATE
        .replace("{{DATE}}", date_str)
        .replace("{{N_POSTS}}", str(len(posts)))
        .replace("{{N_HIGH}}", str(n_high))
        .replace("{{SUBS}}", html_mod.escape(", ".join(subs)))
        .replace("{{BRIEF}}", md_to_html(brief_md))
        .replace("{{POSTS}}", "\n".join(render_post(p) for p in posts))
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    date_str = datetime.date.today().isoformat()
    print(f"Reddit Trends Brief — {date_str}\n")

    all_posts = []
    for sub in SUBREDDITS:
        print(f"Fetching r/{sub}...")
        all_posts.extend(get_posts(sub))

    posts = filter_and_rank(all_posts)
    print(f"\n{len(all_posts)} posts pulled, {len(posts)} kept after filter.")

    # Comments only for watchlist hits or high-engagement posts (rate limits)
    for p in posts:
        if p["priority"] == "HIGH" or p["score"] >= COMMENT_THRESHOLD:
            print(f"  pulling comments: {p['title'][:60]}")
            p["top_comments"] = get_top_comments(p)

    if not posts:
        print("Nothing above threshold today.")
        return

    print("\nSynthesizing with Claude...\n")
    brief = synthesize(build_prompt(posts), date_str)

    md_file = f"reddit_brief_{date_str}.md"
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(f"# Reddit Trends Brief — {date_str}\n\n{brief}\n")

    html_file = f"reddit_brief_{date_str}.html"
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(render_html(posts, brief, date_str, SUBREDDITS))

    print(brief)
    print(f"\nSaved to {md_file} and {html_file}")


if __name__ == "__main__":
    main()
