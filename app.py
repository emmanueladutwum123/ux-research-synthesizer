#!/usr/bin/env python3
"""
UX Research Synthesizer — AI-powered research repository
Upload interview transcripts or survey CSVs → Claude extracts themes,
tags insights, and surfaces patterns across your research corpus.
"""

import os
import json
import csv
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify, render_template
import anthropic

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
DATA_FILE = BASE_DIR / "data" / "research.json"
UPLOAD_DIR.mkdir(exist_ok=True)
DATA_FILE.parent.mkdir(exist_ok=True)

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

ALLOWED_EXT = {".txt", ".csv", ".md"}


# ── Data helpers ─────────────────────────────────────────────────────────────

def load_db() -> dict:
    if DATA_FILE.exists():
        return json.loads(DATA_FILE.read_text())
    return {"entries": []}


def save_db(db: dict) -> None:
    DATA_FILE.write_text(json.dumps(db, indent=2))


# ── AI synthesis ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior UX researcher specializing in employee experience.
Your job is to analyze research transcripts and survey data, then return structured insights.
Always respond with valid JSON only — no markdown fences, no extra text."""

SYNTHESIS_PROMPT = """Analyze this research content and return a JSON object with exactly these fields:

{{
  "summary": "2-3 sentence executive summary of the key finding",
  "themes": ["theme1", "theme2", "theme3"],
  "pain_points": ["specific pain point 1", "specific pain point 2"],
  "opportunities": ["opportunity 1", "opportunity 2"],
  "sentiment": "positive | neutral | negative | mixed",
  "confidence": "high | medium | low",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "quotes": ["verbatim quote 1 (if present)", "verbatim quote 2 (if present)"]
}}

Research content:
---
{content}
---"""


def synthesize(content: str, filename: str) -> dict:
    """Call Claude to extract structured insights from raw research content."""
    prompt = SYNTHESIS_PROMPT.format(content=content[:12000])  # stay within context
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = message.content[0].text.strip()
    result = json.loads(raw)
    result["id"] = str(uuid.uuid4())[:8]
    result["filename"] = filename
    result["created_at"] = datetime.now().isoformat()
    result["word_count"] = len(content.split())
    return result


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"Unsupported file type '{ext}'. Use .txt, .csv, or .md"}), 400

    raw_bytes = file.read()
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        content = raw_bytes.decode("latin-1")

    # For CSVs, flatten to readable text for the AI
    if ext == ".csv":
        lines = content.splitlines()
        reader = csv.reader(lines)
        content = "\n".join(", ".join(row) for row in reader)

    if len(content.strip()) < 50:
        return jsonify({"error": "File content too short to analyze"}), 400

    try:
        entry = synthesize(content, file.filename)
    except json.JSONDecodeError:
        return jsonify({"error": "AI returned malformed JSON — try again"}), 500
    except anthropic.APIError as e:
        return jsonify({"error": f"Claude API error: {str(e)}"}), 500

    db = load_db()
    db["entries"].insert(0, entry)
    save_db(db)

    return jsonify({"success": True, "entry": entry})


@app.route("/api/entries", methods=["GET"])
def get_entries():
    db = load_db()
    tag = request.args.get("tag", "").strip().lower()
    sentiment = request.args.get("sentiment", "").strip().lower()
    q = request.args.get("q", "").strip().lower()

    entries = db["entries"]
    if tag:
        entries = [e for e in entries if tag in [t.lower() for t in e.get("tags", [])]]
    if sentiment:
        entries = [e for e in entries if e.get("sentiment", "") == sentiment]
    if q:
        entries = [
            e for e in entries
            if q in e.get("summary", "").lower()
            or q in e.get("filename", "").lower()
            or any(q in t.lower() for t in e.get("themes", []))
        ]
    return jsonify({"entries": entries, "total": len(entries)})


@app.route("/api/entries/<entry_id>", methods=["DELETE"])
def delete_entry(entry_id):
    db = load_db()
    db["entries"] = [e for e in db["entries"] if e.get("id") != entry_id]
    save_db(db)
    return jsonify({"success": True})


@app.route("/api/export", methods=["GET"])
def export_csv():
    from flask import Response
    db = load_db()
    if not db["entries"]:
        return jsonify({"error": "No entries to export"}), 400

    import io
    output = io.StringIO()
    fieldnames = ["id", "filename", "created_at", "summary", "sentiment",
                  "confidence", "themes", "pain_points", "opportunities", "tags", "quotes", "word_count"]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for e in db["entries"]:
        row = dict(e)
        for f in ["themes", "pain_points", "opportunities", "tags", "quotes"]:
            row[f] = " | ".join(row.get(f, []))
        writer.writerow(row)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=research_export.csv"},
    )


@app.route("/api/aggregate", methods=["GET"])
def aggregate():
    """Surface cross-study patterns across all entries."""
    db = load_db()
    if len(db["entries"]) < 2:
        return jsonify({"error": "Upload at least 2 research files to see cross-study patterns"}), 400

    all_themes: dict[str, int] = {}
    all_tags: dict[str, int] = {}
    sentiments: dict[str, int] = {}

    for e in db["entries"]:
        for t in e.get("themes", []):
            all_themes[t] = all_themes.get(t, 0) + 1
        for t in e.get("tags", []):
            all_tags[t] = all_tags.get(t, 0) + 1
        s = e.get("sentiment", "neutral")
        sentiments[s] = sentiments.get(s, 0) + 1

    top_themes = sorted(all_themes.items(), key=lambda x: x[1], reverse=True)[:10]
    top_tags = sorted(all_tags.items(), key=lambda x: x[1], reverse=True)[:15]

    return jsonify({
        "total_studies": len(db["entries"]),
        "top_themes": [{"theme": t, "count": c} for t, c in top_themes],
        "top_tags": [{"tag": t, "count": c} for t, c in top_tags],
        "sentiment_breakdown": sentiments,
    })


if __name__ == "__main__":
    print("\n🔬 UX Research Synthesizer — http://127.0.0.1:5050\n")
    app.run(host="127.0.0.1", port=5050, debug=True)
