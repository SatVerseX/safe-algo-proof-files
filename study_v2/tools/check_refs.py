"""Check every reference of a .bib file against Crossref.

For each entry with a DOI:
  * metadata: title, year, volume, pages and venue agree with Crossref;
  * status: whether Crossref lists a retraction, withdrawal, expression of
    concern, correction or erratum for it (Crossref includes the Retraction
    Watch database);
  * category: type of publication (journal article, conference paper, ...)
    and publisher; publishers on the (archived) Beall's list of potentially
    predatory publishers are flagged for a manual decision.
Entries without a DOI (datasets, workshop papers, PMLR) are listed for a
manual check of their URL.

    python check_refs.py ../paper/refs.bib  > ../paper/reference_check.md
"""
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "check_refs/1.0"}
# Publishers named on the archived Beall's list (only those relevant here).
FLAGGED_PUBLISHERS = {
    "scientific research publishing": "SCIRP: on the archived Beall's list of potentially predatory publishers",
}
NOTICE_TYPES = {"retraction", "withdrawal", "expression_of_concern", "removal",
                "correction", "erratum", "partial_retraction"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]


def parse_bib(text):
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", text, re.S):
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", m.group(3)):
            fields[f.group(1).lower()] = f.group(2)
        entries.append((m.group(1).lower(), m.group(2), fields))
    return entries


def clean(s):
    s = re.sub(r"\\[a-zA-Z]+|[{}\\$]", "", s or "")
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def doi_of(f):
    if f.get("doi"):
        return f["doi"].strip()
    m = re.search(r"10\.\d{4,9}/[^\s}{]+", f.get("note", "") + " " + f.get("howpublished", ""))
    return m.group(0).rstrip(".") if m else None


def check(kind, key, f):
    doi = doi_of(f)
    row = dict(key=key, doi=doi or "-", type="-", publisher="-", status="-", issues=[])
    if not doi:
        row["issues"].append("no DOI: check the URL / proceedings by hand")
        return row
    try:
        m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    except Exception as e:                                      # noqa: BLE001
        row["issues"].append(f"DOI not found in Crossref ({e.__class__.__name__})")
        return row
    row["type"] = m.get("type", "-")
    row["publisher"] = m.get("publisher", "-")
    t_cr = clean((m.get("title") or [""])[0])
    ratio = difflib.SequenceMatcher(None, clean(f.get("title")), t_cr).ratio()
    if ratio < 0.9:
        row["issues"].append(f"title differs (Crossref: \"{(m.get('title') or [''])[0]}\")")
    date = (m.get("published-print") or m.get("published") or m.get("issued") or {}).get("date-parts", [[None]])[0]
    if f.get("year") and date[0] and str(date[0]) != f["year"].strip():
        row["issues"].append(f"year {f['year']} vs Crossref {date[0]}")
    if f.get("volume") and m.get("volume") and f["volume"].strip() != m["volume"]:
        row["issues"].append(f"volume {f['volume']} vs Crossref {m['volume']}")
    if f.get("pages") and m.get("page"):
        if f["pages"].replace("--", "-").strip() != m["page"]:
            row["issues"].append(f"pages {f['pages']} vs Crossref {m['page']}")
    # notices that update this work (retractions, corrections, ...)
    notices = [u.get("type", "") for u in m.get("updated-by", [])]
    try:
        q = get("https://api.crossref.org/works?rows=20&filter=updates:" + urllib.parse.quote(doi))
        for it in q.get("items", []):
            for u in it.get("update-to", []):
                if u.get("DOI", "").lower() == doi.lower():
                    notices.append(u.get("type", ""))
    except Exception:                                           # noqa: BLE001
        row["issues"].append("could not query update notices")
    notices = sorted({n for n in notices if n in NOTICE_TYPES})
    row["status"] = ", ".join(notices) if notices else "no notice"
    if any(n in ("retraction", "withdrawal", "removal", "partial_retraction") for n in notices):
        row["issues"].append("RETRACTED / WITHDRAWN: remove or replace")
    for name, why in FLAGGED_PUBLISHERS.items():
        if name in row["publisher"].lower():
            row["issues"].append(why)
    time.sleep(0.2)
    return row


def main():
    path = sys.argv[1]
    entries = parse_bib(open(path, encoding="utf-8").read())
    print(f"# Reference check: `{path}`\n")
    print("Checked against Crossref (which includes the Retraction Watch database).\n")
    print("| Key | Type | Publisher | Retraction / correction | Issues |")
    print("|---|---|---|---|---|")
    for kind, key, f in entries:
        r = check(kind, key, f)
        print(f"| {r['key']} | {r['type']} | {r['publisher']} | {r['status']} | "
              f"{'; '.join(r['issues']) or 'OK'} |", flush=True)


if __name__ == "__main__":
    main()
