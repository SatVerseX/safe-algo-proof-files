"""Get a BibTeX entry from a DOI (Crossref), so that a reference is added to
the paper from one code only.

    python doi2bib.py 10.1109/JSEN.2020.3024976                # print entry
    python doi2bib.py 10.1109/JSEN.2020.3024976 --add ../paper/refs.bib
    python doi2bib.py 10.1109/JSEN.2020.3024976 --key marchang2021 --add refs.bib

The entry uses the IEEE journal abbreviation when Crossref has one, keeps
the `doi' field (printed by IEEEtranDOI.bst), and gets the key
<first author's family name><year> unless --key is given. In the paper
the reference is then cited with \\cite{<key>}.
"""
import argparse
import html
import json
import re
import sys
import urllib.request

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def crossref(doi):
    req = urllib.request.Request(f"https://api.crossref.org/works/{doi}",
                                 headers={"User-Agent": "doi2bib/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]


def tex(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s or ""))      # drop JATS tags, decode &amp; etc.
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s.strip()


def initials(given):
    parts = re.split(r"[\s]+", given.strip())
    out = []
    for p in parts:
        sub = p.split("-")
        out.append("-".join(x[0] + "." for x in sub if x))
    return " ".join(out)


def to_bib(m, key=None):
    authors = [f"{initials(a.get('given', ''))} {a['family']}".strip() for a in m.get("author", [])]
    date = (m.get("published-print") or m.get("published") or m.get("issued"))["date-parts"][0]
    year, month = date[0], (date[1] if len(date) > 1 else None)
    typ = m["type"]
    kind = {"journal-article": "article", "proceedings-article": "inproceedings",
            "book-chapter": "incollection", "book": "book"}.get(typ, "misc")
    key = key or re.sub(r"[^a-z]", "", (m.get("author") or [{"family": "anon"}])[0]["family"].lower()) + str(year)
    f = {"author": " and ".join(authors), "title": tex(m["title"][0])}
    venue = (m.get("short-container-title") or m.get("container-title") or [""])[0]
    if kind == "article":
        f["journal"] = tex(venue)
    elif kind in ("inproceedings", "incollection"):
        f["booktitle"] = tex((m.get("container-title") or [""])[0])
    for k in ("volume", "issue", "page"):
        if m.get(k):
            f[{"issue": "number", "page": "pages"}.get(k, k)] = m[k].replace("-", "--")
    if m.get("article-number"):
        f["note"] = f"Art. no. {m['article-number']}"
    if kind == "book":
        f["publisher"] = tex(m.get("publisher", ""))
    f["year"] = str(year)
    lines = [f"@{kind}{{{key},"]
    for k, v in f.items():
        lines.append(f"  {k:<9} = {{{v}}},")
    if month:
        lines.append(f"  month     = {MONTHS[month - 1]},")
    lines.append(f"  doi       = {{{m['DOI']}}}")
    lines.append("}")
    return key, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dois", nargs="+")
    ap.add_argument("--key", help="citation key (only with one DOI)")
    ap.add_argument("--add", help="append to this .bib file (skips DOIs already in it)")
    a = ap.parse_args()
    existing = open(a.add, encoding="utf-8").read().lower() if a.add else ""
    for doi in a.dois:
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip())
        if a.add and doi.lower() in existing:
            print(f"% {doi} is already in {a.add}", file=sys.stderr)
            continue
        key, entry = to_bib(crossref(doi), a.key if len(a.dois) == 1 else None)
        if a.add:
            with open(a.add, "a", encoding="utf-8") as fh:
                fh.write("\n" + entry + "\n")
            print(f"added \\cite{{{key}}}  ({doi})")
        else:
            print(entry)


if __name__ == "__main__":
    main()
