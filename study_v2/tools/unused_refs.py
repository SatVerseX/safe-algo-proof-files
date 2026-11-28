"""List (and optionally remove) .bib entries that no .tex file of the paper cites.

    python unused_refs.py ../paper              # list
    python unused_refs.py ../paper --remove     # remove them from refs.bib
"""
import glob
import os
import re
import sys

folder = sys.argv[1]
tex = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(folder, "*.tex")))
cited = {k.strip() for group in re.findall(r"\\cite\{([^}]*)\}", tex) for k in group.split(",")}
path = os.path.join(folder, "refs.bib")
bib = open(path, encoding="utf-8").read()
entries = re.findall(r"@\w+\{([^,\s]+),.*?\n\}\n?", bib, re.S)
spans = [(m.group(1), m.start(), m.end()) for m in re.finditer(r"@\w+\{([^,\s]+),.*?\n\}\n?", bib, re.S)]
unused = [k for k, _, _ in spans if k not in cited]
missing = sorted(cited - {k for k, _, _ in spans})
print(f"{len(spans)} entries, {len(cited)} cited; unused: {unused}; cited but not in .bib: {missing}")
if "--remove" in sys.argv and unused:
    out, last = [], 0
    for k, a, b in spans:
        if k in unused:
            out.append(bib[last:a])
            last = b
    out.append(bib[last:])
    new = re.sub(r"\n{3,}", "\n\n", "".join(out))
    open(path, "w", encoding="utf-8").write(new)
    print("removed", len(unused), "entries from", path)
