# New SAFE paper — check against the professor's comments (scan of 22 Nov 2026)

| Page (scan) | Comment | New paper (`study_v2/paper/main.tex`) |
|---|---|---|
| 1 | "Spatio-temporal, a variant of" | Abstract: "KNN-ST, a spatio-temporal variant of the k-nearest-neighbor method". |
| 1 | Graphical abstract is missing | Five-panel graphical abstract inside the abstract box (`graphical_abstract.tex`; stand-alone copy `graphical_abstract.pdf`). |
| 1, 2 | "had" → "has" (present tense) | Whole paper in present tense (checked: only relative clauses such as "the station that took a reading" remain). |
| 1 | "(Section II-B)" struck out in the Introduction | No section references inside the Introduction text, only the closing outline. |
| 2 | "Deterministic methods: on the line of …" | Related Work has "Training-Free Methods"; SAFE's relation to them is stated at its end. |
| 2 | "Positioning of SAFE … existing … rewrite" | Section II-E **Research Gap**, written in terms of existing approaches, with Table I. |
| 2 | "Like KNN-ST" → "as in [ ]" | References are cited as "as in [n]" / "of [n]". |
| 2 | "symbols … and its meaning" | Table II "Symbols and Their Meanings". |
| 3 | No KNN-ST background inside Proposed Method | KNN-ST is described in Related Work (II-D); Section III starts with the problem statement. |
| 3 | "Is this figure similar to KNN-ST paper??" | No 3-D voxel figure. |
| 3 | "Where is the overall flow diagram" | Fig. 1, drawn in draw.io (`../diagrams/safe_flow.drawio`), and Section III-B Overview. |
| 3–5 | "Equation / Eq. 4 / Eqn. 4" uniformity | Every reference is "Eq. (n)" (macro `\Eq`). |
| 4–5 | Trailing punctuation after displayed equations | No trailing full stops/commas after displayed equations. |
| 5 | Algorithm: "clear style of writing", "change the formatting" | Algorithm 1 with `algpseudocodex`: numbered lines, vertical block lines, equation numbers as comments. |
| 5 | Table III "Parameter Setting"; "what is 6 and 8??" | Table "Parameter Setting of SAFE"; equation references written as "Eq. (n)". |
| 5 | Explanation of the algorithm should start from the beginning | Section III-B Overview comes before the details. |
| 5 | Computational cost: "put this in experimental analysis part" | Moved to Section IV, "Computational Cost and Running Time". |
| 5–6 | System configuration "can add at the beginning" | First paragraph of Section IV. |
| 6 | "Why no. of runs is not fixed?? 600, 100" | One protocol: every configuration × 10 seeds, same deletions for every method; "100" appears only as CS iterations. |
| 7 | "Where is CS" | CS is in every NE figure and table. |
| 7 | "Bold the row which performs the best" | Best value of every row in bold (Tables of NE and ablation). |
| 8 | Conclusion: "precise it" | Short conclusion paragraph. |
| 8 | "Add future direction at the end" | Section V "Conclusion and Future Directions" with a future-directions paragraph. |
| 8 | "Check all the references once; complete information" | `tools/check_refs.py` against Crossref/DataCite; datasets have URL, DOI (Mumbai) and access date. |
| 8 | "retracted journal/paper" | No retracted or predatory-publisher reference (SCIRP paper not used). |
| 8 | "Add 2–3 papers of 2026" | Du et al. 2026, Zheng et al. 2026, Liu et al. 2026 cited. |

Still open: the results text and the red `[pending]` notes are updated once the Mumbai runs finish.
