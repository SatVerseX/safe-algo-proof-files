# SAFE paper: response to the professor's comments (scan of 22 Nov 2026)

Revised paper: `main.pdf` (source `main.tex`). Graphical abstract: `graphical_abstract.pdf`.
Layout, fonts and colours are the same as the original manuscript (`safestyle.sty`).

## Comments and changes

| Page | Comment | Change |
|---|---|---|
| 1 | "Spatio-temporal, a variant of" (on "KNN-ST, a k-nearest-neighbor method") | Abstract now says "KNN-ST, a spatio-temporal variant of the k-nearest-neighbor method". |
| 1 | Graphical abstract is missing | Added a five-panel graphical abstract inside the abstract box on page 1: (1) sparse sensing map with a missing reading, (2) temporal path, (3) spatial path, (4) gap-aware fusion with the λ slider and fallback zone, (5) results. A stand-alone copy with a title is in `graphical_abstract.pdf`. |
| 1, 2 | "had" → "has" | Abstract and contribution 4 use the present tense. |
| 1 | "(Section II-B)" struck out | Removed from the Introduction. |
| 2 | "B. Deterministic Methods: on the line of deterministic methods" | "SAFE belongs to this group" moved to the end of II-B as "SAFE follows this line of deterministic methods". |
| 2 | "C. Positioning of SAFE": "existing … rewrite this" | Renamed **II-D Research Gap** and rewritten in terms of existing approaches (Table I). |
| 2 | "Like KNN-ST": "as in [ ]" | Now reads "As in [17], SAFE first voxelizes the data." |
| 2 | "Table II lists the symbols … and its meaning" | Now reads "lists the symbols and their meanings". |
| 3 | "No need to [put] background of KNN-ST [here]" | Background moved out of Proposed Method into **II-C KNN-ST**. |
| 3 | "Is this figure similar to KNN-ST paper??" | Fig. 1 of the original (3-D voxel view) replaced by a new time–station view (now Fig. 2). Its 4 neighbours are checked against d_ST in code. |
| 3 | "Where is the overall flow diagram of the proposed model" | Added **Fig. 1**, the overall flow of SAFE, and a new subsection **III-B Overview of SAFE**. |
| 3–5 | "equation / Eq. 4 / Eqn. 4 / Equation 10 (uniformity)" | Every equation reference is now "Eq. (n)". |
| 4–5 | "remove" next to Eqs. (4), (6), (7), (11), (12) | Trailing punctuation removed from displayed equations. |
| 4 | "(Section III-B)" struck out | Removed. |
| 5 | Algorithm 1: "use clear style of writing" | Rewritten: one step per line, equation numbers as comments, labelled lines referenced in the text. |
| 5 | Algorithm 2: "change the formatting" | Reformatted in the same style. |
| 5 | Table III: "Parameter Setting"; "what is 6 and 8??" | Retitled "Parameter Setting of SAFE"; entries say "From the data, Eq. (6)" and "Eq. (8)". |
| 5 | "Explanation of the algorithm should start from the beginning" | The algorithm is now explained at the start of Section III (III-B), before the details. |
| 5 | Computational cost: "put this in experimental analysis part" | Moved to **IV-D Computational Cost and Execution Time**, with measured times. |
| 5 | "Can put system configuration too" | IV-A now starts with the system configuration (CPU, memory, OS, Python and library versions). |
| 6 | "Why no. of runs is not fixed?? 600, 100" | One protocol for every method: 64 configurations × 10 seeds = **640 runs per method**, with identical deletions. The single-run section and the older implementation were removed. "100" was the number of CS optimization iterations, and is now described as such. |
| 6 | "System configuration … can add at the beginning" | Done (see above). |
| 7 | Fig. 3: "Where is CS" | CS is now in every NE plot (Fig. 4) and in the time plot (Fig. 7). |
| 7 | Table V: "Bold the row which performs the best" | The best NE of every row is in bold (Table IV). |
| 8 | Conclusion: "precise it" | Shortened. |
| 8 | "Add future direction at the end" | Section V is now "Conclusion and Future Directions". |
| 8 | "Check all the references once; complete information" | All references checked against Crossref/publisher pages; DOIs added. Fixed: Guo et al. and Wang et al. are 2024 (not 2023). Deuri et al. completed (IEEE GCON 2025, pp. 1–6). Toye et al. completed (CHIL 2025, PMLR 287:480–501). Datasets have URL/DOI and access date. |
| 8 | "Add 2–3 papers of 2026" | Added Du et al. (IEEE TMC, Sep. 2026), Zheng et al. (IEEE TMC, Dec. 2026) and Liu et al. (IEEE TKDE, Nov. 2026). |

## Comments that could not be read with certainty

- **Page 8, "retracted journal/paper" (next to ref. [8]).** Toye et al. (PMLR 287) is a valid, non-retracted paper. If the comment refers to Alwateer et al. (*J. Comput. Commun.*, SCIRP), it can be replaced.
- **Page 1, "Intro … later".** Not acted on.

## What changed in the results (please note)

All experiments were re-run on this machine with one protocol: Seoul 60 + Temperature 4 configurations, 10 seeds each, the same deletions for all three methods. Code: `SAFE_code/`.

- **SAFE vs KNN-ST:** SAFE is better in all 640 runs. On Seoul data the reduction is 0.5–10.5% per run (mean 4.5%). One year at loss 0.4: NO2 8.4%, PM10 5.6%, PM2.5 3.8%; these are close to the old Table V. On the Temperature data the reduction is only 0.2–1.0%.
- **Compressive sensing:** the old version failed (NE = 1.0) on NO2 because the regularization drove the very small NO2 values to zero. CS now runs on scaled values, which makes it a fair and stronger baseline. SAFE is better in 585 of 640 runs (59 of 64 configurations). **CS is better in 5 configurations** (NO2/PM10, 1–8 months, loss 0.6–0.8), by at most 0.024 NE. The old claim "beat CS in all 64 configurations" is therefore no longer made.
- **Run time:** SAFE takes 1.04× the time of KNN-ST (previously 1.35–1.6×), because both now use an exact, vectorized neighbour search.

## Second round (25 Nov 2026): points i–v, applied to this paper and to the new paper (`study_v2/paper`)

| Point | Change |
|---|---|
| i. BibTeX: set the citation from a single code | Every reference is one entry in `refs.bib` and is cited only by `\cite{key}`. The DOI is a proper `doi` field (no hand-written links); `IEEEtranDOI.bst` (IEEEtran + DOI) prints it as "doi: …". A new reference is added from its DOI alone: `python ../study_v2/tools/doi2bib.py <DOI> --key <key> --add refs.bib`. |
| ii. Method flow diagram in draw.io | Fig. 1 is now drawn in draw.io: `figures/safe_flow.drawio` (new paper: `study_v2/diagrams/lavis_flow.drawio`). The paper includes `figures/safe_flow.pdf` once it is exported from draw.io; until then the TikZ copy of the same diagram is shown. |
| iii. Present tense | Remaining past-tense statements changed (Related Work, Results, Conclusion), e.g. "gave → gives", "had → has", "took → takes", "This paper presented → presents". |
| iv. Reference list: category / retracted | All DOIs checked against Crossref, including the Retraction Watch data (`reference_check.md`, script `study_v2/tools/check_refs.py`): no retraction, withdrawal or expression of concern. Alwateer et al. (J. Comput. Commun., SCIRP; publisher on the archived Beall's list) is replaced by Lachin, Clin. Trials 2016. Toye et al. verified in PMLR 287 and its URL added. |
| v. Line formatting of the algorithm | Algorithms use `algpseudocodex`: every line is numbered and each block (for/if/while) has a vertical line, without "end" lines. Line references in the text update automatically. |
