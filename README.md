# Can AI editing close a résumé screening gap?

A two-run pilot using 30 real, early-career placement CVs, five Indian analyst postings, and a fact-preserving, single-passage edit to each of the 20 initially lower-scoring CVs. The benchmark is the ten highest-scoring originals.

| Gap to the original top ten | Before | After |
| --- | ---: | ---: |
| Middle ten | 3.62 | 3.46 |
| Bottom ten | 6.48 | 6.84 |

Both paired uncertainty intervals include zero. A keyword scorer reversed the directions of the two changes. Baseline text-match groups are distinct from independently assessed qualifications, and the sample comes from a single graduate program. [Methods and limitations](METHODS.md)

![Semantic screening scores before and after targeting one passage](score-change.png)

## Reproduce the brief

[Download or open the notebook](Reproduce.ipynb). Run all cells to rebuild the rankings, paired uncertainty intervals and chart. Inputs for this analysis are embedded in the notebook. The [score table](data/scores.csv) contains all 250 distinct résumé-version and vacancy pairs. The [vacancy catalogue](jobs.csv) links to each original posting.

## Rebuild scores from source documents

Use Python 3.12 in the repository folder.

```sh
python -m pip install -r requirements.txt
python rebuild.py
```

The script fetches the selected source PDFs from IIT Kanpur, extracts job text from the five original postings, applies the frozen edits, downloads the pinned MiniLM model and verifies the numerical results. Full text is assembled on the reader’s computer under the ignored `local/` folder. The public repository carries numerical outputs, source fingerprints and replacement passages. The [university archive](https://www.iitk.ac.in/doms/mtech-alumni) hosts the original CVs.

If an archive link expires or a source has changed, the rebuild reports the missing or changed input. The score-level notebook remains usable from the frozen data. Source retrieval date was 6 December 2026.
