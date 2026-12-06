# Study methods

## Sample

The M.Tech alumni directory of IIT Kanpur's Department of Management Sciences lists campus CVs by cohort. We accessed 61 PDF links across the three archive cohorts ending in 2020, 2021 and 2022. For each cohort we took the first ten eligible records in URL order. Eligibility required a readable placement CV with quantitative or analytics work and no more than two years of documented prior full-time employment. One earlier record in the last cohort documented more than two years and was skipped. This is a convenience sample from one institution. It includes master's students, internships, some short full-time jobs and shared course projects. It cannot establish that each person met every requirement of every posting.

## Frozen comparison

Each candidate is one unit and receives equal weight. Baseline tiers use average semantic match across the five jobs. Sort descending and break an exact tie by CV identifier. Top, middle and bottom each contain ten CVs. Source PDFs are converted to plain text with PDFium, whitespace is normalized, contact headers and links are excluded, and printed line numbers in one numbered CV are removed. Text extraction can preserve imperfections in reading order and mathematical notation. Layout is outside the score.

J1 AOSC Technologies was the sole editing target. J2 through J5 were used in scoring and tier assignment, so they are comparison jobs that were not targeted in the edits, not an independently sampled test set. All CVs were scored against all five. Relevant duties and requirements were extracted from the actual postings, omitting website navigation, pay, company introductions and application instructions where possible. The J1 PDF repeats the vacancy; one copy was used. Reference Globe's posting is hosted on a training and placement provider's board.

## Intervention

The assistant in this chat (Codex, GPT-6 family) drafted the 20 factual revisions in a batch after baseline grouping. No separate API, random seed or fixed temperature was used for generation. The normalized editing instruction below documents the constraints. The frozen replacements are recorded in edits.json.

Edit one existing internship, work or academic-project passage for the AOSC Technologies Management Trainee – Data Analysis posting. Use concise action-oriented language and standard analytical terminology where the source supports it. Use only facts already stated in the selected passage and its heading. Preserve whether an item was proposed, studied, built or achieved. Preserve skills, credentials, tools, named organizations, dates and quantitative results. Do not introduce performance claims or responsibilities. Leave other passages in their original positions. Where evidence is unclear, retain the uncertainty. Compare replacement with source before scoring.

Each revised passage was checked against the source, including numeric claims and levels of responsibility. The check was by the same assistant. It is not independent or applicant verification. Selection of one relevant passage per CV was judgmental and unblinded to the initial group. The conservative one-passage intervention differs from rewriting an entire CV or repeatedly optimizing against scores. There was no revision in response to the second-run scores.

## Semantic score

Model: sentence-transformers/all-MiniLM-L6-v2. Revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. ONNX CPU backend, FP32, no truncation. Consecutive, nonoverlapping 254-content-token chunks receive a CLS and SEP token. Average final token vectors within a chunk, L2-normalize, then average the chunk vectors weighted by content-token counts and L2-normalize the document. Match index = 50 × (1 + cosine). A cosine of zero maps to 50. A score is not a probability or a commercial ATS score. Contiguous chunk boundaries can move after an edit. Code in scorer.py specifies exact operations.

## Uncertainty and secondary check

The descriptive percentile intervals use 20,000 within-group CV-level resamples, fixing the five postings and observed group assignments. Before and after scores stay paired. The intervals do not capture source selection, uncertainty in group assignment, the choice of scorer, or variability across other possible rewrites. The top benchmark was held fixed. An improvement among the edited groups cannot show they benefit more than the top group would if also edited.

The post-hoc TF-IDF check retains the MiniLM-defined tiers. It fits a vocabulary and smoothed IDF on the 30 originals and five jobs, uses raw term frequencies with L2 normalization, and scores 100 × cosine. Different score scales make directions more comparable than magnitudes. Only the MiniLM result is the primary result.

