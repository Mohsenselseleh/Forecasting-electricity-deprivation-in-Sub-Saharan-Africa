# Deep Learning Indaba 2027: submission checklist (SAFE-Africa)

Source: https://deeplearningindaba.com/2027/call-for-papers/ (read 2026-12-14).

## Hard requirements from the call

- [ ] **7 pages**, IJCAI style, excluding references and appendix (accepted papers get +2 pages)
- [ ] **Anonymised**: no names, affiliations, acknowledgements, self-identifying repo links or file metadata
      - Strip author metadata from the PDF (Overleaf: `\pdfinfo{}` empty; check `exiftool paper.pdf`)
      - Link code via an anonymous mirror (e.g. anonymous.4open.science), **not** the GitHub URL under a personal account
      - Remove the ChatGPT/AI acknowledgement line that names the authors' process if it identifies them; keep a neutral AI-use statement (the call allows AI aids, and authors stay responsible)
- [ ] **At least one author is an African researcher based in Africa** (Nairobi: satisfied)
- [ ] Original work, not under review elsewhere; in English
- [ ] **Must discuss ethical considerations and limitations** (explicit section)
- [ ] PDF submitted via **Chairingtool** only: https://chairingtool.com/conferences/dli2027/main-track?role=author
- [ ] **Reciprocal reviewer** nominated (an author or qualified colleague; reviews ≥ 2 papers; max 3 nominations per reviewer). Missed reviews can lead to desk rejection.
- [ ] **No hallucinated citations** (desk-rejection risk). Use only entries marked VERIFIED/CORRECTED in `docs/literature_verification.md`.

## Dates (11:59 PM AoE, no extensions)

| Date | Item | Owner |
|---|---|---|
| ~~12 Dec~~ → **14 Dec** | New results to Mohsen (repo + app + `docs/paper_notes.md`) | Desmond |
| **20 Dec** | Abstract on Chairingtool (not reviewed; for reviewer planning) | Mohsen drafts, Desmond submits |
| 24 Dec | Full draft | Mohsen |
| **28 Dec** | Full paper PDF | both |
| 25 Feb 2027 | Notification | |
| 15 Apr 2027 | Camera-ready | |

## Reference fixes from verification (see docs/literature_verification.md)

- File (2026) **does** report 90% intervals (Ethiopia only, residual propagation, not backtested). Do **not** claim "first uncertainty quantification". Claim instead: first all-country *calibrated* intervals with *backtested* coverage, plus formal significance tests and change-based scoring.
- Ref #3 title corrected (Workineh, Worku & Zewdie, Sci Rep 16, 33066).
- Falchetta et al. 2019: Scientific Data 6, **110** (not 190006).
- Min et al.: **2013**, IJRS 34(22):8118–8141.
- State et al.: cite the xAI 2023 published version (CCIS 1902, pp. 110–125).
- World Bank OKR "machine-learning approach…" entry: **not found**. Likely a duplicate of Dhorne et al. 2021. **Delete**.
- Zhao & Wang 2025: first author Amelia Zhao; weak relevance. Consider dropping.
- Acknowledge IBM/UNDP (102-country 1 km access forecasts to 2030, not peer reviewed) and Hasan et al. 2025 in related work.

## Manuscript changes driven by the new results

- [ ] Replace "Prediction intervals and a matched LSTM evaluation remain to be completed" (abstract): both are now done.
- [ ] Replace Section 7 "Proposed uncertainty-aware extension" with results.
- [ ] Replace the median-GDP split with official World Bank income groups + bootstrap CI on the gap.
- [ ] Report the unweighted mean **and** the population-weighted rate **and** people without access.
- [ ] Add the drift baseline and the level-vs-change finding to the abstract.
- [ ] Note that tuned Ridge (Δ) shrinks covariates to ~0 (α at the top of the grid), i.e. linear covariates add little to predicting change.
- [ ] Data & reproducibility: replace "Models were not rerun" with the snapshot date from `data/raw/snapshot.json` and the anonymous repo link.
