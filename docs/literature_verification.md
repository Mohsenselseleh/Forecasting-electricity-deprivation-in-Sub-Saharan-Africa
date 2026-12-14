# SAFE-Africa — literature verification and positioning (checked 2026-12-14)

Rules followed: every entry below was checked against a page or record that was actually opened (publisher page, Crossref API record, proceedings page, or downloaded PDF). Anything not confirmed is marked "could not verify".

**Summary of Task A:** 17 references checked. **11 VERIFIED**, **5 CORRECTED**, **1 NOT FOUND**.

---

## TASK A — Verification of listed references

### 1. File (2026), Discover Sustainability — VERIFIED (key comparator)

- **Metadata:** Sena Gemechis File (sole author; ORCID 0009-0007-9742-9530; Faculty of Electrical and Computer Engineering, Jimma Institute of Technology, Jimma University, Ethiopia). "An interpretable machine learning framework for SDG 7 electricity access forecasting and policy scenario analysis in sub-Saharan Africa." *Discover Sustainability* (2026). DOI 10.1007/s43621-026-05053-0. Received 12 Jul 2026, accepted 13 Oct 2026, published online 18 Oct 2026. Open access, CC BY 4.0.
- **Discrepancy / note:** The paper is an **"Article in Press"**. Springer says it is "subject to further edits and will be replaced automatically by the final Version of Record". It has **no volume or article number yet**, and Crossref lists none. Cite it as *Discov Sustain* (2026), with the DOI. Check again before camera-ready.
- **Checked:** https://link.springer.com/article/10.1007/s43621-026-05053-0 (HTML), the Crossref record, and the full PDF (https://link.springer.com/content/pdf/10.1007/s43621-026-05053-0_reference.pdf).

**Detailed summary, from the full PDF:**

| Aspect | What File (2026) does |
|---|---|
| Countries | **45** SSA countries, taken from the World Bank SSA classification (list in Table 10) |
| Years | Data assembled for 2000–2023. Modelling panel is **2001–2023**: 23 obs/country, **1,035 obs**, after a lag-1 is created and the first year dropped |
| Target | WDI **EG.ELC.ACCS.ZS** (access, % of population). Modelled as a level, not as deprivation or annual change |
| Features | 9 candidates: GDP pc (NY.GDP.PCAP.CD), lagged GDP pc, GDP growth (NY.GDP.MKTP.KD.ZG), urban pop % (SP.URB.TOTL.IN.ZS), pop growth (SP.POP.GROW), renewable electricity output % (EG.ELC.RNEW.ZS), inflation (NY.GDP.DEFL.KD.ZG), years since 2000, **lag-1 access**. The LR scenario model uses 6 features (drops GDP pc, lagged GDP pc and inflation after VIF checks; VIF 40.2 and 39.8) |
| Preprocessing | Linear interpolation plus forward/back-fill. 13 target values back-filled (South Sudan and Liberia 2001–2006, Guinea-Bissau 2001). South Sudan GDP carried forward after 2015 |
| Models | Linear Regression (LR), Random Forest, XGBoost, LightGBM, and a naive **persistence** baseline (in Exp. 1 only). No Ridge, AR(1)-only, country-trend, MLP or LSTM. Deep models were excluded deliberately, citing Grinsztajn et al. 2022 and the small panel size |
| Validation | Exp. 1: **leave-one-country-out** (train on 44, test on all 23 years of the held-out country). Exp. 2: **temporal split**, training on 2001–2018 for all countries and testing **only on Ethiopia 2019–2023** (5 points). One-step-ahead with observed lagged access. No multi-horizon backtest |
| Metrics | MAE, RMSE, R² (levels, in percentage points) |
| Results (Exp. 1, Table 5) | Mean/median MAE: LR 1.93/1.81; RF 2.25/2.11; XGBoost 2.51/2.33; LightGBM 2.47/2.24; **Persistence 2.22/2.24**. Mean RMSE: LR 2.76, RF 3.05, XGB 3.33, LGBM 3.29, Persistence 3.01. LR beats persistence in **33/45** countries (median MAE improvement **15.9%**). XGB and LGBM fail on Mauritius (MAE 7.15 and 10.47) |
| Results (Ethiopia) | LOO: LR MAE 2.04, R² 0.950 (persistence 2.71). Temporal split: LR MAE 1.33, RMSE 1.40, R² 0.762; XGB 1.58; LGBM 1.54; RF 2.35 (R² −0.034) |
| Significance testing | **None.** No Diebold–Mariano or bootstrap tests. Differences are reported as point MAEs only |
| SHAP | TreeSHAP on XGBoost (not on the selected LR). Lagged access mean abs. SHAP = 20.33, ">37×" any socioeconomic feature |
| Scenarios / 2030 | **Ethiopia only.** Recursive LR forecasts for 2024–2030 under Slow/BAU/Accelerated: 2030 = 67.55 / 68.88 / 69.93 % (2023 baseline 55.4 %), a gap of 30–32 pp. XGBoost gave incoherent scenario ordering |
| **Uncertainty** | **Yes, but limited.** "Empirical recursive 90% prediction intervals" are built by propagating the single-step LOO residual SD through the AR chain (β_lag = 0.987). Half-width grows from ±4.9 pp (2024) to ±12.6 pp (2030). 2030 intervals: [54.9, 80.1] (Slow), [56.3, 81.5] (BAU), [57.3, 82.5] (Accelerated). Intervals are given **for Ethiopia only**. The **coverage is not backtested**, they are not conformal, and they are not distribution-free. The author states they exclude scenario, coefficient and structural-break uncertainty |
| Population-weighted counts | None. Results are reported in % access only |
| Stated limitations (§7.3) | WDI measurement error and gap-filling. Assumed stationarity (2008–09 crisis, COVID-19 and hydropower as possible breaks). The AR specification drives both the SHAP dominance and the narrow scenario spread. SHAP explains XGB, not LR. The temporal split and scenarios cover Ethiopia only (5 test points). National aggregation hides within-country heterogeneity. Governance, conflict and climate are omitted |
| Code/data | Zenodo, concept DOI 10.5281/zenodo.20820730 (see #2) |
| Other | Cites Tracking SDG7 2025 for "approximately 565 million people lacked access in 2023". Declares the use of Claude for language and LaTeX |

> **Important for the SAFE-Africa novelty claim:** you **must not** write that File (2026) "provides no uncertainty quantification". Write instead that it provides *Gaussian-style recursive residual-propagation intervals for a single country (Ethiopia), without empirical coverage evaluation*.

### 2. Zenodo record 20820731 — VERIFIED

- **Author:** **File, Sena Gemechis** (sole creator). Title: "Explainable Machine Learning for SDG 7 Scenario Analysis: Ethiopia Electricity Access Panel Dataset and Python Scripts". Zenodo, v1, published 23 Jun 2026 (modified 7 Jul 2026). Resource type: Software. CC BY 4.0. DOI **10.5281/zenodo.20820731**.
- **Note:** The record covers 45 SSA countries, 2001–2023, 1,035 obs, with LR/RF/XGBoost/LightGBM and SHAP. It links to a paper titled "Can Ethiopia Achieve Universal Electricity Access by 2030? An Explainable Machine Learning and Scenario Analysis Framework", which looks like the working title of #1. The File (2026) paper cites the **concept DOI 10.5281/zenodo.20820730**. 20820731 is the version-specific DOI. Either one resolves.
- **Checked:** https://zenodo.org/records/20820731

### 3. Scientific Reports s41598-026-62680-3 — CORRECTED (title)

- **Correct metadata:** Tewodros Gera Workineh, Getachew Biru Worku, Tassew Tadiwos Zewdie (2026). "A geospatial machine-learning framework for regional electrification estimation mapping and trend analysis using demographic and infrastructure features." *Scientific Reports* 16, 33066. Published online 20 Jul 2026. DOI 10.1038/s41598-026-62680-3.
- **Discrepancy:** The listed title ("...for regional electricity access estimation") is wrong. Use the full title above.
- **Content (abstract):** Amhara region, Ethiopia. VIIRS-DNB night lights, population density, and distance to grid and roads. RF beats SVM and DT (86.8% accuracy, Kappa 71.3%). Regional electrification estimated for 2018–2024, reaching 41% by 2024. This is sub-national estimation, not national forecasting.
- **Checked:** Crossref API record, plus the nature.com article page metadata and abstract (fetched with curl).

### 4. Scientific Reports s41598-026-45123-x — VERIFIED

- **Authors:** May Haggag, Karim Abdelhady, Minas Guirguis, Maram Saudy, Wael El Dakhakhni (2026). "Machine learning long-term electricity demand forecasting system for strategic energy investments." *Scientific Reports* 16, 12471. Published 15 Apr 2026. DOI 10.1038/s41598-026-45123-x.
- **Content:** Egypt, 2000–2023, electricity **demand** (not access), deep learning with SHAP. Mean R² = 0.83, RMSE 4.1% of the mean.
- **Checked:** Crossref and the nature.com page metadata.

### 5. Demirci et al. (2026), Energy Reports — VERIFIED

- Alpaslan Demirci, Idriss Dagal, Musa Terkes, Umit Cali. "Towards reliable solar power forecasting in Sub-Saharan Africa: An explainable hybrid AI approach for Chad." *Energy Reports* **15**, 108997 (issue date June 2026; the article is available online from Dec 2025). DOI 10.1016/j.egyr.2025.108997.
- **Note:** The DOI carries "2025" because the article went online in Dec 2025. Citing it as 2026, vol. 15, is correct.
- **Checked:** Crossref API record.

### 6. Dhorne, Nicolas, Arderne, Besnard (2021), Live Wire 2021/113 — VERIFIED

- Milien Dhorne, Claire Nicolas, Christopher Arderne, Juliette Besnard (2021). "Tracking Advances in Access to Electricity Using Satellite-Based Data and Machine Learning to Complement Surveys." *Live Wire* 2021/113. World Bank, Washington, DC. Handle http://hdl.handle.net/10986/35473 (OKR id seen as "okr-10986-35473" in catalogue mirrors). CC BY 3.0 IGO (per catalogue).
- **Content (PDF read):** 450 m bottom-up ML model of access. Error is about 14% at local and country levels. Contains a useful description of the Global Electrification Database ("for missing years, it derives estimates from ... a multilevel, nonparametric model used to extrapolate data").
- **Checked:** World Bank PDF https://documents1.worldbank.org/curated/en/178851618463838983/pdf/Tracking-Advances-in-Access-to-Electricity-Using-Satellite-Based-Data-and-Machine-Learning-to-Complement-Surveys.pdf (the header shows "2021/113") and EconPapers RePEc:wbk:wboper:35473.

### 7. Edeme, Kueppers, Lee, Wetzel (2024), IEA commentary — VERIFIED

- Darlain Edeme, Martin Kueppers, Stephen J. Lee, Daniel Wetzel. "Africa's electricity access planners turn to geospatial mapping." IEA Commentary, **26 March 2024**, IEA, Paris. CC BY 4.0. https://www.iea.org/commentaries/africas-electricity-access-planners-turn-to-geospatial-mapping
- **Note:** The IEA's own "cite" box gives the author as "IEA (2024)". Either form is acceptable.

### 8. Elkamel et al. (2020), Energies — VERIFIED

- Marwen Elkamel, Lily Schleider, Eduardo L. Pasiliao, Ali Diabat, Qipeng P. Zheng (2020). "Long-Term Electricity Demand Prediction via Socioeconomic Factors—A Machine Learning Approach with Florida as a Case Study." *Energies* 13(15), 3996. DOI 10.3390/en13153996.
- **Checked:** Crossref.

### 9. Falchetta et al. (2019), Scientific Data — CORRECTED (article number)

- Giacomo Falchetta, Shonali Pachauri, Simon Parkinson, Edward Byers (2019). "A high-resolution gridded dataset to assess electrification in sub-Saharan Africa." *Scientific Data* 6, **110**. Published 3 Jul 2019. DOI 10.1038/s41597-019-0122-6.
- **Discrepancy:** The article number is **110**, not "190006". Change it.
- **Checked:** Crossref (search and DOI record).

### 10. IBM & UNDP case study — VERIFIED (web page)

- IBM. "Accelerating universal access to sustainable energy with AI-powered development analytics" (UNDP case study). No date on the page. The footer reads "© Copyright IBM Corporation April 2026". https://www.ibm.com/case-studies/undp
- **Content relevant to novelty:** UNDP and IBM built (i) a Clean Energy Equity Index covering 53 African countries and (ii) an **"Electricity Access Forecasting model" that projects electricity access through 2030 at 1 km resolution for 102 countries**, using geospatial, demographic, infrastructure and land-use data. **This is a direct prior "forecast electricity access to 2030" effort, so it must be acknowledged.** The page gives no evaluation metrics and no uncertainty information. Cite it as a web page with an access date.

### 11. Min, Gaba, Sarr, Agalassou — CORRECTED (year resolved: **2013**)

- Brian Min, Kwawu Mensan Gaba, Ousmane Fall Sarr, Alassane Agalassou (2013). "Detection of rural electrification in Africa using DMSP-OLS night lights imagery." *International Journal of Remote Sensing* 34(22), 8118–8141. DOI 10.1080/01431161.2013.833358. Published online 17 Sep 2013; print issue 20 Nov 2013.
- **Discrepancy:** The correct year is 2013, not 2017.
- **Checked:** Crossref.

### 12. Oladipo & Akuru (2026), Int J Energy Research — VERIFIED (full title supplied)

- Stephen O. Oladipo, Udochukwu B. Akuru (2026). "A Multi-Model Electricity Consumption Forecasting Framework for a Middle-Income Household: Integrating Seasonal Decomposition, Explainability and Uncertainty Quantification." *International Journal of Energy Research* **2026**(1), **1494226**. Published online 3 Aug 2026. DOI 10.1155/er/1494226.
- **Checked:** Crossref.

### 13. State, Salat, Rubrichi, Smoreda — CORRECTED (published version exists)

- **Published version:** Laura State, Hadrien Salat, Stefania Rubrichi, Zbigniew Smoreda (2023). "Explainability in Practice: Estimating Electrification Rates from Mobile Phone Data in Senegal." In *Explainable Artificial Intelligence* (World Conference on Explainable Artificial Intelligence, xAI 2023), **Communications in Computer and Information Science, vol. 1902**, pp. **110–125**. Springer, Cham. DOI **10.1007/978-3-031-44067-0_6**. First online 21 Oct 2023.
- **Also:** arXiv:2211.06277 (v1 Nov 2022; v2 Jun 2023, with the comment "The 1st World Conference on eXplainable Artificial Intelligence (xAI 2023)"). An earlier version appeared at the NeurIPS 2022 TSRML workshop (search result only, not opened).
- **Action:** Cite the Springer version instead of the arXiv version. The volume editors were not verified, so leave them out.
- **Checked:** arXiv abstract page, Crossref, and Springer chapter page metadata (citation_* tags, which show "Communications in Computer and Information Science, vol 1902").

### 14. United Nations (2015) A/RES/70/1 — VERIFIED

- United Nations General Assembly (2015). "Transforming our world: the 2030 Agenda for Sustainable Development." Resolution A/RES/70/1, adopted 25 Sep 2015, without a vote, at the 4th plenary meeting. https://documents.un.org/doc/undoc/gen/n15/291/89/pdf/n1529189.pdf ; UN Digital Library record https://digitallibrary.un.org/record/3923923
- **Checked:** search results for the UN Digital Library record and the documents.un.org PDF link. The resolution text itself was not re-read.

### 15. World Bank OKR, "A machine-learning approach to estimating electricity access rates using satellite imagery and other geospatial data" — NOT FOUND

- No OKR item with this exact title was found in two searches (standard and extended). The description matches the content of **#6 (Dhorne et al. 2021, hdl 10986/35473)**: an ML model of electricity access using satellite imagery and other geospatial data, at 450 m, with about 14% error. This is probably a paraphrased or duplicate entry. **Recommendation:** delete #15 and cite #6. If the authors have a real OKR link for #15, re-check it before submission.

### 16. World Bank SDG Atlas, Goal 7 — VERIFIED (web page; no year or authors on page)

- World Bank. "Atlas of Sustainable Development Goals: Goal 7 — Affordable & clean energy" (story: "Access to universal and sustainable electricity: Meeting the challenge"). https://datatopics.worldbank.org/sdgatlas/goal-7-affordable-and-clean-energy/ . No edition year or authors are shown. The page cites Tracking SDG7 2023 and 2021 data. Cite it as World Bank (n.d.) with an access date. (Atlas editions 2017 and 2018 exist as archived pages; the current one is the 2023 Atlas according to search snippets, which could not be verified on the page.)
- **Page figures:** SSA access rose from 26% (2000) to 51% (2021). Rural access is 30% vs urban 81% (2021). About 478 M rural residents lack access.

### 17. Zhao & Wang (2025), Analytics — CORRECTED

- **Amelia Zhao**, Peng Wang (2025). "Predictive Framework for Regional Patent Output Using Digital Economic Indicators: A Stacked Machine Learning and Geospatial Ensemble to Address R&D Disparities." *Analytics* (MDPI) **4**(3), **18**. Published 8 Jul 2025. DOI **10.3390/analytics4030018**.
- **Discrepancy:** Add the issue (3), the full subtitle and the DOI. The first author's given name is Amelia on the MDPI page; the preprint shows "Yuexin Zhao". Use the published record. Relevance to SAFE-Africa is weak (Chinese regional patents), so consider dropping it.
- **Checked:** https://www.mdpi.com/2813-2203/4/3/18

---

## TASK B — Additional verified references

### B1. SDG 7 status and headline numbers

| Ref | Verified facts | Source opened |
|---|---|---|
| **IEA, IRENA, UNSD, World Bank, WHO (2026). *Tracking SDG7: The Energy Progress Report 2026*.** Published 24 Jun 2026. CC BY-NC 3.0 IGO. IEA cite form: "IEA (2026), Tracking SDG7: The Energy Progress Report, 2026, IEA, Paris" | **655 million** people globally without electricity. Global access rate stagnant at **92% in 2024**. SSA: "over 560 million" without electricity. SSA rural deficit grew from 376 M (2010) to 447 M (2024). Universal access by 2030 "will now require the pace of progress to triple to 1.3 per cent a year" | https://www.iea.org/reports/tracking-sdg7-the-energy-progress-report-2026 ; IEA press release 24 Jun 2026 https://www.iea.org/news/655-million-people-still-living-without-electricity-underscore-urgent-need-to-deliver-on-universal-energy-access-target |
| **UN DESA Statistics Division (2026). *The Sustainable Development Goals Extended Report 2026 — Goal 7*** (custodian storyline, inputs as of 30 Apr 2026) | "In 2024, the global access rate remained at 92 percent, leaving **655 million** people without electricity". SSA is "accounting for **563 million—or 86 percent**—of people without electricity worldwide". Nigeria, DR Congo and Ethiopia make up nearly one third of the global total. Rural access is 85% vs urban 98% globally | https://unstats.un.org/sdgs/report/2026/extended-report/Extended-Report-2026_Goal-7.pdf (PDF read) |
| **Tracking SDG7 2025** (World Bank press release, 25 Jun 2025) | "over **666 million** people remain without access" (2023). "Eighty-five percent of the global population without electricity access reside in" SSA | https://www.worldbank.org/en/news/press-release/2025/06/25/energy-access-has-improved-yet-international-financial-support-still-needed-to-boost-progress-and-address-disparities |
| **SEforALL (2026). *Tracking SDG7: The Energy Progress Report 2026 — Deep Dive Perspective*** (July 2026; SEforALL analysis, not the custodian report) | Time series of people without access (M): 2010 1,141 … 2023 666, **2024 655**. "Roughly 644 million are projected to remain without access in 2030 (~92% in Africa)". Current trend and IEA scenario put the 2030 total at 644–645 M. Africa reaches about 592 M unelectrified by 2030 on current trends (linear extrapolation) | https://www.seforall.org/system/files/2026-07/SEforALL%20Tracking%20SDG7%20-%20The%20Energy%20Progress%20Report%202026_22Jul2026.pdf (PDF read) |
| **IEA (2022). *Africa Energy Outlook 2022*.** World Energy Outlook Special Report, published 20 Jun 2022, CC BY 4.0 | The landing page has no numeric access figures. **Cite only for scenario framing.** Numbers were not verified | https://www.iea.org/reports/africa-energy-outlook-2022 |

The official full custodian PDF on trackingsdg7.esmap.org returned HTTP 403, so the 563 M / 86% figure is cited from the UN Extended Report 2026 (custodian storyline). That source is safe to cite.

### B2. Data quality of the target (WDI EG.ELC.ACCS.ZS / Global Electrification Database)

- **World Bank, SDG indicator metadata 7.1.1** (https://worldbank.github.io/sdg-metadata/phase-2/metadata/en/7-1-1). Data come from "household surveys and censuses". A "multilevel nonparametric modelling approach—developed by the World Health Organization to estimate clean fuel usage" is adapted. "The model is applied for all countries with at least one data point". Missing points are filled "using a model with region, country and time variables". Modelled values are flagged "Estimate". Supports the reviewer-risk point that many target values are **model-smoothed, not observed**.
- **Dhorne et al. (2021)** (#6) also describes the GED gap-filling model.
- **Could not verify:** a public document quantifying revisions of the GED/WDI series between vintages. The trackingsdg7.esmap.org methodology page returned 403.

### B3. Conformal prediction

| Key | Metadata (verified) | Checked |
|---|---|---|
| vovk2005algorithmic | Vladimir Vovk, Alexander Gammerman, Glenn Shafer. *Algorithmic Learning in a Random World*. Springer, 2005. DOI 10.1007/b106715 (2nd ed. Springer Cham 2022, DOI 10.1007/978-3-031-06649-8). The source for Mondrian conformal prediction | Crossref (the 2005 record lacks author fields; authors confirmed on the 2022 record) |
| lei2018distribution | Jing Lei, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani, Larry Wasserman. "Distribution-Free Predictive Inference for Regression." *JASA* 113(523):1094–1111, 2018. DOI 10.1080/01621459.2017.1307116 | Crossref |
| angelopoulos2023gentle | Anastasios N. Angelopoulos, Stephen Bates. "Conformal Prediction: A Gentle Introduction." *Foundations and Trends in Machine Learning* 16(4):494–591, 2023. DOI 10.1561/2200000101 | Crossref |
| gibbs2021adaptive | Isaac Gibbs, Emmanuel Candès. "Adaptive Conformal Inference Under Distribution Shift." *NeurIPS 34* (2021), pp. 1660–1672 | proceedings.neurips.cc |
| barber2023conformal | Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas, Ryan J. Tibshirani. "Conformal prediction beyond exchangeability." *Annals of Statistics* 51(2):816–845, 2023. DOI 10.1214/23-AOS2276 | Crossref |
| xu2021conformal | Chen Xu, Yao Xie. "Conformal prediction interval for dynamic time-series." *ICML 2021*, PMLR 139:11559–11569 (EnbPI) | proceedings.mlr.press |
| xu2023conformal | Chen Xu, Yao Xie. "Conformal Prediction for Time Series." *IEEE TPAMI* 45(10):11575–11587, 2023. DOI 10.1109/TPAMI.2023.3272339 | Crossref |
| stankeviciute2021conformal | Kamilė Stankevičiūtė, Ahmed M. Alaa, Mihaela van der Schaar. "Conformal Time-series Forecasting." *NeurIPS 34* (2021), pp. 6216–6228 | proceedings.neurips.cc |

SPCI (Xu & Xie, ICML 2023) was not checked.

### B4. Forecast evaluation and inference

| Key | Metadata (verified via Crossref) |
|---|---|
| diebold1995comparing | Francis X. Diebold, Roberto S. Mariano. "Comparing Predictive Accuracy." *J. Business & Economic Statistics* 13(3):253–263, 1995. DOI 10.1080/07350015.1995.10524599 |
| harvey1997testing | David Harvey, Stephen Leybourne, Paul Newbold. "Testing the equality of prediction mean squared errors." *Int. J. Forecasting* 13(2):281–291, 1997. DOI 10.1016/S0169-2070(96)00719-4 |
| hyndman2006another | Rob J. Hyndman, Anne B. Koehler. "Another look at measures of forecast accuracy." *IJF* 22(4):679–688, 2006. DOI 10.1016/j.ijforecast.2006.03.001 (MASE) |
| makridakis2020m4 | Spyros Makridakis, Evangelos Spiliotis, Vassilios Assimakopoulos. "The M4 Competition: 100,000 time series and 61 forecasting methods." *IJF* 36(1):54–74, 2020. DOI 10.1016/j.ijforecast.2019.04.014 (also cited by File 2026) |
| makridakis2022m5 | Same authors. "M5 accuracy competition: Results, findings, and conclusions." *IJF* 38(4):1346–1364, 2022. DOI 10.1016/j.ijforecast.2021.11.013 |
| gneiting2007strictly | Tilmann Gneiting, Adrian E. Raftery. "Strictly Proper Scoring Rules, Prediction, and Estimation." *JASA* 102(477):359–378, 2007. DOI 10.1198/016214506000001437 (the standard reference for the interval score; the section number was not re-checked) |
| cameron2008bootstrap | A. Colin Cameron, Jonah B. Gelbach, Douglas L. Miller. "Bootstrap-Based Improvements for Inference with Clustered Errors." *Review of Economics and Statistics* 90(3):414–427, 2008. DOI 10.1162/rest.90.3.414 |

Note: the 2018 M4 short paper ("The M4 Competition: Results, findings, conclusion and way forward", IJF 34(4)) was **not** checked. Use the 2020 paper.

### B5. Models and explainability

| Key | Metadata (verified) |
|---|---|
| lundberg2017unified | Scott M. Lundberg, Su-In Lee. "A Unified Approach to Interpreting Model Predictions." *NeurIPS 30* (2017). Page numbers not shown on the proceedings page, so they are omitted |
| lundberg2020local | Scott M. Lundberg, Gabriel Erion, Hugh Chen, Alex DeGrave, Jordan M. Prutkin, Bala Nair, Ronit Katz, Jonathan Himmelfarb, Nisha Bansal, Su-In Lee. "From local explanations to global understanding with explainable AI for trees." *Nature Machine Intelligence* 2(1):56–67, 2020. DOI 10.1038/s42256-019-0138-9 |
| chen2016xgboost | Tianqi Chen, Carlos Guestrin. "XGBoost: A Scalable Tree Boosting System." *KDD '16*, pp. 785–794, 2016. DOI 10.1145/2939672.2939785 |
| ke2017lightgbm | Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu. "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *NeurIPS 30* (2017). Pages not shown, so omitted |
| hochreiter1997long | Sepp Hochreiter, Jürgen Schmidhuber. "Long Short-Term Memory." *Neural Computation* 9(8):1735–1780, 1997. DOI 10.1162/neco.1997.9.8.1735 |
| hoerl1970ridge | Arthur E. Hoerl, Robert W. Kennard. "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics* 12(1):55–67, 1970. DOI 10.1080/00401706.1970.10488634 |

### B6. Novelty search: ML forecasting of access rates and conformal methods for SDG indicators

Searches run: "machine learning forecasting national electricity access rate Africa 2030" (extended), "electricity access forecasting machine learning WDI 2030" (extended), and "conformal prediction intervals SDG indicators" (extended).

- **File (2026)** is the only peer-reviewed 2023–2026 paper found that does **national-level ML forecasting of access rates for an SSA panel**.
- **IBM & UNDP (2026 case study, #10):** an electricity access forecasting model to 2030 at 1 km for 102 countries. It is not peer reviewed, and no metrics or intervals are published.
- **Hasan, Shilpa, Sohag, Hassan, Siddikee (2025).** "Analyzing Global Energy Patterns: Clustering Countries and Predicting Trends Toward Achieving Sustainable Development Goals." In *Machine Learning Technologies on Energy Economics and Finance* (eds. M. Z. Abedin, W. Yong; *International Series in Operations Research & Management Science*), Springer Cham, pp. 1–23. DOI 10.1007/978-3-031-94862-6_1. Per the abstract (search snippet; full text not opened), it uses supervised ML to forecast **access to electricity** (and energy intensity, clean cooking) **to 2030 across countries**. This is a global prior work and should be acknowledged. Its method details were not verified.
- **Xing et al. (2025).** "Country-specific progress toward the Sustainable Development Goals: Past, present, and prospects." *PNAS* 122(52), e2524299122. DOI 10.1073/pnas.2524299122 (Crossref verified; 19 authors, first Qiang Xing, last Chaoyang Wu). It forecasts country-level SDG indicators to 2030 (per search summary; text not opened). Whether it uses conformal methods was **not verified**, and the search summary suggests it does not.
- **Alova, Trotter, Money (2021).** "A machine-learning approach to predicting Africa's electricity mix based on planned power plants and their chances of success." *Nature Energy* 6(2):158–166. DOI 10.1038/s41560-020-00755-9. This covers ML for the African power sector's 2030 generation mix, not access.
- **Conformal methods for SDG or development indicators:** **no peer-reviewed paper found** that applies conformal prediction to SDG 7 or other SDG indicator forecasts across countries. Conformal intervals appear for country-level macro series (CPI, exchange rates; arXiv only, not opened). This supports a *cautious* claim along the lines of "to our knowledge, the first conformal-interval benchmark for national electricity-access forecasting". Phrase it as "to our knowledge"; it is not a proof of absence.

---

## TASK C — Positioning paragraph (about 200 words)

> File (2026) recently showed, on a 45-country WDI panel for 2001–2023, that once lagged access is included a linear model edges out tree ensembles (leave-one-country-out MAE 1.93 vs. 2.22 pp for persistence, better than persistence in 33 of 45 countries), and projected Ethiopia's 2030 access under three scenarios. Its uncertainty treatment, however, consists of Gaussian-style 90% intervals propagated from one-step residuals for a single country, without checking empirical coverage, and model differences are reported without significance tests. SAFE-Africa complements that study as an uncertainty-aware benchmark. We (i) extend the panel to 48 economies and 2000–2024 and add persistence, country-trend, pooled AR(1), Ridge, MLP and LSTM baselines; (ii) score models on annual *changes* as well as levels, because level metrics are dominated by persistence; (iii) test pairwise differences with a country-block bootstrap; (iv) attach split, rolling, Mondrian and adaptive conformal intervals (Vovk et al., 2005; Gibbs & Candès, 2021) and backtest their coverage at multiple horizons before using them for 2030; and (v) convert rates into population-weighted counts of people without electricity. In 2024 that number was 563 million, or 86% of the global deficit (UN, 2026). Geospatial and industry efforts (Falchetta et al., 2019; IBM & UNDP) map or project access sub-nationally but do not publish calibrated national intervals.

**Three risks a reviewer may raise**

1. **Validity of conformal guarantees on a short, non-exchangeable panel.** There are 48 countries × 25 years, strong serial dependence, and structural breaks (COVID-19, conflict). Calibration sets per horizon or Mondrian group are small, and the guarantees for exchangeable data do not strictly hold (Barber et al., 2023). Coverage claims should be stated as *empirical backtested* coverage, with the number of calibration points per group reported.
2. **The target is partly model-generated.** Missing WDI/GED years are filled by a WHO-derived multilevel model (SDG 7.1.1 metadata). Smooth interpolated values inflate the performance of persistence and trend models and can make "forecasting" partly a reconstruction of the World Bank's own model. The paper should discuss this, ideally scoring separately on survey-anchored years, and report the data vintage.
3. **Incremental novelty and practical significance.** File (2026), Hasan et al. (2025) and the IBM/UNDP tool already forecast access to 2030. Reviewers may see the work as a methods add-on to an established, very persistent target where ML gains over AR(1) are small. In addition, the population-weighted projections do not include population-forecast uncertainty, and LSTM/MLP on about 25 annual points per country may be seen as straw men. The paper needs to show that the intervals change a decision-relevant conclusion, for example the probability that each country reaches 100% by 2030.

---

## BibTeX (VERIFIED / CORRECTED references only)

```bibtex
@article{file2026interpretable,
  author  = {File, Sena Gemechis},
  title   = {An interpretable machine learning framework for {SDG} 7 electricity access forecasting and policy scenario analysis in sub-{S}aharan {A}frica},
  journal = {Discover Sustainability},
  year    = {2026},
  doi     = {10.1007/s43621-026-05053-0},
  note    = {Article in press; published online 18 October 2026}
}

@misc{file2026zenodo,
  author       = {File, Sena Gemechis},
  title        = {Explainable Machine Learning for {SDG} 7 Scenario Analysis: {E}thiopia Electricity Access Panel Dataset and {P}ython Scripts},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.20820731},
  howpublished = {\url{https://zenodo.org/records/20820731}}
}

@article{workineh2026geospatial,
  author  = {Workineh, Tewodros Gera and Worku, Getachew Biru and Zewdie, Tassew Tadiwos},
  title   = {A geospatial machine-learning framework for regional electrification estimation mapping and trend analysis using demographic and infrastructure features},
  journal = {Scientific Reports},
  volume  = {16},
  pages   = {33066},
  year    = {2026},
  doi     = {10.1038/s41598-026-62680-3}
}

@article{haggag2026machine,
  author  = {Haggag, May and Abdelhady, Karim and Guirguis, Minas and Saudy, Maram and El Dakhakhni, Wael},
  title   = {Machine learning long-term electricity demand forecasting system for strategic energy investments},
  journal = {Scientific Reports},
  volume  = {16},
  pages   = {12471},
  year    = {2026},
  doi     = {10.1038/s41598-026-45123-x}
}

@article{demirci2026towards,
  author  = {Demirci, Alpaslan and Dagal, Idriss and Terkes, Musa and Cali, Umit},
  title   = {Towards reliable solar power forecasting in {S}ub-{S}aharan {A}frica: An explainable hybrid {AI} approach for {C}had},
  journal = {Energy Reports},
  volume  = {15},
  pages   = {108997},
  year    = {2026},
  doi     = {10.1016/j.egyr.2025.108997}
}

@techreport{dhorne2021tracking,
  author      = {Dhorne, Milien and Nicolas, Claire and Arderne, Christopher and Besnard, Juliette},
  title       = {Tracking Advances in Access to Electricity Using Satellite-Based Data and Machine Learning to Complement Surveys},
  institution = {World Bank},
  address     = {Washington, DC},
  type        = {Live Wire},
  number      = {2021/113},
  year        = {2021},
  url         = {http://hdl.handle.net/10986/35473}
}

@misc{edeme2024africa,
  author       = {Edeme, Darlain and Kueppers, Martin and Lee, Stephen J. and Wetzel, Daniel},
  title        = {Africa's electricity access planners turn to geospatial mapping},
  howpublished = {IEA Commentary, International Energy Agency, Paris},
  year         = {2024},
  month        = mar,
  note         = {26 March 2024},
  url          = {https://www.iea.org/commentaries/africas-electricity-access-planners-turn-to-geospatial-mapping}
}

@article{elkamel2020long,
  author  = {Elkamel, Marwen and Schleider, Lily and Pasiliao, Eduardo L. and Diabat, Ali and Zheng, Qipeng P.},
  title   = {Long-Term Electricity Demand Prediction via Socioeconomic Factors---A Machine Learning Approach with {F}lorida as a Case Study},
  journal = {Energies},
  volume  = {13},
  number  = {15},
  pages   = {3996},
  year    = {2020},
  doi     = {10.3390/en13153996}
}

@article{falchetta2019high,
  author  = {Falchetta, Giacomo and Pachauri, Shonali and Parkinson, Simon and Byers, Edward},
  title   = {A high-resolution gridded dataset to assess electrification in sub-{S}aharan {A}frica},
  journal = {Scientific Data},
  volume  = {6},
  pages   = {110},
  year    = {2019},
  doi     = {10.1038/s41597-019-0122-6}
}

@misc{ibm2026undp,
  author       = {{IBM}},
  title        = {Accelerating universal access to sustainable energy with {AI}-powered development analytics ({UNDP} case study)},
  year         = {2026},
  howpublished = {\url{https://www.ibm.com/case-studies/undp}},
  note         = {Accessed 14 December 2026}
}

@article{min2013detection,
  author  = {Min, Brian and Gaba, Kwawu Mensan and Sarr, Ousmane Fall and Agalassou, Alassane},
  title   = {Detection of rural electrification in {A}frica using {DMSP-OLS} night lights imagery},
  journal = {International Journal of Remote Sensing},
  volume  = {34},
  number  = {22},
  pages   = {8118--8141},
  year    = {2013},
  doi     = {10.1080/01431161.2013.833358}
}

@article{oladipo2026multi,
  author  = {Oladipo, Stephen O. and Akuru, Udochukwu B.},
  title   = {A Multi-Model Electricity Consumption Forecasting Framework for a Middle-Income Household: Integrating Seasonal Decomposition, Explainability and Uncertainty Quantification},
  journal = {International Journal of Energy Research},
  volume  = {2026},
  number  = {1},
  pages   = {1494226},
  year    = {2026},
  doi     = {10.1155/er/1494226}
}

@inproceedings{state2023explainability,
  author    = {State, Laura and Salat, Hadrien and Rubrichi, Stefania and Smoreda, Zbigniew},
  title     = {Explainability in Practice: Estimating Electrification Rates from Mobile Phone Data in {S}enegal},
  booktitle = {Explainable Artificial Intelligence (xAI 2023)},
  series    = {Communications in Computer and Information Science},
  volume    = {1902},
  pages     = {110--125},
  publisher = {Springer, Cham},
  year      = {2023},
  doi       = {10.1007/978-3-031-44067-0_6}
}

@misc{un2015transforming,
  author       = {{United Nations General Assembly}},
  title        = {Transforming our world: the 2030 Agenda for Sustainable Development},
  howpublished = {Resolution A/RES/70/1, adopted 25 September 2015},
  year         = {2015},
  url          = {https://digitallibrary.un.org/record/3923923}
}

@misc{worldbank_sdgatlas_goal7,
  author       = {{World Bank}},
  title        = {Atlas of Sustainable Development Goals: Goal 7 --- Affordable and clean energy},
  howpublished = {\url{https://datatopics.worldbank.org/sdgatlas/goal-7-affordable-and-clean-energy/}},
  note         = {Accessed 14 December 2026}
}

@article{zhao2025predictive,
  author  = {Zhao, Amelia and Wang, Peng},
  title   = {Predictive Framework for Regional Patent Output Using Digital Economic Indicators: A Stacked Machine Learning and Geospatial Ensemble to Address {R\&D} Disparities},
  journal = {Analytics},
  volume  = {4},
  number  = {3},
  pages   = {18},
  year    = {2025},
  doi     = {10.3390/analytics4030018}
}

@techreport{trackingsdg7_2026,
  author      = {{IEA} and {IRENA} and {UNSD} and {World Bank} and {WHO}},
  title       = {Tracking {SDG} 7: The Energy Progress Report 2026},
  institution = {International Energy Agency; International Renewable Energy Agency; UN Statistics Division; World Bank; World Health Organization},
  year        = {2026},
  url         = {https://www.iea.org/reports/tracking-sdg7-the-energy-progress-report-2026},
  note        = {Licence: CC BY-NC 3.0 IGO}
}

@techreport{trackingsdg7_2025,
  author      = {{IEA} and {IRENA} and {UNSD} and {World Bank} and {WHO}},
  title       = {Tracking {SDG} 7: The Energy Progress Report 2025},
  institution = {World Bank},
  address     = {Washington, DC},
  year        = {2025},
  url         = {https://www.iea.org/reports/tracking-sdg7-the-energy-progress-report-2025}
}

@misc{un2026extended_goal7,
  author       = {{United Nations Statistics Division}},
  title        = {The Sustainable Development Goals Extended Report 2026: Goal 7},
  year         = {2026},
  howpublished = {\url{https://unstats.un.org/sdgs/report/2026/extended-report/Extended-Report-2026_Goal-7.pdf}}
}

@misc{seforall2026deepdive,
  author       = {{Sustainable Energy for All}},
  title        = {Tracking {SDG7}: The Energy Progress Report 2026 --- Deep Dive Perspective},
  year         = {2026},
  howpublished = {\url{https://www.seforall.org/system/files/2026-07/SEforALL\%20Tracking\%20SDG7\%20-\%20The\%20Energy\%20Progress\%20Report\%202026_22Jul2026.pdf}}
}

@techreport{iea2022africa,
  author      = {{IEA}},
  title       = {Africa Energy Outlook 2022},
  institution = {International Energy Agency},
  address     = {Paris},
  year        = {2022},
  url         = {https://www.iea.org/reports/africa-energy-outlook-2022}
}

@misc{worldbank_sdg711_metadata,
  author       = {{World Bank}},
  title        = {{SDG} Indicator Metadata 7.1.1: Proportion of population with access to electricity},
  howpublished = {\url{https://worldbank.github.io/sdg-metadata/phase-2/metadata/en/7-1-1}},
  note         = {Accessed 14 December 2026}
}

@book{vovk2005algorithmic,
  author    = {Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},
  title     = {Algorithmic Learning in a Random World},
  publisher = {Springer},
  address   = {New York},
  year      = {2005},
  doi       = {10.1007/b106715}
}

@article{lei2018distribution,
  author  = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title   = {Distribution-Free Predictive Inference for Regression},
  journal = {Journal of the American Statistical Association},
  volume  = {113},
  number  = {523},
  pages   = {1094--1111},
  year    = {2018},
  doi     = {10.1080/01621459.2017.1307116}
}

@article{angelopoulos2023gentle,
  author  = {Angelopoulos, Anastasios N. and Bates, Stephen},
  title   = {Conformal Prediction: A Gentle Introduction},
  journal = {Foundations and Trends in Machine Learning},
  volume  = {16},
  number  = {4},
  pages   = {494--591},
  year    = {2023},
  doi     = {10.1561/2200000101}
}

@inproceedings{gibbs2021adaptive,
  author    = {Gibbs, Isaac and Cand{\`e}s, Emmanuel},
  title     = {Adaptive Conformal Inference Under Distribution Shift},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {1660--1672},
  year      = {2021}
}

@article{barber2023conformal,
  author  = {Barber, Rina Foygel and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya and Tibshirani, Ryan J.},
  title   = {Conformal prediction beyond exchangeability},
  journal = {The Annals of Statistics},
  volume  = {51},
  number  = {2},
  pages   = {816--845},
  year    = {2023},
  doi     = {10.1214/23-AOS2276}
}

@inproceedings{xu2021conformal,
  author    = {Xu, Chen and Xie, Yao},
  title     = {Conformal prediction interval for dynamic time-series},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {139},
  pages     = {11559--11569},
  year      = {2021}
}

@article{xu2023conformal,
  author  = {Xu, Chen and Xie, Yao},
  title   = {Conformal Prediction for Time Series},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {45},
  number  = {10},
  pages   = {11575--11587},
  year    = {2023},
  doi     = {10.1109/TPAMI.2023.3272339}
}

@inproceedings{stankeviciute2021conformal,
  author    = {Stankevi{\v{c}}i{\=u}t{\.e}, Kamil{\.e} and Alaa, Ahmed M. and van der Schaar, Mihaela},
  title     = {Conformal Time-series Forecasting},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {6216--6228},
  year      = {2021}
}

@article{diebold1995comparing,
  author  = {Diebold, Francis X. and Mariano, Roberto S.},
  title   = {Comparing Predictive Accuracy},
  journal = {Journal of Business \& Economic Statistics},
  volume  = {13},
  number  = {3},
  pages   = {253--263},
  year    = {1995},
  doi     = {10.1080/07350015.1995.10524599}
}

@article{harvey1997testing,
  author  = {Harvey, David and Leybourne, Stephen and Newbold, Paul},
  title   = {Testing the equality of prediction mean squared errors},
  journal = {International Journal of Forecasting},
  volume  = {13},
  number  = {2},
  pages   = {281--291},
  year    = {1997},
  doi     = {10.1016/S0169-2070(96)00719-4}
}

@article{hyndman2006another,
  author  = {Hyndman, Rob J. and Koehler, Anne B.},
  title   = {Another look at measures of forecast accuracy},
  journal = {International Journal of Forecasting},
  volume  = {22},
  number  = {4},
  pages   = {679--688},
  year    = {2006},
  doi     = {10.1016/j.ijforecast.2006.03.001}
}

@article{makridakis2020m4,
  author  = {Makridakis, Spyros and Spiliotis, Evangelos and Assimakopoulos, Vassilios},
  title   = {The {M4} Competition: 100,000 time series and 61 forecasting methods},
  journal = {International Journal of Forecasting},
  volume  = {36},
  number  = {1},
  pages   = {54--74},
  year    = {2020},
  doi     = {10.1016/j.ijforecast.2019.04.014}
}

@article{makridakis2022m5,
  author  = {Makridakis, Spyros and Spiliotis, Evangelos and Assimakopoulos, Vassilios},
  title   = {{M5} accuracy competition: Results, findings, and conclusions},
  journal = {International Journal of Forecasting},
  volume  = {38},
  number  = {4},
  pages   = {1346--1364},
  year    = {2022},
  doi     = {10.1016/j.ijforecast.2021.11.013}
}

@article{gneiting2007strictly,
  author  = {Gneiting, Tilmann and Raftery, Adrian E.},
  title   = {Strictly Proper Scoring Rules, Prediction, and Estimation},
  journal = {Journal of the American Statistical Association},
  volume  = {102},
  number  = {477},
  pages   = {359--378},
  year    = {2007},
  doi     = {10.1198/016214506000001437}
}

@article{cameron2008bootstrap,
  author  = {Cameron, A. Colin and Gelbach, Jonah B. and Miller, Douglas L.},
  title   = {Bootstrap-Based Improvements for Inference with Clustered Errors},
  journal = {The Review of Economics and Statistics},
  volume  = {90},
  number  = {3},
  pages   = {414--427},
  year    = {2008},
  doi     = {10.1162/rest.90.3.414}
}

@inproceedings{lundberg2017unified,
  author    = {Lundberg, Scott M. and Lee, Su-In},
  title     = {A Unified Approach to Interpreting Model Predictions},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}

@article{lundberg2020local,
  author  = {Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},
  title   = {From local explanations to global understanding with explainable {AI} for trees},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {1},
  pages   = {56--67},
  year    = {2020},
  doi     = {10.1038/s42256-019-0138-9}
}

@inproceedings{chen2016xgboost,
  author    = {Chen, Tianqi and Guestrin, Carlos},
  title     = {{XGBoost}: A Scalable Tree Boosting System},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {785--794},
  year      = {2016},
  doi       = {10.1145/2939672.2939785}
}

@inproceedings{ke2017lightgbm,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}

@article{hochreiter1997long,
  author  = {Hochreiter, Sepp and Schmidhuber, J{\"u}rgen},
  title   = {Long Short-Term Memory},
  journal = {Neural Computation},
  volume  = {9},
  number  = {8},
  pages   = {1735--1780},
  year    = {1997},
  doi     = {10.1162/neco.1997.9.8.1735}
}

@article{hoerl1970ridge,
  author  = {Hoerl, Arthur E. and Kennard, Robert W.},
  title   = {Ridge Regression: Biased Estimation for Nonorthogonal Problems},
  journal = {Technometrics},
  volume  = {12},
  number  = {1},
  pages   = {55--67},
  year    = {1970},
  doi     = {10.1080/00401706.1970.10488634}
}

@incollection{hasan2025analyzing,
  author    = {Hasan, Mahmudul and Shilpa, Nusrat Afrin and Sohag, Ashrafuzzaman and Hassan, Md. Mahedi and Siddikee, Md. Jahangir Alam},
  title     = {Analyzing Global Energy Patterns: Clustering Countries and Predicting Trends Toward Achieving Sustainable Development Goals},
  booktitle = {Machine Learning Technologies on Energy Economics and Finance},
  series    = {International Series in Operations Research \& Management Science},
  publisher = {Springer, Cham},
  pages     = {1--23},
  year      = {2025},
  doi       = {10.1007/978-3-031-94862-6_1}
}

@article{xing2025country,
  author  = {Xing, Qiang and Lu, Linlin and Wang, Li and Chen, Fang and Liu, Jianguo and Pradhan, Prajal and Bryan, Brett A. and Moallemi, Enayat A. and Gao, Lei and Schaubroeck, Thomas and Carrasco, L. Roman and Banik, Dan and Xu, Zhenci and Li, Yingjie and Zhang, Linxiu and Ding, Tianran and Liu, Jiuliang and Zeng, Yuxi and Wu, Chaoyang},
  title   = {Country-specific progress toward the Sustainable Development Goals: Past, present, and prospects},
  journal = {Proceedings of the National Academy of Sciences},
  volume  = {122},
  number  = {52},
  pages   = {e2524299122},
  year    = {2025},
  doi     = {10.1073/pnas.2524299122}
}

@article{alova2021machine,
  author  = {Alova, Galina and Trotter, Philipp A. and Money, Alex},
  title   = {A machine-learning approach to predicting {A}frica's electricity mix based on planned power plants and their chances of success},
  journal = {Nature Energy},
  volume  = {6},
  number  = {2},
  pages   = {158--166},
  year    = {2021},
  doi     = {10.1038/s41560-020-00755-9}
}
```
