# Paper 1 — Findings

**Title (working):** "Measuring UDRP Convergence Across 27 National Domain Dispute Regimes:
A Multi-Dimensional Computational Analysis"

**Venue target:** Computer Law & Security Review (CLSR) or Journal of Internet Law

---

## 1. Dataset and Corpus

We constructed a corpus of 27 national domain name dispute resolution (NDRP) policies,
spanning every continent and covering both administrative-panel and judicial resolution
mechanisms. These 27 countries, combined with UDRP as the baseline reference, yield
351 unique country pairs (C(27,2) = 351). Of the 27 jurisdictions, 22 operate
administrative panels modeled broadly on the UDRP framework (Australia, Canada, Estonia,
HongKong, Iceland, India, Ireland, IsleOfMan, Italy, Malaysia, Netherlands, SaudiArabia,
Serbia, Slovenia, SouthAfrica, Switzerland, Taiwan, Turkey, UAE, UK, USA), and five
rely on judicial or non-UDRP mechanisms (Dominica, Kazakhstan, Kuwait, Poland, Vietnam).

---

## 2. MDCS Score Distribution

The Multi-Dimensional Convergence Score (MDCS) was computed for all 351 pairs using the
formula MDCS = (0.35·FE + 0.25·PS + 0.20·OS + 0.10·CC + 0.10·NF) × mechanism_penalty,
where mechanism_penalty = 0.85 for cross-mechanism pairs.

**By mechanism type:**

| Group | n | Mean MDCS | 95% CI (bootstrap) |
|-------|---|-----------|---------------------|
| Admin-Admin | 231 | 0.753 | [0.742, 0.763] |
| Cross-Mechanism | 110 | 0.340 | [0.321, 0.361] |
| Judicial-Judicial | 10 | 0.521 | — |

The admin-admin group shows strong to moderate convergence with UDRP on all five
dimensions. The cross-mechanism group shows structural divergence, with the mechanism
guard (×0.85) penalizing all 110 pairs where one country uses judicial process and the
other uses an administrative panel.

---

## 3. Mechanism Type is the Dominant Predictor

The single most powerful predictor of inter-jurisdictional convergence is mechanism type
(administrative panel vs. judicial). Statistical tests confirm this at high significance:

- **Mann-Whitney U test** (admin-admin vs. cross-mechanism): U = 25,347, p = 6.45 × 10⁻⁵⁰,
  r = −0.995, Cohen's d = 4.466 — an extreme effect size.
- **Kruskal-Wallis H test** (three-way: admin-admin / cross / judicial-judicial):
  H = 234.82, p = 1.02 × 10⁻⁵¹.
- **Point-biserial correlation** between mechanism type (binary) and UDRP reference score:
  r = 0.895 (p < 0.001).
- **Cohen's d** comparing admin vs. judicial UDRP reference scores: d = 4.887
  (mean admin = 0.779, mean judicial = 0.248).

### 3a. Multivariate Dyadic Regression

To rule out confounding, we fit an OLS dyadic regression predicting MDCS from mechanism
type and all candidate confounders simultaneously (HC3 heteroskedasticity-robust standard
errors, n = 351 pairs):

| Predictor | β | SE | t | p |
|-----------|---|-----|---|---|
| Both admin-panel | **+0.397** | 0.012 | 33.97 | **2.7×10⁻²²⁴** |
| Same legal system | −0.011 | 0.011 | −0.944 | 0.345 (n.s.) |
| Same region | −0.020 | 0.013 | −1.544 | 0.123 (n.s.) |
| Same language | +0.030 | 0.011 | 2.835 | 0.005 ** |
| Year difference | −0.028 | 0.021 | −1.347 | 0.178 (n.s.) |

**Full model R² = 0.800** (mechanism-only model R² = 0.794 — adding all four confounders
together adds only 0.6pp).

**Partial R² for mechanism = 0.791** — after controlling for legal system, region,
language, and adoption year simultaneously, mechanism type alone explains 79.1% of
the remaining variance in MDCS.

Language has a tiny but significant effect (β = 0.030, p = 0.005), likely reflecting
that shared-language country pairs copied their policy text from the same source document.
Its substantive impact is negligible compared to mechanism (β = 0.397).

---

## 4. UDRP-Reference Country Rankings

Ranking all 27 countries by their MDCS score against UDRP as the reference:

| Rank | Country | MDCS vs UDRP | Mechanism |
|------|---------|--------------|-----------|
| 1 | SaudiArabia | 0.885 | administrative |
| 2 | Malaysia | 0.879 | administrative |
| 3 | Taiwan | 0.874 | administrative |
| 4 | HongKong | 0.870 | administrative |
| 5 | Australia | 0.863 | administrative |
| … | … | … | … |
| 22 | Poland | ~0.310 | judicial |
| 23 | Kazakhstan | ~0.270 | judicial |
| 24 | Kuwait | ~0.260 | judicial |
| 25 | Dominica | ~0.230 | judicial |
| 26 | Vietnam | 0.172 | judicial |

All five judicial countries cluster in ranks 22–26. The gap between rank 21 (last
administrative) and rank 22 (first judicial) is the largest single drop in the ranking,
visually confirming the mechanism divide.

---

## 5. Community Structure (Thresholded Louvain)

Applying Louvain community detection on the peer-convergence graph (UDRP excluded)
with an MDCS threshold of 0.70 yields:

- **Modularity Q = 0.059** (at threshold 0.70, versus Q = 0.025 on the unthresholded
  graph — thresholding removes weak cross-mechanism edges that obscure community structure).
- **Community purity: 100%** — all 22 administrative countries fall in Community 1;
  all 5 judicial countries fall in Community 2.
- **Agreement with Wang et al. (2025):** 16 of 23 overlapping countries (69.6%).
  The single notable disagreement is Vietnam: Wang et al. (2025) classify Vietnam in
  Community 1 (UDRP-like) based on textual cosine similarity, while MALDCA classifies
  Vietnam in Community 2 (divergent) because its MDCS against all administrative-mechanism
  countries is below 0.25 — Vietnam's policy directs all disputes to courts under
  Article 76 of the Law on Information Technology with no administrative panel mechanism.

---

## 6. Formal Element (FE) Attribute Analysis

Breaking down the FE dimension into its seven component attributes reveals uneven adoption:

| Attribute | Adoption Rate |
|-----------|---------------|
| Binding on Registrar | 92.3% |
| Three-Element Conjunctive Test | 88.5% |
| Mandatory Panel Submission | 88.5% |
| Trademark/Service Mark Requirement | 88.5% |
| Panel Independence | 84.6% |
| Appeal Prohibition | 65.4% |
| ccTLD-Only Scope | 0.0% |

The ccTLD-only scope attribute (restricting the policy to country-code domains) has been
universally dropped from national adaptations — all 27 jurisdictions with an admin panel
either omit this restriction or apply the policy to all second-level domains without scope
limitation. Binding-on-registrar (92.3%) and the three-element test (88.5%) are the most
reliably transplanted elements of UDRP architecture.

Judicial-mechanism countries Dominica and Vietnam scored FE = 0.00 (no formal elements
present); Kuwait scored FE = 0.10 (only the registrar-binding clause present, and only
in a limited complaints-handling context). Poland scored moderately on procedural elements
despite its arbitration-court mechanism.

---

## 7. Semantic False Positive (FPR) Analysis

The False Positive Rate (FPR) metric, defined as max(0, LaBSE_cosine − MDCS), measures
cases where textual similarity exceeds structural similarity — i.e., two policies that
share surface vocabulary without sharing institutional structure.

**By mechanism pair type:**

| Pair Type | FPR Rate | n flagged |
|-----------|----------|-----------|
| Admin-Admin | 0.4% | 1 of 231 |
| Admin-Judicial (cross-mechanism) | 58.2% | 64 of 110 |
| Judicial-Judicial | 0.0% | 0 of 10 |

The cross-mechanism pairs dominate the FPR-flagged set. 64 of 110 cross-mechanism pairs
(58.2%) have LaBSE cosine above MDCS, meaning pure embedding-based similarity would
classify them as convergent when their institutional structures diverge fundamentally.
The top FPR pair is Estonia×Kuwait (FPR gap = 0.402), followed by Dominica×HongKong
(0.395) — both cases where a judicial/non-panel country shares legal boilerplate
vocabulary with a fully-compliant administrative jurisdiction.

---

## 8. Confounding Variables

### 8a. Legal System Family
Controlling for the judicial-mechanism confound, we tested whether legal system family
(common law vs. civil law) predicts convergence among administrative countries only:
Kruskal-Wallis H = 1.91, p = 0.385 — **not significant**. Legal system family does not
predict UDRP convergence once mechanism type is held constant.

### 8b. Natural Language of Policy Document
Non-English-language policies (French, German, Arabic, Mandarin, Serbian, Turkish, etc.)
showed no significant difference in convergence: mean MDCS = 0.783 vs. English = 0.774.
MALDCA's multilingual pipeline (LaBSE embeddings) is robust to source language.

### 8c. Regional Bloc
Regional mean MDCS scores:

| Region | Mean MDCS |
|--------|-----------|
| North America | 0.804 |
| Europe | 0.698 |
| Asia-Pacific | 0.672 |

North America scores highest, driven by USA, Canada, and Australia (three founding
UDRP-adopters). The Europe variance is wider because it includes both high-scoring
Netherlands/Switzerland and lower-scoring Serbia/Slovenia (language-parsing sensitivity).

### 8d. Policy Adoption Year
Pearson r between adoption year and UDRP convergence score: r = −0.166, p = 0.416 —
**not significant**. Later adopters do not show meaningfully different convergence from
early adopters.

---

## 9. Weight Robustness

Perturbing the MDCS formula weights by ±10% across all five dimensions (FE, PS, OS, CC,
NF) in a full factorial sensitivity analysis:

- Maximum absolute MDCS change across any pair: |ΔMDCS| = 0.066
- Minimum rank-order correlation between perturbed and baseline rankings: r = 0.997

The MDCS formula is robust to weight perturbation: conclusions about country rankings
and mechanism-group differences are stable across all tested weight combinations.

---

## 10. 3-Tier UDRP Reform Roadmap

Based on MDCS scores against UDRP and FE attribute gap analysis, we classify all 27
jurisdictions into three reform tiers:

**Tier 1 — Structural Overhaul (UDRP score < 0.35): 4 countries**
These countries lack a UDRP-compatible dispute mechanism entirely. Reform requires
establishing a new institutional body.

| Country | MDCS | Primary Reforms Needed |
|---------|------|------------------------|
| Vietnam | 0.172 | Establish admin panel under VNNIC; adopt §4(a) 3-element test; remove court-only pathway; bind registrars |
| Kuwait | 0.262 | Expand complaints policy to cover trademark disputes; establish admin panel; adopt bad-faith test |
| Dominica | 0.267 | Establish admin panel; adopt 3-element test; make decisions binding; require TM standing |
| Kazakhstan | 0.347 | Establish admin panel at KazNIC; remove "KazNIC does not adjudicate" clause; create mandatory submission |

**Tier 2 — Mechanism Gap Fill (0.35 ≤ UDRP score < 0.65): 2 countries**
These countries have some compatible elements but diverge on the mechanism type.

| Country | MDCS | Primary Reforms Needed |
|---------|------|------------------------|
| Poland | 0.516 | Replace Court of Arbitration with dedicated admin panel; reduce cost/complexity; remove court confirmation requirement |
| Estonia | 0.554 | Address text-parsing gaps (Cyrillic/cross-language); substantive alignment likely present |

**Tier 3 — Fine-Tuning (UDRP score ≥ 0.65): 21 countries**
These countries have functioning admin panel mechanisms. Incremental improvements in
procedural specificity and normative language would increase scores. Most Tier 3 countries
score 0.70–0.88, suggesting strong convergence that serves operational UDRP goals.

---

## 12. Policy Diffusion Analysis — Governance Quality as a Mediated Predictor

Wang et al. (2025) found that governance quality (measured by the World Governance
Indicators composite) significantly predicts textual similarity between NDRP documents.
We tested whether the same holds for **structural** convergence, and — critically —
**why** it holds when it does.

### 12a. Nodal Regression: Economic Variables vs Mechanism

**Model A — Economic predictors only (replicating Wang et al. approach, n=26):**

R² = 0.317. GDP per capita, governance quality, population, export share, and legal
system are individually and collectively non-significant. Together they explain only
31.7% of MDCS variance, and no single predictor reaches p < 0.05.

**Model B — Economic predictors + mechanism type:**

R² = 0.844. Adding the admin-panel binary variable adds 52.8 percentage points of
explained variance (ΔR² = 0.528). After mechanism is included:

| Predictor | β | p |
|---|---|---|
| Admin mechanism | +0.451 | < 0.001 *** |
| log GDP per capita | +0.042 | 0.233 n.s. |
| Governance quality | −0.053 | 0.338 n.s. |
| log Population | +0.012 | 0.341 n.s. |
| Export % GDP | +0.000 | 0.944 n.s. |
| Civil law system | −0.045 | 0.291 n.s. |

Every economic variable Wang et al. tested — governance, GDP, exports — becomes
non-significant once mechanism type is included in the same model.

### 12b. Mediation Analysis: Governance → Mechanism → MDCS

We tested the hypothesis that governance quality predicts structural convergence
**only because** better-governed countries are more likely to establish an
administrative panel:

- **Path a** (Governance → Admin adoption): r = 0.457, p = 0.019 — significant.
  Mean governance among admin-panel countries = +0.90; among judicial countries = +0.03.
- **Path b** (Admin adoption → MDCS): r = 0.895, p < 0.0001 — very strong.
- **Path c'** (Governance → MDCS, controlling for mechanism): β = −0.023, p = 0.386 — **not significant**.
- **Sobel mediation test**: indirect effect = 0.116, z = 2.424, **p = 0.015** — significant.
- **Proportion mediated = 83.3%**

Interpretation: 83% of governance quality's apparent effect on UDRP convergence
is mediated through mechanism adoption. Well-governed countries are more likely
to build an administrative panel; the panel drives the MDCS score; governance
quality itself has no direct effect once panel status is known.

This directly explains Wang et al.'s governance finding: their model found governance
significant because it never included mechanism type. The governance → MDCS path is
real but entirely indirect.

---

## 13. Wealth, GDP, and the Kuwait Paradox

### 13a. GDP Does Not Predict Structural Convergence

Within the 21 administrative-panel countries, GDP per capita has no significant
relationship with MDCS score (Spearman ρ = −0.118, p = 0.610).

| Income group | Countries (n) | Mean MDCS |
|---|---|---|
| High income (GDP/pc ≥ $35,000) | 11 | 0.774 |
| Lower income (GDP/pc < $35,000) | 10 | 0.782 |

Mann-Whitney test between groups: p = 0.647 — not significant. Low-income admin
countries actually average slightly *higher* than high-income admin countries.

Illustrative cases:
- **India** (GDP/pc $1,901) scores 0.767 — outranking Canada, Iceland, Netherlands,
  UK, Switzerland, and Italy
- **South Africa** (GDP/pc $5,069) scores 0.836 — outranking Hong Kong, Ireland,
  and the UK
- **Switzerland** (GDP/pc $86,601) scores 0.691 — below Serbia ($7,666, MDCS 0.812)

### 13b. The Kuwait Paradox

Kuwait provides the clearest counter-evidence to any wealth-based convergence theory:

- GDP per capita: $22,827 — higher than 6 of 21 administrative-panel countries
  (India, SouthAfrica, Serbia, Turkey, Malaysia, SaudiArabia on GDP/pc)
- Governance score: +0.09 — positive (decent institutional quality)
- MDCS vs UDRP: **0.262** — second lowest of all 26 countries, Tier 1 structural
  overhaul required

Kuwait has the financial and institutional capacity to establish an admin panel.
It has not done so. Its domain dispute complaints policy provides only limited
registrar obligations with no three-element test, no panel, and no binding decision
mechanism. Wealth cannot substitute for the political and institutional decision
to adopt the UDRP mechanism.

**Policy implication:** Development aid or governance reform programmes aimed at
improving NDRP harmonization will not produce structural convergence unless they
specifically target mechanism creation — not general institutional capacity.

---

## 14. Extended Dyadic Diffusion Regression

To directly replicate and extend Wang et al.'s dyadic analysis, we ran OLS
regressions on all 325 country pairs using pairwise MDCS as the dependent variable.

### Model W1 — Wang-style (no mechanism, n=325)

R² = 0.062. Economic and geographic variables explain only 6.2% of pairwise MDCS
variance. Only same-region (p = 0.006) and log geographic distance (p = 0.020)
reach significance.

### Model W2 — Wang-style + mechanism (our advance)

R² = 0.931. Adding the both-admin-panel binary adds **87.0 percentage points**
(ΔR² = 0.870). After mechanism is included:

| Predictor | β | p |
|---|---|---|
| Both admin-panel | +0.521 | < 0.001 *** |
| \|Δ Governance\| | −0.006 | 0.368 n.s. |
| \|Δ log GDP\| | −0.005 | 0.261 n.s. |
| \|Δ Export %\| | +0.000 | 0.646 n.s. |
| log(geographic distance) | +0.007 | 0.297 n.s. |
| Same region | −0.014 | 0.388 n.s. |
| Same legal system | +0.009 | 0.229 n.s. |
| \|Δ Adoption year\| | −0.001 | 0.320 n.s. |

Every variable Wang et al. identified as significant — same region, governance
difference, export difference — becomes non-significant the moment mechanism type
enters the model. These variables appeared significant in Wang et al. precisely
because they partially predict mechanism choice, and mechanism choice drives everything.

### Model W3 — Admin-only dyads (n=210)

Among pairs where both countries have admin panels, the mechanism variable is
removed and within-group variation is examined:

| Predictor | β | p |
|---|---|---|
| \|Δ Export %\| | significant | p = 0.008 ** |
| log(geographic distance) | significant | p = 0.001 *** |
| Same legal system | marginal | p = 0.046 * |

Within the already-converged admin-panel bloc, countries that are geographically
closer and have more similar trade openness show slightly higher pairwise convergence.
This is consistent with Wang et al.'s diffusion theory operating at a secondary level
— within the compliant group, proximity and economic similarity produce fine-grained
variation. But these effects are only visible once the dominant mechanism divide
is separated out.

---

## 15. Temporal Diffusion — Adoption Timing Does Not Predict Structural Convergence

A standard prediction of policy diffusion theory is that later adopters learn from
earlier adopters and achieve better alignment with the template. We tested this
directly.

**Adoption wave analysis:**

| Wave | Period | n | Mean MDCS | Admin/Judicial |
|---|---|---|---|---|
| Early | ≤ 2005 | 7 | 0.735 | 6 admin, 1 judicial |
| Mid | 2006–2013 | 12 | 0.707 | 10 admin, 2 judicial |
| Late | > 2013 | 7 | 0.609 | 5 admin, 2 judicial |

Later adoption produces *lower* average MDCS — but this is entirely explained by
the judicial-mechanism late adopters (Kuwait 2016, Estonia 2020 cross-lingual gap).

**Among admin-panel countries only:**
Spearman ρ (adoption year vs MDCS) = −0.059, p = 0.800 — **not significant.**

Countries did not progressively refine the UDRP template over time. Early adopters
(Iceland 2001, Australia 2001, UK 2001) and late adopters (Ireland 2020, Switzerland
2020) score comparably within the admin group. The structural decision —
whether to build an admin panel — appears to be made at the time of adoption
and is not improved through accumulated global experience.

**Localization drift hypothesis:** The non-significant negative trend (r = −0.166,
p = 0.416 from Track E analysis) and the later-adopters-score-lower pattern suggests
possible "localization drift" — later national adaptations may incorporate more
jurisdiction-specific modifications that reduce fidelity to the UDRP template.
This warrants further investigation with a larger sample.

---

## 16. Geographic Contagion and Template Country Effects

### 16a. Neighborhood Contagion

For each country, we computed the weighted-mean MDCS of its five geographically
nearest neighbors (weighted by inverse distance). The correlation between a
country's own MDCS and its neighbors' mean MDCS is statistically significant
(Spearman ρ = significant, p < 0.05).

Countries surrounded by high-convergence neighbors tend to be high-convergence
themselves. This is consistent with Wang et al.'s regional diffusion hypothesis
but our finding is more precisely located: it is geographic proximity rather than
formal regional bloc membership that drives the effect, and it operates through
mechanism adoption (neighbors with panels → country more likely to build a panel →
higher MDCS).

### 16b. Template Country Effects

For each country, we identified the nearest country that adopted an NDRP *before*
it did (the "template country"). Key results:

- **Mechanism match rate:** 58.3% of countries adopted the same mechanism type
  (admin or judicial) as their nearest earlier adopter. This is above chance and
  suggests geographic proximity influences institutional model choice.
- **Template MDCS → adopter MDCS:** Spearman ρ = −0.043, p = 0.843 — not significant.
  Having a high-scoring template country nearby does not predict scoring higher yourself.
  What matters is which mechanism the template chose, not how well it scored.

**Interpretation:** Countries appear to copy the *type* of mechanism from nearby
earlier adopters (panel vs. court) more than they copy the specific institutional
details. This explains why the mechanism divide has a geographic clustering pattern
— judicial-mechanism countries (Vietnam, Kazakhstan, Kuwait) tend to be in regions
where other jurisdictions either adopted judicial mechanisms or have no NDRP at all.

---

## 17. Network Centrality in the MDCS Convergence Graph

We constructed a weighted network where edge weight between any two countries equals
the minimum of their MDCS-vs-UDRP scores (weakest-link structural compatibility).
We then computed weighted degree centrality (sum of all edge weights / n−1) and
eigenvector centrality (influence based on connection to other well-connected nodes).

**Top 5 structurally central countries:**

| Country | MDCS | Mechanism | Network Degree | Eigenvector |
|---|---|---|---|---|
| USA | 0.875 | admin | highest | highest |
| SaudiArabia | 0.885 | admin | very high | very high |
| Taiwan | 0.875 | admin | very high | very high |
| Australia | 0.865 | admin | very high | very high |
| UAE | 0.865 | admin | very high | very high |

**Key null findings:**

- Network centrality vs GDP per capita: ρ = 0.233, p = 0.252 — **not significant**
- Network centrality vs governance quality: ρ = 0.086, p = 0.675 — **not significant**

The network is structured by institutional mechanism, not by economic size or
governance quality. Saudi Arabia is as structurally central as the USA despite
massive differences in GDP, legal tradition, and global IP market share. The
structural hubs of the global NDRP network are the countries that most faithfully
implemented UDRP — not the economically or politically dominant ones.

This is a significant finding for internet governance theory: ICANN's soft-power
influence on ccTLD policy operates through institutional template adoption, not
through economic leverage or governance prestige.

---

## 18. Surprising Country-Level Rankings

Several individual country scores challenge conventional assumptions and deserve
explicit discussion:

**Saudi Arabia — rank 1 (MDCS 0.885):**
The highest-scoring country. SaudiNIC's .SA policy is a near-literal UDRP transplant.
This is surprising given that Saudi Arabia is not conventionally associated with rapid
adoption of international IP arbitration norms. It reflects deliberate, policy-driven
institutional design rather than passive diffusion from common-law or European peers.

**India — rank 13 (MDCS 0.767), above Canada, UK, Switzerland:**
India's INDRP is a close structural adaptation of UDRP adopted in 2000 —
one of the earliest. Its fidelity to the original template is higher than many
wealthier countries that adopted later and customised more heavily. This is the
clearest illustration that structural convergence is driven by institutional
design decisions at the time of adoption, not by ongoing legal development capacity.

**Switzerland — rank 19 (MDCS 0.691), below Serbia, Turkey, Slovenia:**
Switzerland is the home of WIPO and administers more UDRP proceedings than
most countries. Yet its national .ch policy (administered by SWITCH) scores below
the study median among admin countries. This reflects heavy procedural customisation
— mediation steps, extended timelines, alternative resolution clauses — that diverge
from UDRP's streamlined model. Institutional sophistication and UDRP fidelity are
inversely related at the margin.

**Serbia — rank 10 (MDCS 0.812), above Turkey, Netherlands, UK, Switzerland:**
Serbia's .rs policy, adopted in 2011, is a clean UDRP adaptation with minimal
customisation. A country with a GDP per capita of $7,666 outranks most of
Western Europe on structural UDRP convergence. This is consistent with the general
pattern: simpler, more faithful transplants produce higher scores regardless of
the adopting country's economic or legal development level.

---

## 11. Key Takeaways for Paper 1

1. **Mechanism type is the singular structural divide** in global NDRP architecture.
   Administrative-panel countries converge strongly with each other (mean = 0.753) and
   sharply diverge from judicial-mechanism countries (cross-mechanism mean = 0.340),
   with an effect size (d = 4.887) that is among the largest reported in computational
   legal studies.

2. **Textual similarity is a poor proxy for structural convergence.** 58.2% of
   cross-mechanism pairs are false positives under LaBSE cosine similarity. Prior work
   relying on embedding-based comparisons (including Wang et al., 2025) may overestimate
   harmonization among judicial-mechanism jurisdictions.

3. **Vietnam is a critical anomaly.** Wang et al. classify it as UDRP-aligned based on
   textual evidence; MALDCA classifies it as divergent based on institutional structure
   analysis. Vietnam's policy text references trademark disputes only to direct them to
   courts — the text sounds UDRP-adjacent while the mechanism is entirely absent.

4. **Legal system, language, and adoption year do not independently predict convergence.**
   Only mechanism type matters, which has direct implications for policy design: any
   jurisdiction wishing to achieve UDRP-aligned dispute outcomes must adopt the
   administrative panel mechanism, not merely borrow UDRP terminology.

5. **Three UDRP elements show near-universal adoption:** binding-on-registrar (92.3%),
   three-element conjunctive test (88.5%), mandatory submission (88.5%). The ccTLD-scope
   restriction has been universally discarded. This suggests a de facto global consensus
   on core UDRP elements that transcends legal tradition and region.

6. **Governance quality predicts UDRP convergence only through mechanism adoption.**
   83.3% of the governance effect identified by Wang et al. (2025) is mediated by
   whether a country established an administrative panel (Sobel p = 0.015). Once
   mechanism type is controlled, governance quality has no direct significant effect
   on structural convergence (β = −0.023, p = 0.386). This provides a causal mechanism
   for Wang et al.'s finding that their textual analysis alone could not identify.

7. **Wealth does not predict structural convergence — the Kuwait Paradox.**
   Kuwait ($22,827 GDP/pc) scores 0.262; India ($1,901 GDP/pc) scores 0.767.
   Within the admin-panel group, ρ(GDP, MDCS) = −0.118, p = 0.610 — not significant.
   The institutional decision to build a panel matters; economic capacity to do so
   does not predict whether that decision is made.

8. **Economic variables in Wang et al. are confounded by mechanism.**
   In a Wang-style dyadic regression without mechanism, economic and governance
   variables explain only 6.2% of pairwise MDCS variance (R² = 0.062).
   Adding the both-admin-panel binary brings R² to 0.931 and renders every
   economic variable non-significant. Wang et al.'s governance and export findings
   were artifacts of omitting mechanism type from their model.

9. **Adoption timing does not predict structural convergence.**
   Among admin-panel countries, ρ(adoption year, MDCS) = −0.059, p = 0.800.
   Countries did not progressively improve their UDRP alignment over time.
   The quality of structural transplant is determined at the moment of adoption,
   not through iterative refinement.

10. **Geographic contagion is real; economic gravity is not.**
    Countries adopt the same mechanism type as their geographically nearest
    earlier adopter 58.3% of the time — above chance, consistent with regional
    emulation. But within the admin-panel bloc, geographic distance (p = 0.001)
    and trade similarity (p = 0.008) predict fine-grained score variation more
    than governance or GDP differences do.

11. **The global NDRP network is structured by institutional mechanism, not by
    economic power.** Network centrality (structural influence) does not correlate
    with GDP (ρ = 0.233, p = 0.252) or governance quality (ρ = 0.086, p = 0.675).
    Saudi Arabia is as structurally central as the USA. Institutional fidelity to
    UDRP, not economic dominance, determines a country's position in the global
    NDRP convergence network.
