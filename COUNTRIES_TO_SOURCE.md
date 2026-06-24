# Countries to Source — Document Checklist for the Full Research Agenda

This is the document-gathering checklist that supports [RESEARCH_AGENDA.md](RESEARCH_AGENDA.md). It answers: *"which countries' NDRP texts do I need on disk before I can run all 10 tracks?"*

Three tiers, by urgency/leverage. Everything in Tier 0 is already done. Tier 1 unblocks the most analyses for the least sourcing effort. Tier 2 is the "do it properly" expansion for the regression tracks (C, and a fuller Track B network).

---

## Tier 0 — Already sourced & cached (11 countries + UDRP) — NOTHING TO DO

These live in `maldca/data/wang_10_countries/` and have v2.6 MDCS-vs-UDRP results in `cache.db` (UAE is v2.0 — flagged for rerun, not re-sourcing):

| Country | Source file | Mechanism | Legal system | Language |
|---|---|---|---|---|
| USA | `usa_usdrp.pdf` / `ustld2007_33_appg_usdrp_0.pdf` | administrative | common_law | en |
| Canada | `cdrppolicy_-_en.pdf` | administrative | mixed | en |
| UAE | `uae_aedrp.pdf` | administrative | mixed | ar |
| Australia | `2016-01-audrp-29sept2022.pdf` | administrative | common_law | en |
| Ireland | `Dispute-Resolution-Policy-WIPO-1.pdf` | administrative | common_law | en |
| UK | `Dispute-Resolution-Service-Policy-post-1st-Oct-2016.pdf` | administrative | common_law | en |
| Netherlands | `Dispute_Resolution_Regulations_for_.nl_Domain_Names.pdf` | administrative | civil_law | nl |
| Italy | `italy_itdrp.pdf` | administrative | civil_law | it |
| Taiwan | `Taiwan_Domain_Name_Dispute_Resolution_Policy_EN.txt` | administrative | civil_law | en (translation provided) |
| Poland | `poland_pldrp.pdf` | judicial | civil_law | pl |
| Dominica | `dominica_dmdrp.pdf` | judicial | common_law | en |
| **UDRP** | `UDRP_Policy_ICANN_2024.txt` | administrative | administrative | en |

This set already gives every track *something* to run on (Tracks A, B, D, E, F, G, H, J all work today with no new sourcing). What Tier 1/2 buy you is **statistical power** (Track C regression needs N >> 11 to be credible) and **broader peer-network coverage** (Track B is far more interesting at N=20+ than N=11).

---

## Tier 1 — Config-ready, just need the document (3 countries) — DO THESE FIRST

`config.py` already has entries in `KNOWN_MECHANISMS`, `KNOWN_LEGAL_SYSTEMS`, and `KNOWN_LANGUAGES` for these — meaning the pipeline will run on them the moment a source file lands in `maldca/data/wang_10_countries/`. No code changes needed.

| Country | Mechanism (per config) | Legal system | Language | Where to look |
|---|---|---|---|---|
| **India** | administrative | common_law | en | `.IN Domain Name Dispute Resolution Policy (INDRP)` — NIXI / registry.in, official text is in English |
| **Malaysia** | administrative | mixed | ms | `.my Domain Name Dispute Resolution Policy (MYDRP)` — MYNIC; check for an official English version (likely exists alongside Bahasa Malaysia) |
| **Turkey** | administrative | civil_law | tr | `.tr Alan Adı Uyuşmazlıkları Çözüm Mekanizması (Turkish ADR for .tr)` — administered by METU (ODTÜ); Turkish-language source, will exercise the `tr` deontic-keyword set already defined in `config.py` |

**Why these three first**: zero config work, and they're exactly the three Jayakar countries that fill the biggest gaps in our current coverage — South/Southeast Asia (India, Malaysia) and a second civil-law/non-English case beyond Poland/Italy/Netherlands (Turkey). Landing these brings us to **14 countries**, all overlapping with Wang et al.'s 34, and gives Track F (cross-lingual ablation) a fourth non-English test case.

---

## Tier 2 — Recommended expansion for regression power & network density (≈8–10 more)

Track C (MRQAP/GLMM-style regression) needs enough variance in the predictor space — region, legal system, development status, government-effectiveness scores — to produce a defensible model. At N=11–14 any regression is underpowered (Jayakar ran theirs on a 31-node network). Track B's peer-similarity network also gets dramatically more interesting once it has enough nodes for community detection to be meaningful (their network needed 31 nodes to find 2 stable communities).

Selection criteria applied below: (a) already in Wang et al.'s Table A1 — so results stay directly comparable / citable against their roster, (b) realistic chance of an accessible official-language source document, (c) fills a region/legal-system/development-status gap our current 14 don't cover.

| Priority | Country | Wang A1 year | Region gap filled | Legal system | Language | Notes |
|---|---|---|---|---|---|---|
| 1 | **South Africa** | 2006 | Sub-Saharan Africa (currently zero coverage) | mixed | en | ZADNA — official policy is in English |
| 2 | **Mexico** | 2020 | Latin America (currently zero coverage) | civil_law | es | NIC México LDRP — would need a Spanish deontic-keyword set added to `config.py` (currently missing `es`) |
| 3 | **Israel** | 2016 | Middle East, distinct legal tradition from UAE/Saudi | mixed | he/en | .il policy often published bilingually — check for English version first |
| 4 | **Hong Kong** | 2011 | East Asia, common-law enclave (contrasts with Taiwan's civil-law base) | common_law | en/zh | HKIRC — English version available |
| 5 | **Finland** | 2016 | Nordic / high-government-effectiveness outlier (useful variance for the GLMM's "Government Effectiveness" predictor) | civil_law | fi | would need an `fi` deontic-keyword set |
| 6 | **Switzerland** | 2020 | Western Europe, distinct from Netherlands/Italy/Poland in the civil-law cluster | civil_law | de/fr/it | multilingual — pick the German or French version; both need new keyword sets |
| 7 | **Saudi Arabia** | 2021 | Second Arabic-language case (alongside UAE) — strengthens the `ar` deontic-keyword validation in Track F | civil_law (Sharia-influenced) | ar | SaudiNIC SDRP |
| 8 | **Vietnam** | 2013 | Southeast Asia, socialist/civil-law mix (contrasts with Malaysia's mixed system) | civil_law | vi | would need a `vi` deontic-keyword set |
| 9 | **Kazakhstan** | 2000 | Central Asia (currently zero coverage), one of the *earliest* adopters — valuable for Track E (temporal) | civil_law | kk/ru | would need `kk`/`ru` keyword sets — possibly the hardest to source in English |
| 10 | **Serbia** | 2011 | Balkans / Eastern Europe (currently zero coverage) | civil_law | sr | would need an `sr` keyword set |

**Sourcing-effort note**: rows 1, 3, 4 (South Africa, Israel, Hong Kong) are the easiest — all three plausibly have official English-language texts, meaning **zero new `DEONTIC_KEYWORDS` work** in `config.py`. Rows 2, 5–10 each require adding a new language entry to `DEONTIC_KEYWORDS` (and to `KNOWN_LANGUAGES`/`KNOWN_LEGAL_SYSTEMS`/`KNOWN_MECHANISMS`) before the pipeline can process them — budget that as real engineering time, not just document-hunting time.

If you only have bandwidth for a handful, **South Africa + Mexico + Israel + Hong Kong** (rows 1–4) gets you to **18 countries**, fills four region gaps Wang et al. covers and we currently don't, and costs only one new keyword set (`es`, for Mexico).

---

## Full Wang et al. (2025) roster — reference for opportunistic expansion

All 36 countries in their Table A1, for cross-checking what's "in the literature" if you want to go further than Tier 2 (★ = already in our Tier 0/1 set):

Belgium(2000), ★India(2000), Kazakhstan(2000), ★Australia(2001), Iceland(2001), ★Taiwan(2001), ★UK(2001), ★USA(2002), Greece(2005), Isle of Man(2006), ★Poland(2006), South Africa(2006), ★Netherlands(2008), ★Turkey(2008), Angola(2009), ★Italy(2009), ★UAE(2010), ★Canada(2011), Hong Kong(2011), Serbia(2011), Cameroon(2013), ★Malaysia(2013), Vietnam(2013), China(2014), Finland(2016), Israel(2016), Kuwait(2016), Slovenia(2017), Algeria(2018), Lithuania(2018), ★Dominica(2019), Estonia(2020), ★Ireland(2020), Mexico(2020), Switzerland(2020), Saudi Arabia(2021)

Note: Greece, Isle of Man, Poland, Turkey, and Lithuania are excluded from Wang et al.'s *quantitative* network (Table A2 has only 31 of the 36) — so even fully matching their roster won't give you a "ground truth" community label for those five; Poland is one of ours.

---

## Net recommendation — minimum viable next batch

**To unblock everything at a "credible enough to publish" level**: source **Tier 1 (India, Malaysia, Turkey)** — no config work — **plus Tier 2 rows 1–4 (South Africa, Mexico, Israel, Hong Kong)**. That's **7 new documents**, brings the corpus to **18 countries**, requires only **one new keyword set (`es`)**, and:
- gives Track C regression a much more defensible N,
- gives Track B's network enough nodes for meaningful community detection,
- fills four region gaps (South/SE Asia, Sub-Saharan Africa, Latin America, Middle East, East Asia) that materially diversify the legal-system/development-status covariate space,
- and keeps every addition inside Wang et al.'s own 34-country roster, so all comparisons stay citable apples-to-apples.
