# Ground truth: what we validate against, and how good it is

An audit of the labels both corpora are scored on, prompted by the right
question — *do we have prior human analysis, or are we grading our own
homework?*

**Short answer.** The NDRP corpus is largely graded against labels the project
produced itself, which is its most serious methodological weakness and one
ICLR reviewers will find. The data-protection corpus is graded against an
external official determination, which is much stronger — and a better,
*graded*, expert-coded alternative exists and should be added.

---

## 1. NDRP corpus (27 domain-name dispute policies)

| Label | Source | Independent of us? |
|---|---|---|
| Mechanism type (administrative panel vs judicial) | coded in `paper1_findings.md` | **No — we coded it** |
| Expert 5-feature structural coding (F1–F5) | coded in `paper2_findings.md` §7 | **No — we coded it** |
| Wang et al. (2025) classification | external paper | **Yes — but see below** |

### The problem

Two of the three labels are ours. `paper2_findings.md` reports MALDCA
achieving **κ = 0.875 against "expert structural coding"** — but that coding
was produced by the same project, with no second annotator and no
inter-annotator agreement reported. That is not expert validation; it is
self-consistency. A reviewer will read κ = 0.875 as "the system agrees with
the people who built it".

**This does not mean the labels are wrong.** Mechanism type is a fairly
objective property — a policy either establishes an administrative panel or it
does not. But "fairly objective" is an assertion until two independent coders
demonstrate it.

### On Wang et al. (2025)

The papers lean on it in three places: agreement on 16/23 overlapping
countries (69.6%), the Vietnam disagreement that is paper 1's headline anomaly,
and the governance-quality finding that paper 1's mediation analysis is built
on. The corpus directory is even named `wang_10_countries`.

**I could not locate this paper through search.** That is *not* evidence it
does not exist — several searches in this session failed or returned
"unavailable", and the paper may be recent, paywalled, or indexed under a
different title. But it is load-bearing for three separate claims, so:

> **Action: obtain the full citation and PDF, verify the 23-country
> classification table directly, and confirm the governance-quality result
> being cited.** If it cannot be produced, paper 1's Vietnam anomaly and its
> mediation analysis both lose their comparison point.

### What would fix it

1. **Second independent coder** on mechanism type and F1–F5, with
   Krippendorff's α reported. Cheap: 27 documents, 5 binary features.
2. **External anchor.** WIPO publishes which ccTLDs have adopted a UDRP
   variation and provides dispute services to 85+ ccTLDs — a genuinely
   independent signal for "is this an administrative-panel regime", available
   from the WIPO ccTLD database.

---

## 2. Data-protection corpus (12 statutes + GDPR)

### Current label: EU adequacy decision

| Property | Assessment |
|---|---|
| Independent of us | **Yes** — European Commission determination |
| Expert-produced | **Yes** — formal legal assessment |
| Authoritative | **Yes** |
| Granularity | **Binary only** |
| Measures what we measure | **Partly** — see below |

**The real weakness is construct validity, not independence.** An adequacy
decision assesses far more than the statute's text: enforcement capacity,
independent supervisory authority, judicial redress, government-access and
surveillance law, and international commitments. Political and diplomatic
factors enter too. So a jurisdiction can be substantively GDPR-aligned *on the
page* and still lack adequacy, and our pipeline reads only the page.

That mismatch will show up as apparent errors that are not errors. It must be
stated in the paper, not discovered by a reviewer.

Also: adequacy decisions are reviewed every four years and can be granted or
revoked, so the label has a date. Ours is "as of 2026" and
`iggen/data/dp_registry.json` already carries a note to re-verify against the
Commission's own page before publishing.

### The better label we should add: Greenleaf's European-standards score

Graham Greenleaf (UNSW) maintains the standard reference work on global data
privacy laws — the *Global Tables of Data Privacy Laws and Bills*, updated
across editions, covering 162 national laws (2023) and 172 countries (2025).

His method scores each law on **how many of 10 distinctive "European" privacy
principles it implements** — the principles that go beyond the 1980 OECD
standard. Reported finding: significant countries implement **on average 5.95
of the 10**.

This is a much better fit than adequacy:

| | Adequacy | Greenleaf score |
|---|---|---|
| Granularity | binary | **0–10, graded** |
| Measures | law + enforcement + redress + surveillance + politics | **statutory content** |
| Independent | yes | yes |
| Expert-coded | yes | yes |
| Matches what iggen reads | partly | **closely** |

A graded label also lets us report **correlation** (Spearman/Pearson) rather
than only AUC, which is far more informative at n=12 where a binary AUC has
enormous confidence intervals.

> **Action:** obtain the current Global Tables, extract the per-country
> European-standards count for our 12 jurisdictions, and add it as a second
> label. Report conformity against **both**. Agreement with an independently
> published expert score would be the strongest validation this project has.

Sources to pursue: [Global Tables of Data Privacy Laws and Bills (5th
Ed)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2992986) ·
[Global Data Privacy Laws 2023: 162 National Laws](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4426146) ·
[Greenleaf's Global Table (AustLII)](https://www2.austlii.edu.au/~graham/DP_Table/DP_TABLE.html) ·
["European" Data Privacy Standards Implemented in Laws Outside
Europe](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3096314) (SSRN
returned 403 to automated fetch; retrieve manually).

### What the rest of the literature offers

Comparative data-protection scholarship is **overwhelmingly qualitative**.
Studies exist on GDPR versus South Asian laws, Nigeria's NDPA versus GDPR,
and a five-jurisdiction comparison (GDPR, CCPA/CPRA, PIPL, APPI, PIPA) — but
that last one states plainly that it *"prioritizes qualitative analysis over
quantitative and statistical methods"*.

**That is an opportunity, not a gap to apologise for.** There is no established
quantitative benchmark for statutory GDPR-alignment. Producing one — a
released corpus with two independent expert labels — is a contribution in its
own right, and exactly the kind of thing a Datasets & Benchmarks track wants.

---

## 3. Consequences for the paper

**Do not report κ = 0.875 against our own coding as expert validation** without
saying whose coding it is and reporting inter-annotator agreement.

**Lead the data-protection evaluation with the external label.** Its
independence is the strongest methodological property this project has, and it
compensates for the NDRP corpus's circularity.

**State the adequacy construct gap explicitly.** Adequacy ≠ statutory
alignment; we measure the latter and predict the former. Some disagreements
will be the label's scope, not our error — say so before a reviewer does.

**Add the graded label.** At n=12 a binary AUC is nearly uninformative; a
correlation against a 0–10 expert score is not.

### Priority

| Action | Effort | Value |
|---|---|---|
| Obtain and verify Wang et al. (2025) | hours | **blocking** — three claims depend on it |
| Extract Greenleaf scores for our 12 jurisdictions | ~1 day | **very high** — graded external label |
| Second coder on NDRP mechanism + F1–F5, report α | ~2 days | **high** — removes the circularity charge |
| Cross-check mechanism type against the WIPO ccTLD list | hours | high — free external anchor |
| Re-verify the adequacy list against the Commission page | ~1 hour | required before publication |
