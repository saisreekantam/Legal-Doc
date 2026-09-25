# Tier 1 — actor normalization and Cac in comparison

Same fixed protocol as Experiment 1: same cached codings, same embedding model, same clustering procedure, same evaluation pairs. No new inference.

## Best union AUC by (key × actor normalization), Cac off

| Key | actor=none | actor=lexical | actor=functional | actor=hybrid |
|---|---|---|---|---|
| `I+Bdir` | 0.812 | 0.811 | 0.803 | 0.807 |
| `A+I+Bdir` | 0.796 | 0.797 | 0.799 | 0.798 |
| `A+D+Cac+I` | 0.835 | 0.835 | 0.831 | 0.832 |

## Best conformity AUC by (key × actor normalization), Cac off

| Key | actor=none | actor=lexical | actor=functional | actor=hybrid |
|---|---|---|---|---|
| `I+Bdir` | 0.890 | 0.890 | 0.880 | 0.880 |
| `A+I+Bdir` | 0.965 | 0.960 | 0.950 | 0.970 |
| `A+D+Cac+I` | 0.920 | 0.920 | 0.920 | 0.920 |

## Effect of Cac in comparison (best cell per key × actor variant)

| Key | actor norm | AUC (Cac off) | AUC (Cac on) | Δ | conf (off) | conf (on) |
|---|---|---|---|---|---|---|
| `I+Bdir` | none | 0.812 | 0.799 | -0.013 | 0.890 | 0.860 |
| `I+Bdir` | lexical | 0.811 | 0.799 | -0.012 | 0.890 | 0.860 |
| `I+Bdir` | functional | 0.803 | 0.790 | -0.012 | 0.880 | 0.850 |
| `I+Bdir` | hybrid | 0.807 | 0.792 | -0.014 | 0.880 | 0.830 |
| `A+I+Bdir` | none | 0.796 | 0.799 | +0.003 | 0.910 | 0.930 |
| `A+I+Bdir` | lexical | 0.797 | 0.799 | +0.002 | 0.910 | 0.930 |
| `A+I+Bdir` | functional | 0.799 | 0.802 | +0.002 | 0.910 | 0.930 |
| `A+I+Bdir` | hybrid | 0.798 | 0.800 | +0.002 | 0.910 | 0.930 |
| `A+D+Cac+I` | none | 0.835 | 0.833 | -0.002 | 0.920 | 0.940 |
| `A+D+Cac+I` | lexical | 0.835 | 0.833 | -0.002 | 0.920 | 0.940 |
| `A+D+Cac+I` | functional | 0.831 | 0.829 | -0.002 | 0.920 | 0.940 |
| `A+D+Cac+I` | hybrid | 0.832 | 0.831 | -0.001 | 0.920 | 0.930 |

## Best overall cell

`A+D+Cac+I` · actor=lexical · Cac=False · d=0.65 → **AUC 0.835**, conformity 0.920, 65 dimensions, mean doc freq 8.82.

## Induced roles — lexical

Induced roles (lexical): 370 from 928 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| complainant | 21 | 138 | `complainant`, `beneficiary`, `der gesuchsteller`, `şikâyetçi` |
| party | 17 | 43 | `party`, `that party`, `страна`, `eine partei` |
| registrant | 16 | 101 | `registrant`, `concerned registrar(s)`, `регистрант`, `die registerbetreiberin` |
| parties | 14 | 40 | `parties`, `странке`, `die parteien`, `i̇lgili taraflar`, `related parties` |
| complaint | 11 | 27 | `complaint`, `тужба`, `şikâyet edilen` |
| provider | 10 | 112 | `provider`, `administrator` |
| panel | 10 | 59 | `panel`, `board` |
| it | 10 | 13 | `it`, `they`, `he`, `us` |
| either party | 9 | 16 | `either party`, `jede partei` |
| decisions under this policy | 9 | 9 | `decisions under this policy`, `provisions of this policy`, `locking under this provision`, `provision of this policy`, `alle in diesem verfahrensreglement vorgesehenen mitteilungen` |
| we | 8 | 122 | `we`, `uçhs` |
| respondent | 8 | 41 | `respondent`, `addressee`, `der gesuchsgegner` |
| response | 8 | 26 | `response`, `appeal response`, `die gesuchserwiderung` |
| registrar | 8 | 14 | `registrar`, `der registrar`, `registrar and we` |
| person or entity | 8 | 9 | `person or entity`, `person`, `person in (1)` |
| remedies available to a complainan | 8 | 8 | `remedies available to a complainant`, `reply by the complainant`, `remedies available to the complainant` |
| you | 7 | 73 | `you`, `a`, `i̇aa` |
| board of appeals | 7 | 37 | `appeal panel`, `arbitration panel`, `board of appeals`, `court of arbitration`, `арбитражно веће`, `hakem heyeti` |
| applicant | 7 | 27 | `applicant`, `complainants`, `claimant`, `şikâyet edilenin`, `complainant(s)` |
| this policy | 7 | 13 | `this policy`, `this current policy`, `овај правилник`, `dieses verfahrensreglement`, `this contract` |

## Induced roles — functional

Induced roles (functional): 467 from 889 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| provider | 10 | 146 | `complainant`, `we`, `dot dm`, `registrant`, `you`, `respondent` … (+2) |
| expert panel | 10 | 126 | `panel`, `panelist`, `expert panel`, `board`, `арбитражно веће`, `tribunal` … (+3) |
| you | 10 | 125 | `you`, `respondent`, `registrant`, `registrar`, `kaznic` |
| center | 9 | 122 | `center`, `dispute resolution provider`, `committee`, `psrd`, `arbitral tribunal`, `секретаријат` … (+3) |
| respondent | 9 | 85 | `respondent`, `complainant`, `sidn`, `party`, `board of appeals`, `we` … (+2) |
| alle in diesem verfahrensreglement | 9 | 9 | `neither we nor our directors`, `if no method is selected`, `amendments to the rules`, `domain rules`, `registrants`, `alle in diesem verfahrensreglement vorgesehenen mitteilungen` … (+2) |
| we | 8 | 80 | `we`, `iedr`, `cira`, `registrar and hkirc`, `second level domain administrator` |
| isnic | 7 | 96 | `registrant`, `registry`, `isnic`, `регистрант` |
| remedies available to a complainan | 7 | 7 | `remedies available to a complainant`, `remedies available to the complainant`, `re-assignment procedure` |
| provider | 6 | 83 | `provider`, `joint complainants`, `die streitbeilegungsstelle` |
| complainant | 6 | 47 | `complainant`, `registrant`, `claimant`, `тужилац` |
| communications under the regulatio | 6 | 10 | `complaint including any annexes`, `written communication to a party or a party's representative under this policy`, `communications under the regulations`, `application and the evidence annexed thereto`, `response`, `written communications and notices` |
| arbitration panel | 6 | 8 | `panel`, `non-exhaustive list of factors`, `of the following circumstances`, `arbitration panel`, `following circumstances` |
| disputes referred to in par. 1 | 6 | 7 | `this policy`, `communications between parties and the expert panel`, `costs as may be deemed fit`, `disputes referred to in par. 1`, `summary decision`, `söz konusu uçhs` |
| registry | 5 | 82 | `complainant`, `registry`, `одлука`, `administrator` |
| expert | 5 | 51 | `expert`, `complainant`, `applicant`, `designated official`, `kurum` |
| either party | 5 | 16 | `either party`, `panel`, `arbiter or the panel` |
| us | 5 | 9 | `registrar or hkirc`, `if the designated official makes a decision`, `you or your duly authorised representative`, `licensed registrar or saudinic`, `us` |
| fees charged by the provider | 5 | 5 | `fees charged by a provider`, `fees charged by the .in registry`, `fees charged by the provider`, `fees charged by the wipo arbitration and mediation center` |
| no action | 5 | 5 | `no action`, `fees charged by a provider`, `it`, `registrant and the complainant`, `party sending a communication` |

## Induced roles — hybrid

Induced roles (hybrid): 571 from 928 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| complainant | 13 | 125 | `complainant`, `applicant`, `claimant`, `şikâyetçi` |
| expert panel | 11 | 105 | `expert`, `center or the panelist`, `expert panel`, `designated official`, `board`, `arbitral tribunal` … (+5) |
| registrant | 9 | 83 | `registrant`, `rights holder`, `holder` |
| you | 8 | 124 | `you`, `person`, `isnic`, `kaznic` |
| center | 7 | 150 | `we`, `center`, `committee`, `psrd`, `administrator`, `uçhs` |
| provider | 7 | 117 | `provider`, `dispute resolution provider`, `тужилац`, `complainant`, `i̇aa` |
| remedies available to a complainan | 7 | 7 | `remedies available to a complainant`, `remedies available to the complainant` |
| panel | 6 | 74 | `panel`, `panelist`, `arbiter or the panel`, `second level domain administrator` |
| we | 6 | 68 | `we`, `iedr`, `cira` |
| party | 6 | 28 | `party`, `parties` |
| selected provider | 6 | 6 | `selected provider`, `commencement of an administrative proceeding`, `arbitrator`, `both parties involved in the dispute over the assignment of the domain name`, `person consenting to serve as arbitrator` |
| registry | 5 | 70 | `registry`, `registrant`, `registrar and hkirc`, `регистрант` |
| decision | 5 | 13 | `decision`, `decisions under this policy`, `decision of the committee`, `saudinic`, `одлука о исправкама` |
| registrar or hkirc | 5 | 9 | `registrar or hkirc`, `if the designated official makes a decision`, `you or your duly authorised representative`, `licensed registrar or saudinic`, `us` |
| no mediation | 5 | 6 | `no mediation`, `other communications`, `hkirc`, `no informal mediation`, `alle übrigen verfahrensbezogenen mitteilungen in textform` |
| amendments to the rules | 5 | 6 | `this policy`, `amendments to the rules`, `domain rules`, `alle in diesem verfahrensreglement vorgesehenen mitteilungen`, `diğer maddeleri` |
| person or entity | 5 | 5 | `person or entity`, `third party` |
| communications under the regulatio | 5 | 5 | `complaint including any annexes`, `written communication to a party or a party's representative under this policy`, `communications under the regulations`, `application and the evidence annexed thereto`, `written communications and notices` |
| language of the proceeding | 5 | 5 | `there shall be no in-person hearing during the proceedings`, `communications`, `registrant is deemed as actually informed of the application`, `language of the proceeding`, `dieses verfahrensreglement` |
| секретаријат | 4 | 29 | `secretary general`, `секретаријат`, `authority`, `kurum` |
