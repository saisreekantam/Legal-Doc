# Tier 1 — actor normalization and Cac in comparison

Same fixed protocol as Experiment 1: same cached codings, same embedding model, same clustering procedure, same evaluation pairs. No new inference.

## Best union AUC by (key × actor normalization), Cac off

| Key | actor=none | actor=lexical | actor=functional | actor=hybrid |
|---|---|---|---|---|
| `I+Bdir` | 0.812 | 0.811 | 0.810 | 0.804 |
| `A+I+Bdir` | 0.796 | 0.797 | 0.801 | 0.800 |
| `A+D+Cac+I` | 0.835 | 0.835 | 0.838 | 0.837 |

## Best conformity AUC by (key × actor normalization), Cac off

| Key | actor=none | actor=lexical | actor=functional | actor=hybrid |
|---|---|---|---|---|
| `I+Bdir` | 0.890 | 0.890 | 0.890 | 0.880 |
| `A+I+Bdir` | 0.965 | 0.970 | 0.950 | 0.960 |
| `A+D+Cac+I` | 0.920 | 0.900 | 0.940 | 0.920 |

## Effect of Cac in comparison (best cell per key × actor variant)

| Key | actor norm | AUC (Cac off) | AUC (Cac on) | Δ | conf (off) | conf (on) |
|---|---|---|---|---|---|---|
| `I+Bdir` | none | 0.812 | 0.799 | -0.013 | 0.890 | 0.860 |
| `I+Bdir` | lexical | 0.811 | 0.797 | -0.013 | 0.890 | 0.860 |
| `I+Bdir` | functional | 0.810 | 0.797 | -0.014 | 0.890 | 0.850 |
| `I+Bdir` | hybrid | 0.804 | 0.791 | -0.014 | 0.880 | 0.860 |
| `A+I+Bdir` | none | 0.796 | 0.799 | +0.003 | 0.910 | 0.930 |
| `A+I+Bdir` | lexical | 0.797 | 0.799 | +0.002 | 0.910 | 0.930 |
| `A+I+Bdir` | functional | 0.801 | 0.803 | +0.002 | 0.900 | 0.930 |
| `A+I+Bdir` | hybrid | 0.800 | 0.803 | +0.003 | 0.910 | 0.930 |
| `A+D+Cac+I` | none | 0.835 | 0.833 | -0.002 | 0.920 | 0.940 |
| `A+D+Cac+I` | lexical | 0.835 | 0.833 | -0.002 | 0.900 | 0.940 |
| `A+D+Cac+I` | functional | 0.838 | 0.836 | -0.002 | 0.940 | 0.940 |
| `A+D+Cac+I` | hybrid | 0.837 | 0.835 | -0.001 | 0.920 | 0.940 |

## Best overall cell

`A+D+Cac+I` · actor=functional · Cac=False · d=0.65 → **AUC 0.838**, conformity 0.940, 65 dimensions, mean doc freq 8.82.

## Induced roles — lexical

Induced roles (lexical): 219 from 928 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| complainant | 22 | 209 | `complainant`, `complaint`, `complaints`, `applicant`, `joint complainants`, `complainants` … (+12) |
| party | 20 | 136 | `party`, `parties`, `either party`, `neither party`, `no party`, `other party` … (+26) |
| registrant | 17 | 193 | `registrant`, `registrar`, `registrants`, `registry`, `concerned registrar(s)`, `change of registrant` … (+12) |
| we | 15 | 195 | `we`, `it`, `you`, `a`, `they`, `he` … (+3) |
| provider | 14 | 132 | `provider`, `sender`, `selected provider`, `submitter`, `that provider`, `addressee` … (+4) |
| decision | 14 | 39 | `decision`, `decisions`, `summary decision`, `appeal decisions`, `decision rendered as a result of our referral`, `panelist's decision` … (+15) |
| this policy | 13 | 41 | `decisions under this policy`, `this policy`, `these rules`, `provisions of this policy`, `matters not addressed by this policy`, `proceedings under the policy and these rules` … (+17) |
| complainant or the registrant | 13 | 22 | `you or the complainant`, `registrant or the complainant`, `either you or the complainant`, `communication to the provider or the panel`, `panel (or the provider)`, `provider nor a panellist` … (+12) |
| panel | 11 | 82 | `panel`, `panelist`, `board`, `panellist`, `that panellist` |
| response | 11 | 70 | `respondent`, `response`, `response to the complaint`, `reply by the complainant`, `appeal response`, `dispute and the response` … (+2) |
| parties and the parties' represent | 11 | 17 | `no party or anyone acting on its behalf`, `parties and the expert`, `neither a party nor any person acting on behalf of a party`, `party or parties instructed by the center`, `parties and their representatives`, `office or the parties or registry` … (+9) |
| domain name | 10 | 32 | `domain name`, `domain name licences`, `domain regulation`, `domain names in pair`, `registration of a domain`, `domain names` … (+12) |
| dispute | 9 | 14 | `dispute`, `applicable disputes`, `dissenting opinion`, `dissenting opinions`, `objections`, `усмена расправа` … (+2) |
| поступак за решавање спорова | 8 | 35 | `mediation process`, `dispute resolution provider`, `procedures for dispute resolution`, `dispute resolution proceedings`, `settlement agreement`, `dispute resolution case` … (+8) |
| fees charged by a provider | 8 | 10 | `fees charged by a provider`, `fees charged by the .in registry`, `fees charged by the provider`, `накнада за рад арбитара`, `hakem ücretleri`, `arbitrator's fees` |
| person or entity | 8 | 10 | `person or entity`, `person`, `more than one person or entity`, `person in (1)` |
| request for appeal | 7 | 16 | `statement of intention to appeal`, `appeal notice`, `removal application`, `request for appeal`, `request for renewal`, `application for mediation` … (+3) |
| communications | 7 | 15 | `communications`, `communication`, `e-mail communications`, `communication to the center`, `other communications` |
| communication between a party and  | 7 | 13 | `communication between a party and the expert`, `disputes arising between a registrant and another party`, `communications between parties and the expert panel`, `expert panel's communications to one party`, `dispute resolution provider's communications to one party`, `communications between parties and the expert panel or dispute resolution provider` … (+7) |
| remedies available to a complainan | 7 | 7 | `remedies available to a complainant`, `remedies available to the complainant` |

## Induced roles — functional

Induced roles (functional): 323 from 889 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| committee | 24 | 1091 | `complainant`, `registrant`, `we`, `you`, `provider`, `respondent` … (+55) |
| person or entity | 11 | 22 | `person or entity`, `selected provider`, `commencement of an administrative proceeding`, `version of these rules in effect at the time of the submission of the complaint to the provider`, `registrant`, `center or` … (+7) |
| alle übrigen verfahrensbezogenen m | 10 | 20 | `no mediation`, `no in person hearings (including hearings by conference call`, `written phase of the procedure`, `there shall be no in-person hearing during the proceedings`, `other communications`, `if no method is selected` … (+13) |
| remedies available to a complainan | 10 | 17 | `remedies available to a complainant`, `remedies available to the complainant`, `registrar or hkirc`, `if the designated official makes a decision`, `you or your duly authorised representative`, `licensed registrar or saudinic` … (+2) |
| three adjudicators | 9 | 29 | `dissenting opinion`, `decision`, `panel`, `dissenting opinions`, `decisions under this policy`, `eif` … (+10) |
| communications under the regulatio | 9 | 17 | `complaint including any annexes`, `response including any annexes`, `written communication to a party or a party's representative under this policy`, `communications under the regulations`, `and all notices and evidence to be submitted on the basis of the rules`, `application and the evidence annexed thereto` … (+7) |
| сви спорови поводом регистрације . | 9 | 11 | `complaint`, `disputes arising between a registrant and another party`, `supplementary rules`, `government of india`, `communications and information technology regulatory authority`, `cst` … (+4) |
| arbitration panel | 8 | 10 | `panel`, `non-exhaustive list of factors`, `of the following circumstances`, `arbitration panel`, `re-assignment procedure`, `following circumstances` … (+1) |
| proceedings | 7 | 14 | `communication`, `proceedings`, `поступак за решавање спора`, `dispute and the response`, `das verfahren`, `communications` |
| kurumca sonlandırılan uçhs ve hake | 7 | 12 | `this policy`, `these rules`, `administration charges already paid`, `procedure of the later application`, `fees paid to the committee by the submitters of the subsequent applications`, `costs as may be deemed fit` … (+5) |
| fees charged by the provider | 7 | 10 | `fees charged by a provider`, `no action`, `fees charged by the .in registry`, `it`, `fees charged by the provider`, `communications between a party and the adjudicator` … (+2) |
| amendments to the rules | 6 | 11 | `this policy`, `amendments to the rules`, `same rules apply to transfer as to registration of new domains`, `service in another form`, `domain rules`, `alle in diesem verfahrensreglement vorgesehenen mitteilungen` … (+3) |
| and all determinations normally ma | 6 | 10 | `communications between parties and the expert panel or dispute resolution provider`, `new information`, `request`, `dispute`, `time limits binding on the parties during the course of the mediation proceeding`, `arbiter` … (+2) |
| registrant | 6 | 9 | `your sole remedy`, `registrant`, `registry`, `complainant`, `civil action`, `trademark` … (+1) |
| panellist | 6 | 8 | `panellist`, `experts`, `чланови арбитражног већа`, `adjudicators on the appeal panel`, `schlichter und experten`, `hakemler` |
| other disputes or litigation betwe | 5 | 9 | `most types of trademark-based domain-name disputes`, `registrant or the complainant`, `either party`, `you or the complainant`, `other disputes or litigation between you and any third party (other than us)`, `other disputes` … (+2) |
| unless otherwise specified in thes | 5 | 9 | `complaint`, `unless otherwise specified in these rules or as otherwise determined by the expert panel`, `application for mediation`, `dispute`, `registrant's domain name`, `hakem veya hakem heyetinin` |
| testimony of the witness submitted | 5 | 7 | `no fees already paid`, `board`, `testimony of the witness submitted in this form`, `awards and settlements`, `арбитри`, `heyette yer alan hakemlerin ikisi` … (+1) |
| alle nach diesem verfahrensregleme | 5 | 6 | `decisions under this policy`, `dispute resolution case`, `award or other ruling ending the proceeding`, `alle nach diesem verfahrensreglement ergangenen entscheide`, `namen und persönliche angaben der parteien`, `bu uçhs'lerin ismi ile iletişim bilgileri` |
| this administrative panel | 5 | 6 | `this administrative panel`, `members of the committee`, `registrant or the complainant`, `person`, `either you or the complainant`, `neither we nor the registrar` |

## Induced roles — hybrid

Induced roles (hybrid): 418 from 928 (document, actor) units.

| Role | Docs | Stmts | Surface forms merged |
|---|---|---|---|
| provider | 24 | 1040 | `complainant`, `registrant`, `we`, `respondent`, `you`, `provider` … (+45) |
| party | 10 | 65 | `party`, `parties`, `no party` |
| three adjudicators | 10 | 29 | `dissenting opinion`, `decision`, `dissenting opinions`, `decisions under this policy`, `eif`, `committee member appointed by the committee` … (+11) |
| other communications | 7 | 13 | `no mediation`, `no in person hearings (including hearings by conference call`, `there shall be no in-person hearing during the proceedings`, `other communications`, `if no method is selected`, `communications between parties and the expert panel` … (+6) |
| remedies available to a complainan | 7 | 7 | `remedies available to a complainant`, `remedies available to the complainant` |
| communication | 6 | 11 | `communication`, `proceedings`, `поступак за решавање спора`, `dispute and the response`, `das verfahren` |
| amendments to the rules | 6 | 10 | `this policy`, `amendments to the rules`, `same rules apply to transfer as to registration of new domains`, `domain rules`, `alle in diesem verfahrensreglement vorgesehenen mitteilungen`, `änderungen` … (+2) |
| panel | 6 | 8 | `panel`, `non-exhaustive list of factors`, `of the following circumstances`, `arbitration panel`, `following circumstances` |
| selected provider | 6 | 8 | `person or entity`, `selected provider`, `commencement of an administrative proceeding`, `arbitrator`, `both parties involved in the dispute over the assignment of the domain name`, `person consenting to serve as arbitrator` |
| application and the evidence annex | 6 | 8 | `complaint including any annexes`, `response including any annexes`, `written communication to a party or a party's representative under this policy`, `communications under the regulations`, `and all notices and evidence to be submitted on the basis of the rules`, `application and the evidence annexed thereto` … (+2) |
| hakem veya hakem heyeti | 5 | 28 | `registrar and hkirc`, `board`, `second level domain administrator`, `der experte`, `hakem veya hakem heyeti`, `hakem ya da hakem heyeti` |
| response | 5 | 18 | `response`, `notice`, `following` |
| registrar or hkirc | 5 | 10 | `registrar or hkirc`, `neither the registrar nor hkirc`, `if the designated official makes a decision`, `you or your duly authorised representative`, `licensed registrar or saudinic`, `neither the registrar nor we` |
| complaints | 5 | 9 | `complaints`, `petition`, `request`, `тужба` |
| neither we nor our directors | 5 | 8 | `neither we nor our directors`, `provider nor a panellist`, `parties and us`, `existence`, `registrants`, `no amendment` … (+1) |
| version of these rules in effect a | 5 | 7 | `version of these rules in effect at the time of the submission of the complaint to the provider`, `such amendment or replacement`, `it`, `rules`, `these rules` |
| arbiter | 5 | 7 | `new information`, `time limits binding on the parties during the course of the mediation proceeding`, `arbiter`, `third`, `üçüncü hakem`, `and all determinations normally made by the dispute provider under the commercial arbitration rules` |
| mandatory administrative proceedin | 5 | 6 | `mandatory administrative proceeding requirements set forth in paragraph 4`, `operation of the drs`, `mandatory administrative proceeding requirements set forth in section 6` |
| registrant or the complainant | 5 | 6 | `this administrative panel`, `members of the committee`, `registrant or the complainant`, `person`, `either you or the complainant`, `neither we nor the registrar` |
| fees charged by the provider | 5 | 5 | `fees charged by a provider`, `fees charged by the .in registry`, `fees charged by the provider` |
