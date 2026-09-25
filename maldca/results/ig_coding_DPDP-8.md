# IG 2.0 Core Coding — Section DPDP-8
_13 atomic statement(s) coded, 0 validation flag(s)._


## DPDP-8(1)

> (1) A Data Fiduciary shall, irrespective of any agreement to the contrary or failure of a Data Principal to carry out the duties provided under this Act, be responsible for complying with the provisions of this Act and the rules made thereunder in respect of any processing undertaken by it or on its behalf by a Data Processor.

**DPDP-8(1).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(be responsible for complying) Bdir(the provisions of this Act and the rules made thereunder) Bind(in respect of any processing undertaken by it or on its behalf by a Data Processor) Cac(irrespective of any agreement to the contrary or failure of a Data Principal to carry out the duties provided under this Act)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | be responsible for complying |
| Bdir | Direct Object | the provisions of this Act and the rules made thereunder |
| Bind | Indirect Object | in respect of any processing undertaken by it or on its behalf by a Data Processor |
| Cac | Context — Activation Condition | irrespective of any agreement to the contrary or failure of a Data Principal to carry out the duties provided under this Act |

_Context subtype: Cac: dom_

**Reasoning:** The statement is regulative because it prescribes an obligation on the Data Fiduciary to comply with the provisions of the Act. The deontic 'shall' indicates a mandatory requirement. The Cac clause 'irrespective of any agreement to the contrary or failure of a Data Principal to carry out the duties provided under this Act' is an activation condition that defines the scope of applicability, as it sets the context under which the obligation applies. The 'Bind' captures the scope of the compliance obligation, while 'Bdir' identifies the specific provisions that must be followed.

---

## DPDP-8(2)

> (2) A Data Fiduciary may engage, appoint, use or otherwise involve a Data Processor to process personal data on its behalf for any activity related to offering of goods or services to Data Principals only under a valid contract.

**DPDP-8(2).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(may) I(engage, appoint, use or otherwise involve) Bdir(a Data Processor to process personal data on its behalf) Bind(for any activity related to offering of goods or services to Data Principals) Cac(only under a valid contract)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | may |
| I | Aim | engage, appoint, use or otherwise involve |
| Bdir | Direct Object | a Data Processor to process personal data on its behalf |
| Bind | Indirect Object | for any activity related to offering of goods or services to Data Principals |
| Cac | Context — Activation Condition | only under a valid contract |

_Context subtype: Cac(tmp)_

**Reasoning:** The statement is regulative because it prescribes an action (engaging, appointing, using, or involving a Data Processor) with a deontic operator 'may', indicating permission. The context clause 'only under a valid contract' is an activation condition (Cac) because it gates the applicability of the statement — the action is only permitted if a valid contract exists. The 'Bind' captures the purpose of the action, while 'Bdir' captures the direct object of the action. No execution constraints (Cex) or consequences (O) are present.

---

## DPDP-8(3)

> (3) Where personal data processed by a Data Fiduciary is likely to be— (a) used to make a decision that affects the Data Principal; or (b) disclosed to another Data Fiduciary, the Data Fiduciary processing such personal data shall ensure its completeness, accuracy and consistency.

**Horizontal nesting:** DPDP-8(3).1

**DPDP-8(3).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(ensure) Bdir(its completeness, accuracy and consistency) Cac((a) used to make a decision that affects the Data Principal; or (b) disclosed to another Data Fiduciary)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | the Data Fiduciary |
| D | Deontic | shall |
| I | Aim | ensure |
| Bdir | Direct Object | its completeness, accuracy and consistency |
| Cac | Context — Activation Condition | (a) used to make a decision that affects the Data Principal; or (b) disclosed to another Data Fiduciary |

_Context subtype: pur_

**Reasoning:** The statement is regulative because it prescribes an action (ensure) for the Data Fiduciary under specific conditions. The Cac clause captures the conditional scenarios (a) and (b) that activate the statement. The deontic 'shall' indicates obligation. The statement does not constitute a new entity or redefine institutional features, so it is not constitutive. The Cac is a purpose-based condition, as it defines the scenarios under which the obligation applies.

---

## DPDP-8(4)

> (4) A Data Fiduciary shall implement appropriate technical and organisational measures to ensure effective observance of the provisions of this Act and the rules made thereunder.

**DPDP-8(4).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(implement) Bdir(appropriate technical and organisational measures) Cex(to ensure effective observance of the provisions of this Act and the rules made thereunder).`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | implement |
| Bdir | Direct Object | appropriate technical and organisational measures |

**Reasoning:** The statement is regulative because it prescribes an action (implementing measures) for a specific actor (Data Fiduciary) using a deontic operator (shall). The direct object is 'appropriate technical and organisational measures', and the execution constraint (Cex) includes the purpose clause 'to ensure effective observance of the provisions of this Act and the rules made thereunder', which qualifies how the action is carried out. There is no activation condition (Cac) because the statement applies generally, not under specific conditions.

---

## DPDP-8(5)

> (5) A Data Fiduciary shall protect personal data in its possession or under its control, including in respect of any processing undertaken by it or on its behalf by a Data Processor, by taking reasonable security safeguards to prevent personal data breach.

**DPDP-8(5).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(protect) Bdir(personal data in its possession or under its control, including in respect of any processing undertaken by it or on its behalf by a Data Processor) Cex(by taking reasonable security safeguards to prevent personal data breach)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | protect |
| Bdir | Direct Object | personal data in its possession or under its control, including in respect of any processing undertaken by it or on its behalf by a Data Processor |
| Cex | Context — Execution Constraint | by taking reasonable security safeguards to prevent personal data breach |

**Reasoning:** The statement is regulative because it prescribes an action (protect) for an actor (Data Fiduciary) using a deontic operator (shall). The direct object (Bdir) is 'personal data in its possession or under its control, including in respect of any processing undertaken by it or on its behalf by a Data Processor'. The execution constraint (Cex) is 'by taking reasonable security safeguards to prevent personal data breach', which qualifies how the action is carried out. There is no activation condition (Cac) because the statement applies generally, not under specific conditions.

---

## DPDP-8(6)

> (6) In the event of a personal data breach, the Data Fiduciary shall give the Board and each affected Data Principal, intimation of such breach in such form and manner as may be prescribed.

**DPDP-8(6).1** — _regulative_ (confidence: high)

`A(the Data Fiduciary) D(shall) I(give) Bdir(the Board and each affected Data Principal, intimation of such breach) Cac(In the event of a personal data breach) Cex(in such form and manner as may be prescribed)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | the Data Fiduciary |
| D | Deontic | shall |
| I | Aim | give |
| Bdir | Direct Object | the Board and each affected Data Principal, intimation of such breach |
| Cac | Context — Activation Condition | In the event of a personal data breach |
| Cex | Context — Execution Constraint | in such form and manner as may be prescribed |

_Context subtype: Cac=evt, Cex=met_

**Reasoning:** The statement is regulative because it prescribes an action (giving intimation) by the Data Fiduciary. The deontic 'shall' indicates obligation. The Cac is 'In the event of a personal data breach' because it is a discrete triggering event that activates the statement. The Cex is 'in such form and manner as may be prescribed' because it qualifies how the action is executed, not whether it applies. The Bdir includes both the Board and affected Data Principals as direct objects of the action.

---

## DPDP-8(7)

> (7) A Data Fiduciary shall, unless retention is necessary for compliance with any law for the time being in force,— (a) erase personal data, upon the Data Principal withdrawing her consent or as soon as it is reasonable to assume that the specified purpose is no longer being served, whichever is earlier; and (b) cause its Data Processor to erase any personal data that was made available by the Data Fiduciary for processing to such Data Processor.

**Horizontal nesting:** DPDP-8(7).1 AND DPDP-8(7).2

**DPDP-8(7).1** — _regulative_ (confidence: high)

`A(A Data Fiduciary) D(shall) I(erase) Bdir(personal data) Cac(unless retention is necessary for compliance with any law for the time being in force) Cex(upon the Data Principal withdrawing her consent or as soon as it is reasonable to assume that the specified purpose is no longer being served, whichever is earlier)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | erase personal data |
| Bdir | Direct Object | personal data |
| Cac | Context — Activation Condition | unless retention is necessary for compliance with any law for the time being in force |
| Cex | Context — Execution Constraint | upon the Data Principal withdrawing her consent or as soon as it is reasonable to assume that the specified purpose is no longer being served, whichever is earlier |

**Reasoning:** The statement is regulative because it prescribes an action (erasure of personal data) by a Data Fiduciary. The deontic 'shall' indicates obligation. The Cac is 'unless retention is necessary for compliance with any law for the time being in force' because it gates the applicability of the statement. The Cex is the condition under which the erasure must occur, specifying the timing. The statement is not constitutive, as it does not define or parameterize an institutional entity or function.

**DPDP-8(7).2** — _regulative_ (confidence: high)

`A(A Data Fiduciary) D(shall) I(cause its Data Processor to erase any personal data) Bdir(any personal data) Cac(unless retention is necessary for compliance with any law for the time being in force) Cex(that was made available by the Data Fiduciary for processing to such Data Processor)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | cause its Data Processor to erase any personal data |
| Bdir | Direct Object | any personal data |
| Cac | Context — Activation Condition | unless retention is necessary for compliance with any law for the time being in force |
| Cex | Context — Execution Constraint | that was made available by the Data Fiduciary for processing to such Data Processor |

**Reasoning:** This is a regulative statement as it compels a Data Fiduciary to cause its Data Processor to erase personal data. The deontic 'shall' indicates obligation. The Cac is the same as in the first statement, as it applies to both parts of the clause. The Cex specifies the type of data to be erased, which qualifies the execution of the action. The statement is not constitutive, as it does not define or parameterize an institutional entity or function.

---

## DPDP-8(8)

> (8) The purpose referred to in clause (a) of sub-section (7) shall be deemed to no longer be served, if the Data Principal does not— (a) approach the Data Fiduciary for the performance of the specified purpose; and (b) exercise any of her rights in relation to such processing, for such time period as may be prescribed, and different time periods may be prescribed for different classes of Data Fiduciaries and for different purposes.

**Horizontal nesting:** DPDP-8(8).1 AND DPDP-8(8).2

**DPDP-8(8).1** — _regulative_ (confidence: high)

`A(The Data Principal) D(shall be deemed to no longer be served) I(no longer be served) Cac(if the Data Principal does not— (a) approach the Data Fiduciary for the performance of the specified purpose) Cex(for such time period as may be prescribed, and different time periods may be prescribed for different classes of Data Fiduciaries and for different purposes)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | The Data Principal |
| D | Deontic | shall be deemed to no longer be served |
| I | Aim | no longer be served |
| Cac | Context — Activation Condition | if the Data Principal does not— (a) approach the Data Fiduciary for the performance of the specified purpose |
| Cex | Context — Execution Constraint | for such time period as may be prescribed, and different time periods may be prescribed for different classes of Data Fiduciaries and for different purposes |

**Reasoning:** The statement is regulative because it prescribes a consequence (the purpose being deemed no longer served) based on the Data Principal's inaction. The Cac is the conditional clause 'if the Data Principal does not— (a) approach the Data Fiduciary for the performance of the specified purpose', which activates the statement. The Cex is the time-related qualifier 'for such time period as may be prescribed...'.

**DPDP-8(8).2** — _regulative_ (confidence: high)

`A(The Data Principal) D(shall be deemed to no longer be served) I(no longer be served) Cac(if the Data Principal does not— (b) exercise any of her rights in relation to such processing) Cex(for such time period as may be prescribed, and different time periods may be prescribed for different classes of Data Fiduciaries and for different purposes)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | The Data Principal |
| D | Deontic | shall be deemed to no longer be served |
| I | Aim | no longer be served |
| Cac | Context — Activation Condition | if the Data Principal does not— (b) exercise any of her rights in relation to such processing |
| Cex | Context — Execution Constraint | for such time period as may be prescribed, and different time periods may be prescribed for different classes of Data Fiduciaries and for different purposes |

**Reasoning:** This is a second regulative statement that is horizontally nested with the first. It shares the same deontic and consequence components but has a different activation condition (the Data Principal not exercising her rights). The Cex is the same as in the first statement, as it qualifies the execution of the consequence.

---

## DPDP-8(9)

> (9) A Data Fiduciary shall publish, in such manner as may be prescribed, the business contact information of a Data Protection Officer, if applicable, or a person who is able to answer on behalf of the Data Fiduciary, the questions, if any, raised by the Data Principal about the processing of her personal data.

**DPDP-8(9).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(publish) Bdir(the business contact information of a Data Protection Officer, if applicable, or a person who is able to answer on behalf of the Data Fiduciary, the questions, if any, raised by the Data Principal about the processing of her personal data) Cac(if applicable) Cex(in such manner as may be prescribed)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | publish |
| Bdir | Direct Object | the business contact information of a Data Protection Officer, if applicable, or a person who is able to answer on behalf of the Data Fiduciary, the questions, if any, raised by the Data Principal about the processing of her personal data |
| Cac | Context — Activation Condition | if applicable |
| Cex | Context — Execution Constraint | in such manner as may be prescribed |

_Context subtype: Cac=prc, Cex=met_

**Reasoning:** The statement is regulative because it prescribes an action (publish) for an actor (Data Fiduciary) using a deontic operator (shall). The direct object (Bdir) includes the information to be published, with a conditional clause (if applicable) treated as an activation condition (Cac) because it gates the applicability of the statement. The phrase 'in such manner as may be prescribed' is an execution constraint (Cex) as it qualifies how the action is performed, not whether it applies. The statement does not contain constitutive elements, so it is not hybrid or constitutive.

---

## DPDP-8(10)

> (10) A Data Fiduciary shall establish an effective mechanism to redress the grievances of Data Principals.

**DPDP-8(10).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall) I(establish) Bdir(an effective mechanism to redress the grievances of Data Principals)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall |
| I | Aim | establish |
| Bdir | Direct Object | an effective mechanism to redress the grievances of Data Principals |

**Reasoning:** The statement is clearly regulative as it prescribes an action ('shall establish') for a specific actor ('A Data Fiduciary'). The Aim is 'establish', and the direct object is 'an effective mechanism to redress the grievances of Data Principals'. There are no context clauses or consequences, so Cac, Cex, and O are null. The statement does not define or constitute an entity, so it is not constitutive.

---

## DPDP-8(11)

> (11) For the purposes of this section, it is hereby clarified that a Data Principal shall be considered as not having approached the Data Fiduciary for the performance of the specified purpose, in any period during which she has not initiated contact with the Data Fiduciary for such performance, in person or by way of communication in electronic or physical form.

**DPDP-8(11).1** — _constitutive_ (confidence: high)

`E(a Data Principal) F(is hereby clarified that ... shall be considered as not having approached the Data Fiduciary for the performance of the specified purpose) P(in any period during which she has not initiated contact with the Data Fiduciary for such performance, in person or by way of communication in electronic or physical form) M(is hereby clarified)`

| Symbol | Component | Text |
|---|---|---|
| E | Constituted Entity | a Data Principal |
| F | Constitutive Function | is hereby clarified that ... shall be considered as not having approached the Data Fiduciary for the performance of the specified purpose |
| P | Constituting Properties | in any period during which she has not initiated contact with the Data Fiduciary for such performance, in person or by way of communication in electronic or physical form |
| M | Modal | is hereby clarified |

**Reasoning:** The statement is constitutive because it defines a condition under which a Data Principal is considered as not having approached the Data Fiduciary. The function (F) is 'is hereby clarified that ... shall be considered as not having approached the Data Fiduciary for the performance of the specified purpose', and the properties (P) describe the condition under which this status applies. The modal (M) is 'is hereby clarified', indicating the constitutive nature of the statement. There is no activation or execution context (Cac/Cex) because the statement is a general definition, not conditional on an event or constrained by a qualifier.

---
