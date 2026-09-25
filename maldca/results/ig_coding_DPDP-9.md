# IG 2.0 Core Coding — Section DPDP-9
_5 atomic statement(s) coded, 0 validation flag(s)._


## DPDP-9(1)

> (1) The Data Fiduciary shall, before processing any personal data of a child or a person with disability who has a lawful guardian, obtain verifiable consent of the parent of such child or the lawful guardian, as the case may be, in such manner as may be prescribed.

**DPDP-9(1).1** — _regulative_ (confidence: high)

`A(The Data Fiduciary) D(shall) I(obtain verifiable consent) Bdir(of the parent of such child or the lawful guardian, as the case may be) Bind(of the child or a person with disability who has a lawful guardian) Cac(before processing any personal data) Cex(in such manner as may be prescribed)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | The Data Fiduciary |
| D | Deontic | shall |
| I | Aim | obtain verifiable consent |
| Bdir | Direct Object | of the parent of such child or the lawful guardian, as the case may be |
| Bind | Indirect Object | of the child or a person with disability who has a lawful guardian |
| Cac | Context — Activation Condition | before processing any personal data |
| Cex | Context — Execution Constraint | in such manner as may be prescribed |

_Context subtype: Cac=tmp, Cex=met_

**Reasoning:** The statement is regulative because it prescribes an action (obtaining verifiable consent) for a specific actor (the Data Fiduciary) using a deontic operator (shall). The Cac is 'before processing any personal data' because it activates the statement as a whole by setting a temporal condition. The Cex is 'in such manner as may be prescribed' because it qualifies how the action is executed, not whether it applies. The statement does not contain any constitutive elements, so it is not hybrid or constitutive.

---

## DPDP-9(2)

> (2) A Data Fiduciary shall not undertake such processing of personal data that is likely to cause any detrimental effect on the well-being of a child.

**DPDP-9(2).1** — _regulative_ (confidence: high)

`A(Data Fiduciary) D(shall not) I(undertake such processing of personal data) Bdir(that is likely to cause any detrimental effect on the well-being of a child)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall not |
| I | Aim | undertake such processing of personal data |
| Bdir | Direct Object | that is likely to cause any detrimental effect on the well-being of a child |

**Reasoning:** The statement is regulative because it prescribes an action (or lack thereof) for an actor (A Data Fiduciary) using a deontic operator (shall not). The Aim is 'undertake such processing of personal data', and the direct object is 'that is likely to cause any detrimental effect on the well-being of a child'. There is no explicit context clause that qualifies or activates the statement, so Cac and Cex are null. The statement does not contain any consequences (O) or constitutive elements, so it is not hybrid or constitutive.

---

## DPDP-9(3)

> (3) A Data Fiduciary shall not undertake tracking or behavioural monitoring of children or targeted advertising directed at children.

**DPDP-9(3).1** — _regulative_ (confidence: high)

`A(A Data Fiduciary) D(shall not) I(undertake) Bdir(tracking or behavioural monitoring of children or targeted advertising directed at children)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | A Data Fiduciary |
| D | Deontic | shall not |
| I | Aim | undertake |
| Bdir | Direct Object | tracking or behavioural monitoring of children or targeted advertising directed at children |

**Reasoning:** The statement is regulative because it prescribes an action (or lack thereof) for an actor (A Data Fiduciary) using a deontic operator (shall not). The Aim is 'undertake', and the direct object is 'tracking or behavioural monitoring of children or targeted advertising directed at children'. There is no context clause that qualifies or activates the statement, so Cac and Cex are null. The statement does not contain any constitutive elements, so it is not constitutive or hybrid.

---

## DPDP-9(4)

> (4) The provisions of sub-sections (1) and (3) shall not be applicable to processing of personal data of a child by such classes of Data Fiduciaries or for such purposes, and subject to such conditions, as may be prescribed.

**Cross-references:** 9(1), 9(3)  (_relation: exception_)

**DPDP-9(4).1** — _constitutive_ (confidence: high)

`E(the provisions of sub-sections (1) and (3)) F(shall not be applicable) P(to processing of personal data of a child by such classes of Data Fiduciaries or for such purposes, and subject to such conditions, as may be prescribed)`

| Symbol | Component | Text |
|---|---|---|
| E | Constituted Entity | the provisions of sub-sections (1) and (3) |
| F | Constitutive Function | shall not be applicable |
| P | Constituting Properties | to processing of personal data of a child by such classes of Data Fiduciaries or for such purposes, and subject to such conditions, as may be prescribed |

**Reasoning:** The statement is constitutive because it defines the scope and applicability of other provisions (sub-sections (1) and (3)) by stating under what conditions they do not apply. The 'shall not be applicable' is the constitutive function (F), and the conditions under which this applies are captured in P. There is no deontic or modal operator that would make this regulative. The cross-reference to sub-sections (1) and (3) is correctly identified as an exception, and the statement is clearly a single atomic statement.

---

## DPDP-9(5)

> (5) The Central Government may, if satisfied that a Data Fiduciary has ensured that its processing of personal data of children is done in a manner that is verifiably safe, notify for such processing by such Data Fiduciary the age above which that Data Fiduciary shall be exempt from the applicability of all or any of the obligations under sub-sections (1) and (3) in respect of processing by that Data Fiduciary as the notification may specify.

**Cross-references:** 9(1), 9(3)  (_relation: exception_)

**DPDP-9(5).1** — _regulative_ (confidence: high)

`A(The Central Government) D(may) I(notify) Bdir(for such processing by such Data Fiduciary the age above which that Data Fiduciary shall be exempt from the applicability of all or any of the obligations under sub-sections (1) and (3) in respect of processing by that Data Fiduciary as the notification may specify) Cac(if satisfied that a Data Fiduciary has ensured that its processing of personal data of children is done in a manner that is verifiably safe)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | The Central Government |
| D | Deontic | may |
| I | Aim | notify |
| Bdir | Direct Object | for such processing by such Data Fiduciary the age above which that Data Fiduciary shall be exempt from the applicability of all or any of the obligations under sub-sections (1) and (3) in respect of processing by that Data Fiduciary as the notification may specify |
| Cac | Context — Activation Condition | if satisfied that a Data Fiduciary has ensured that its processing of personal data of children is done in a manner that is verifiably safe |

_Context subtype: Cac: ste_

**Reasoning:** The statement is regulative because it prescribes an action (notify) by the Central Government, with a deontic operator 'may'. The Cac clause is an activation condition ('if satisfied...') that triggers the statement. The Bdir captures the object of the notification, which includes the exemption from obligations under sub-sections (1) and (3). The cross-reference to sub-sections (1) and (3) is correctly identified as an exception.

---
