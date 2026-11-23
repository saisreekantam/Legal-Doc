# IG 2.0 Core Coding — Section ITA-79
_6 atomic statement(s) coded, 5 validation flag(s)._


## ITA-79(1)

> (1) Notwithstanding anything contained in any law for the time being in force but subject to the provisions of sub-sections (2) and (3), an intermediary shall not be liable for any third party information, data, or communication link made available or hosted by him.

**Cross-references:** ITA-79(2), ITA-79(3)  (_relation: exception_)

**ITA-79(1).1** — _regulative_ (confidence: high)

`A(an intermediary) D(shall not) I(be liable) Bdir(for any third party information, data, or communication link made available or hosted by him) Cac(Notwithstanding anything contained in any law for the time being in force but subject to the provisions of sub-sections (2) and (3))`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | an intermediary |
| D | Deontic | shall not |
| I | Aim | be liable |
| Bdir | Direct Object | for any third party information, data, or communication link made available or hosted by him |
| Cac | Context — Activation Condition | Notwithstanding anything contained in any law for the time being in force but subject to the provisions of sub-sections (2) and (3) |

_Context subtype: tmp_

**Reasoning:** The statement is regulative because it prescribes an action (or inaction) for an actor ('an intermediary') using a deontic ('shall not'). The Cac clause is identified as a temporal and procedural context that activates the statement, as it sets the scope and exceptions under which the statement applies. The direct object ('for any third party information...') is clearly specified, and no consequence or further constraint is attached.

---

## ITA-79(2)

> (2) The provisions of sub-section (1) shall apply if– (a) the function of the intermediary is limited to providing access to a communication system over which information made available by third parties is transmitted or temporarily stored or hosted; or (b) the intermediary does not– (i) initiate the transmission, (ii) select the receiver of the transmission, and (iii) select or modify the information contained in the transmission; (c) the intermediary observes due diligence while discharging his duties under this Act and also observes such other guidelines as the Central Government may prescribe in this behalf.

**Cross-references:** ITA-79(1)  (_relation: definition_reference_)

**Horizontal nesting:** ITA-79(2).1 AND ITA-79(2).2 AND ITA-79(2).3

**ITA-79(2).1** — _regulative_ (confidence: high)

`Cac((a) the function of the intermediary is limited to providing access to a communication system over which information made available by third parties is transmitted or temporarily stored or hosted)`

| Symbol | Component | Text |
|---|---|---|
| Cac | Context — Activation Condition | (a) the function of the intermediary is limited to providing access to a communication system over which information made available by third parties is transmitted or temporarily stored or hosted |

_Context subtype: tmp_

**Reasoning:** This clause is a conditional activation (Cac) that qualifies the applicability of the provisions of sub-section (1). It does not prescribe an action or define an entity, so it is not regulative or constitutive on its own. The clause is part of a larger conditional structure that activates the provisions of sub-section (1) under specific conditions.

**ITA-79(2).2** — _regulative_ (confidence: high)

`Cac((b) the intermediary does not– (i) initiate the transmission, (ii) select the receiver of the transmission, and (iii) select or modify the information contained in the transmission)`

| Symbol | Component | Text |
|---|---|---|
| Cac | Context — Activation Condition | (b) the intermediary does not– (i) initiate the transmission, (ii) select the receiver of the transmission, and (iii) select or modify the information contained in the transmission |

_Context subtype: tmp_

**Reasoning:** This clause is another conditional activation (Cac) that qualifies the applicability of the provisions of sub-section (1). It is structured as a list of conditions that must not be met for the provisions to apply. It is not a regulative or constitutive statement on its own but functions as a gate to the activation of the referenced provision.

**ITA-79(2).3** — _regulative_ (confidence: high)

`Cac((c) the intermediary observes due diligence while discharging his duties under this Act and also observes such other guidelines as the Central Government may prescribe in this behalf)`

| Symbol | Component | Text |
|---|---|---|
| Cac | Context — Activation Condition | (c) the intermediary observes due diligence while discharging his duties under this Act and also observes such other guidelines as the Central Government may prescribe in this behalf |

_Context subtype: tmp_

**Reasoning:** This clause is a third conditional activation (Cac) that qualifies the applicability of the provisions of sub-section (1). It outlines a requirement that must be met for the provisions to apply. It is not a regulative or constitutive statement on its own but functions as a gate to the activation of the referenced provision.

**Validation flags:**
- ITA-79(2).1: missing_necessary_component ['A', 'D', 'I']
- ITA-79(2).2: missing_necessary_component ['A', 'D', 'I']
- ITA-79(2).3: missing_necessary_component ['A', 'D', 'I']

---

## ITA-79(3)

> (3) The provisions of sub-section (1) shall not apply if– (a) the intermediary has conspired or abetted or aided or induced, whether by threats or promise or otherwise in the commission of the unlawful act; (b) upon receiving actual knowledge, or on being notified by the appropriate Government or its agency that any information, data or communication link residing in or connected to a computer resource controlled by the intermediary is being used to commit the unlawful act, the intermediary fails to expeditiously remove or disable access to that material on that resource without vitiating the evidence in any manner.

Explanation.–For the purposes of this section, the expression "third party information" means any information dealt with by an intermediary in his capacity as an intermediary.

**Cross-references:** ITA-79(1)  (_relation: exception_)

**Horizontal nesting:** ITA-79(3).1 AND ITA-79(3).2

**ITA-79(3).1** — _regulative_ (confidence: high)

`D(shall not) I(apply) Bdir(the provisions of sub-section (1)) Cac((a) the intermediary has conspired or abetted or aided or induced, whether by threats or promise or otherwise in the commission of the unlawful act)`

| Symbol | Component | Text |
|---|---|---|
| D | Deontic | shall not |
| I | Aim | apply |
| Bdir | Direct Object | the provisions of sub-section (1) |
| Cac | Context — Activation Condition | (a) the intermediary has conspired or abetted or aided or induced, whether by threats or promise or otherwise in the commission of the unlawful act |

_Context subtype: ste_

**Reasoning:** The statement is regulative because it uses the deontic 'shall not' to prohibit the application of sub-section (1) under a specific condition. The condition in (a) is treated as an activation condition (Cac) because it gates whether the statement applies at all. The statement does not involve constitutive elements such as defining or creating an entity or function.

**ITA-79(3).2** — _regulative_ (confidence: high)

`D(shall not) I(apply) Bdir(the provisions of sub-section (1)) Cac((b) upon receiving actual knowledge, or on being notified by the appropriate Government or its agency that any information, data or communication link residing in or connected to a computer resource controlled by the intermediary is being used to commit the unlawful act, the intermediary fails to expeditiously remove or disable access to that material on that resource without vitiating the evidence in any manner)`

| Symbol | Component | Text |
|---|---|---|
| D | Deontic | shall not |
| I | Aim | apply |
| Bdir | Direct Object | the provisions of sub-section (1) |
| Cac | Context — Activation Condition | (b) upon receiving actual knowledge, or on being notified by the appropriate Government or its agency that any information, data or communication link residing in or connected to a computer resource controlled by the intermediary is being used to commit the unlawful act, the intermediary fails to expeditiously remove or disable access to that material on that resource without vitiating the evidence in any manner |

_Context subtype: prc_

**Reasoning:** This is a regulative statement with the same structure as the first part. The condition in (b) is treated as an activation condition (Cac) because it determines whether the statement applies. The clause is procedural in nature (prc) as it describes the steps the intermediary must take upon receiving knowledge.

**Validation flags:**
- ITA-79(3).1: missing_necessary_component ['A']
- ITA-79(3).2: missing_necessary_component ['A']

---
