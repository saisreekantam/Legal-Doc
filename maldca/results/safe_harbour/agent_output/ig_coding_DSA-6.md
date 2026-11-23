# IG 2.0 Core Coding — Section DSA-6
_5 atomic statement(s) coded, 1 validation flag(s)._


## DSA-6(1)

> (1) Where an information society service is provided that consists of the storage of information provided by a recipient of the service, the service provider shall not be liable for the information stored at the request of a recipient of the service, on condition that the provider: (a) does not have actual knowledge of illegal activity or illegal content and, as regards claims for damages, is not aware of facts or circumstances from which the illegal activity or illegal content is apparent; or (b) upon obtaining such knowledge or awareness, acts expeditiously to remove or to disable access to the illegal content.

**Horizontal nesting:** DSA-6(1).1 AND DSA-6(1).2

**DSA-6(1).1** — _regulative_ (confidence: high)

`A(the service provider) D(shall not be liable) I(be liable) Bdir(for the information stored at the request of a recipient of the service) Cac(Where an information society service is provided that consists of the storage of information provided by a recipient of the service) Cex(on condition that the provider: (a) does not have actual knowledge of illegal activity or illegal content and, as regards claims for damages, is not aware of facts or circumstances from which the illegal activity or illegal content is apparent)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | the service provider |
| D | Deontic | shall not be liable |
| I | Aim | be liable |
| Bdir | Direct Object | for the information stored at the request of a recipient of the service |
| Cac | Context — Activation Condition | Where an information society service is provided that consists of the storage of information provided by a recipient of the service |
| Cex | Context — Execution Constraint | on condition that the provider: (a) does not have actual knowledge of illegal activity or illegal content and, as regards claims for damages, is not aware of facts or circumstances from which the illegal activity or illegal content is apparent |

_Context subtype: prc_

**Reasoning:** The statement is regulative because it prescribes that the service provider shall not be liable under certain conditions. The Cac clause is the condition that activates the statement, as it sets the context in which the statement applies. The Cex clause qualifies the action by specifying the conditions that must be met for the statement to apply. The deontic 'shall not be liable' clearly indicates a prohibition.

**DSA-6(1).2** — _regulative_ (confidence: high)

`A(the service provider) D(shall not be liable) I(be liable) Bdir(for the information stored at the request of a recipient of the service) Cac(Where an information society service is provided that consists of the storage of information provided by a recipient of the service) Cex(on condition that the provider: (b) upon obtaining such knowledge or awareness, acts expeditiously to remove or to disable access to the illegal content)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | the service provider |
| D | Deontic | shall not be liable |
| I | Aim | be liable |
| Bdir | Direct Object | for the information stored at the request of a recipient of the service |
| Cac | Context — Activation Condition | Where an information society service is provided that consists of the storage of information provided by a recipient of the service |
| Cex | Context — Execution Constraint | on condition that the provider: (b) upon obtaining such knowledge or awareness, acts expeditiously to remove or to disable access to the illegal content |

_Context subtype: prc_

**Reasoning:** This is a second regulative statement that is horizontally nested with the first. It shares the same Cac clause but specifies a different condition in the Cex clause. The deontic 'shall not be liable' again indicates a prohibition, and the Cex clause qualifies the action by specifying the condition under which the provider must act to remove or disable access to illegal content.

---

## DSA-6(2)

> (2) Paragraph 1 shall not apply where the recipient of the service is acting under the authority or the control of the provider.

**DSA-6(2).1** — _constitutive_ (confidence: high)

`E(Paragraph 1) F(shall not apply) Cac(where the recipient of the service is acting under the authority or the control of the provider)`

| Symbol | Component | Text |
|---|---|---|
| E | Constituted Entity | Paragraph 1 |
| F | Constitutive Function | shall not apply |
| Cac | Context — Activation Condition | where the recipient of the service is acting under the authority or the control of the provider |

_Context subtype: ste_

**Reasoning:** The statement is constitutive because it defines the scope of applicability of 'Paragraph 1' under certain conditions. The Cac clause 'where the recipient of the service is acting under the authority or the control of the provider' is a state condition (ste) that qualifies when the statement applies. The statement does not prescribe action for an actor, nor does it define a new entity, but rather modifies the applicability of an existing provision, which is a constitutive function.

---

## DSA-6(3)

> (3) Paragraph 1 shall not apply with respect to the liability under consumer protection law of online platforms that allow consumers to conclude distance contracts with traders, where such an online platform presents the specific item of information or otherwise enables the specific transaction at issue in a way that would lead an average consumer to believe that the information, or the product or service that is the object of the transaction, is provided either by the online platform itself or by a recipient of the service who is acting under its authority or control.

**DSA-6(3).1** — _regulative_ (confidence: high)

`A(Paragraph 1) D(shall not apply) I(apply) Bdir(with respect to the liability under consumer protection law of online platforms that allow consumers to conclude distance contracts with traders) Cac(where such an online platform presents the specific item of information or otherwise enables the specific transaction at issue in a way that would lead an average consumer to believe that the information, or the product or service that is the object of the transaction, is provided either by the online platform itself or by a recipient of the service who is acting under its authority or control)`

| Symbol | Component | Text |
|---|---|---|
| A | Attributes | Paragraph 1 |
| D | Deontic | shall not apply |
| I | Aim | apply |
| Bdir | Direct Object | with respect to the liability under consumer protection law of online platforms that allow consumers to conclude distance contracts with traders |
| Cac | Context — Activation Condition | where such an online platform presents the specific item of information or otherwise enables the specific transaction at issue in a way that would lead an average consumer to believe that the information, or the product or service that is the object of the transaction, is provided either by the online platform itself or by a recipient of the service who is acting under its authority or control |

_Context subtype: prc_

**Reasoning:** The statement is regulative because it prescribes that 'Paragraph 1 shall not apply' under certain conditions. The deontic 'shall not apply' indicates a prohibition or restriction on the application of Paragraph 1. The context clause 'where such an online platform...' is treated as an activation condition (Cac) because it specifies the discrete condition that triggers the non-application of Paragraph 1. There is no direct object (Bdir) beyond the scope of application, and no execution constraint (Cex) is present.

---

## DSA-6(4)

> (4) This Article shall not affect the possibility for a judicial or administrative authority, in accordance with a Member State's legal system, to require the service provider to terminate or prevent an infringement.

**DSA-6(4).1** — _non_institutional_ (confidence: high)

``

**Reasoning:** The clause does not contain a deontic or modal operator, nor does it prescribe an action or constitute an entity. It is a declarative statement about the non-interference of an Article with the legal systems of Member States. It does not impose obligations, permissions, or prohibitions, nor does it define or parameterize institutional features. Therefore, it is classified as 'non_institutional'.

**Validation flags:**
- DSA-6(4).1: empty_notation 

---
