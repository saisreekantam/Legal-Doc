# iggen/eval/labels.py — domain-agnostic evaluation labels.
#
# eval/mechanism.py carries a hardcoded MECHANISM_BY_KEY table mapping NDRP
# filenames to administrative/judicial. That was fine while the corpus was
# fixed, but it is domain knowledge baked into the evaluator -- exactly the
# thing this package exists to avoid -- and it makes a cross-domain run
# impossible without editing source.
#
# Labels here come from the corpus manifest instead: the label FIELD is named
# in the manifest, and each document carries its own value. The same evaluator
# then works on domain-name policies labelled by dispute mechanism, on
# data-protection statutes labelled by EU adequacy decision, or on anything
# else, with no code change.

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Sequence

logger = logging.getLogger(__name__)


class LabelSet:
    """
    Evaluation labels for one corpus, loaded from its manifest.

    A manifest entry needs an `id`, the label field (whatever the manifest's
    `label` key names), and optionally `is_reference` to mark the instrument
    other documents are compared against.
    """

    def __init__(
        self,
        labels: dict[str, Optional[int]],
        label_name: str = "label",
        reference: Optional[str] = None,
        names: Optional[dict[str, str]] = None,
        positive_name: str = "positive",
        negative_name: str = "negative",
    ):
        self.labels = labels
        self.label_name = label_name
        self.reference = reference
        self.names = names or {}
        self.positive_name = positive_name
        self.negative_name = negative_name

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_manifest(
        cls,
        path: Path,
        only: Optional[Sequence[str]] = None,
    ) -> "LabelSet":
        data = json.loads(Path(path).read_text())
        field = data.get("label", "label")
        keep = set(only) if only else None

        labels: dict[str, Optional[int]] = {}
        names: dict[str, str] = {}
        reference = data.get("reference")

        for d in data.get("documents", data.get("usable", [])):
            jid = d["id"]
            if keep is not None and jid not in keep:
                continue
            names[jid] = d.get("name", jid)
            # The reference instrument has no label of its own -- it is the
            # thing others are measured against, not a case to classify.
            labels[jid] = None if d.get("is_reference") else d.get(field)

        logger.info(
            "LabelSet: %d documents, label field %r, reference %r",
            len(labels), field, reference,
        )
        return cls(labels, label_name=field, reference=reference, names=names)

    # ── access ───────────────────────────────────────────────────────────────

    def label_of(self, doc_id: str) -> Optional[int]:
        return self.labels.get(doc_id)

    def labelled_docs(self) -> list[str]:
        """Documents with a usable label — excludes the reference."""
        return sorted(d for d, v in self.labels.items() if v is not None)

    def all_docs(self) -> list[str]:
        return sorted(self.labels)

    def same_label(self, a: str, b: str) -> Optional[int]:
        """1 if the pair shares a label, 0 if not, None if either is unlabelled."""
        la, lb = self.labels.get(a), self.labels.get(b)
        if la is None or lb is None:
            return None
        return int(la == lb)

    def counts(self) -> dict[str, int]:
        pos = sum(1 for v in self.labels.values() if v == 1)
        neg = sum(1 for v in self.labels.values() if v == 0)
        return {"positive": pos, "negative": neg,
                "unlabelled": len(self.labels) - pos - neg}

    def describe(self) -> str:
        c = self.counts()
        return (f"{len(self.labels)} documents · label={self.label_name} · "
                f"{c['positive']} positive / {c['negative']} negative / "
                f"{c['unlabelled']} unlabelled · reference={self.reference}")


def ndrp_labels(doc_ids: Sequence[str]) -> LabelSet:
    """
    Backward-compatible LabelSet for the NDRP corpus, wrapping the existing
    hardcoded mechanism table so old results stay reproducible.
    """
    from iggen.eval.mechanism import mechanism_of

    labels: dict[str, Optional[int]] = {}
    for d in doc_ids:
        m = mechanism_of(d)
        labels[d] = None if m is None else int(m == "admin")
    return LabelSet(labels, label_name="mechanism==admin",
                    reference="UDRP_Policy_ICANN_2024")
