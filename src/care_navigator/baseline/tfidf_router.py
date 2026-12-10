"""TF-IDF + logistic regression specialty router.

This exists to be *compared against*, and the comparison is the point. If a
linear model over character n-grams routes most queries as well as the hybrid
retriever, then the retriever has to justify itself. If an LLM router only
improves on queries the cheap paths already got right, it has to justify itself
too. EVALUATION.md reports all three head to head on accuracy, latency and cost.

Character n-grams rather than words: lay queries are short, misspelt, and
morphologically varied ("pediatrician", "paediatrician", "pediatrics"), which
is exactly where sub-word features beat whole-word ones.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from ..ingest.taxonomy import TaxonomyEntry
from ..schemas import TaxonomyMatch


@dataclass
class BaselinePrediction:
    matches: list[TaxonomyMatch]
    confidence: float


class TfidfRouter:
    def __init__(self) -> None:
        self.pipeline = None
        self.classes_: list[str] = []

    def fit(self, entries: list[TaxonomyEntry]) -> TfidfRouter:
        """Train on the taxonomy itself: each alias and label is a labelled example.

        This is weak supervision -- we have no labelled user queries at training
        time, only the vocabulary. It is honest about what it is, and it sets a
        floor that the retriever must clear.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        texts: list[str] = []
        labels: list[str] = []
        for entry in entries:
            examples = {entry.classification, entry.display, *entry.aliases}
            if entry.specialization:
                examples.add(entry.specialization)
            for example in examples:
                if example:
                    texts.append(example.lower())
                    labels.append(entry.code)

        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
                # multi_class= was removed in scikit-learn 1.9; multinomial is
                # the default for multi-class problems, so nothing is lost.
                ("clf", LogisticRegression(
                    max_iter=2000, C=4.0, class_weight="balanced")),
            ]
        )
        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict(self, text: str, by_code: dict[str, TaxonomyEntry], top_k: int = 5) -> BaselinePrediction:
        if self.pipeline is None:
            raise RuntimeError("TfidfRouter.fit must be called before predict")

        probabilities = self.pipeline.predict_proba([text.lower()])[0]
        ranked = sorted(zip(self.classes_, probabilities, strict=True), key=lambda p: -p[1])[:top_k]

        matches = [
            TaxonomyMatch(
                code=code,
                display=by_code[code].display if code in by_code else code,
                score=float(prob),
                rank=rank,
            )
            for rank, (code, prob) in enumerate(ranked, start=1)
        ]
        # Margin, for consistency with the hybrid router's confidence.
        confidence = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else 1.0
        return BaselinePrediction(matches=matches, confidence=max(0.0, min(1.0, confidence)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"pipeline": self.pipeline, "classes": self.classes_}, fh)

    @classmethod
    def load(cls, path: str | Path) -> TfidfRouter:
        router = cls()
        with Path(path).open("rb") as fh:
            blob = pickle.load(fh)
        router.pipeline = blob["pipeline"]
        router.classes_ = blob["classes"]
        return router
