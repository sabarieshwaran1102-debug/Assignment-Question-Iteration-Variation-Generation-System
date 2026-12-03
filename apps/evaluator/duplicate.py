"""
Duplicate Detector — hybrid semantic + lexical + structural similarity.

Signal weights:
  55 % — cosine similarity on embedding vectors
  30 % — lexical similarity (SequenceMatcher + Jaccard on number-normalised text)
  15 % — structural similarity (shared numbers, units, operators)

The detector also tracks run-level metrics so the orchestrator can report:
  - total candidates checked
  - total duplicates rejected
  - accepted-set duplicate rate (duplicates / checked)

These are reset by reset_metrics() at the start of each generation run.
"""

import re
from difflib import SequenceMatcher
from typing import List, Optional, Dict, Any

import numpy as np

from packages.schemas.models import DuplicateResult
from packages.common.providers.interfaces import EmbeddingProvider, VectorStore
from apps.evaluator.interfaces import DuplicateDetector


class DefaultDuplicateDetector(DuplicateDetector):
    """Hybrid semantic/lexical/structural duplicate detector with run-level metrics."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        # Run-level metrics — reset between generation runs
        self._total_checked: int = 0
        self._total_duplicates: int = 0

    # ------------------------------------------------------------------ metrics

    def reset_metrics(self) -> None:
        self._total_checked = 0
        self._total_duplicates = 0

    def get_metrics(self) -> Dict[str, Any]:
        rate = round(self._total_duplicates / max(1, self._total_checked), 4)
        return {
            "total_checked": self._total_checked,
            "total_duplicates": self._total_duplicates,
            "duplicate_rate": rate,
        }

    # ------------------------------------------------------------------ main API

    def check_duplicate(
        self,
        candidate_text: str,
        existing_texts: List[str],
        threshold: float = 0.85,
    ) -> DuplicateResult:
        self._total_checked += 1

        if not existing_texts:
            return DuplicateResult(is_duplicate=False, similarity_score=0.0, matched_question_id=None)

        cand_vec = np.array(self.embedding_provider.embed_text(candidate_text), dtype=np.float64)
        norm = np.linalg.norm(cand_vec)
        if norm > 0:
            cand_vec = cand_vec / norm

        max_sim = 0.0
        matched_id: Optional[str] = None

        for idx, text in enumerate(existing_texts):
            exist_vec = np.array(self.embedding_provider.embed_text(text), dtype=np.float64)
            enorm = np.linalg.norm(exist_vec)
            if enorm > 0:
                exist_vec = exist_vec / enorm
                semantic = max(0.0, min(1.0, float(np.dot(cand_vec, exist_vec))))
            else:
                semantic = 0.0

            lexical = self._lexical_similarity(candidate_text, text)
            structural = self._structural_similarity(candidate_text, text)

            combined = 0.55 * semantic + 0.30 * lexical + 0.15 * structural
            if combined > max_sim:
                max_sim = combined
                matched_id = f"var_{idx + 1}"

        is_dup = max_sim >= threshold
        if is_dup:
            self._total_duplicates += 1

        return DuplicateResult(
            is_duplicate=is_dup,
            similarity_score=round(max_sim, 4),
            matched_question_id=matched_id if is_dup else None,
        )

    # ---------------------------------------------------------------- private

    @staticmethod
    def _normalise(text: str) -> str:
        text = text.lower()
        text = re.sub(r"\d+(?:\.\d+)?", " <num> ", text)
        text = re.sub(r"[^\w<>\s]", " ", text)
        return " ".join(text.split())

    @classmethod
    def _lexical_similarity(cls, a: str, b: str) -> float:
        na, nb = cls._normalise(a), cls._normalise(b)
        if not na or not nb:
            return 0.0
        seq = SequenceMatcher(None, na, nb).ratio()
        ta, tb = set(na.split()), set(nb.split())
        union = ta | tb
        jaccard = len(ta & tb) / len(union) if union else 0.0
        return max(seq, jaccard)

    @staticmethod
    def _structural_similarity(a: str, b: str) -> float:
        def tokens(text: str) -> set:
            lo = text.lower()
            nums = set(re.findall(r"\d+(?:\.\d+)?", lo))
            units = set(re.findall(
                r"\b(?:m|s|kg|n|v|a|ohm|hz|km|sec|seconds?|meters?|distance|time|velocity|speed|percent|%)\b",
                lo,
            ))
            ops = set(re.findall(r"[=/*+^-]", lo))
            return nums | units | ops

        ta, tb = tokens(a), tokens(b)
        union = ta | tb
        return len(ta & tb) / len(union) if union else 0.0
