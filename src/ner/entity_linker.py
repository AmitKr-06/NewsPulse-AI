"""Alias-based entity resolution and context disambiguation."""

import re, joblib, json
from collections import defaultdict

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.metrics.pairwise import cosine_similarity

from src.ner.alias_utils import alias_key


class EntityLinker:
    """Resolve entity mentions to canonical entity IDs."""

    def __init__(self, alias_db: dict, profiles: dict):
        self.db = alias_db

        self.fuzzy_cutoff = profiles["fuzzy_cutoff"]
        self.window = profiles["window"]
        self.weights = tuple(profiles["weights"])

        self.vectorizer = profiles["vec"]
        self.profile_matrix = profiles["prof_mat"]
        self.eids = profiles["eids"]

        self.eid_positions = {eid: index for index, eid in enumerate(self.eids)}

        self.index = defaultdict(set)

        for eid, entity in self.db.items():
            names = set(entity.get("aliases", []))
            names.add(entity["canonical"])
            for name in names:
                key = alias_key(name)

                if key:
                    self.index[key].add(eid)

        self.keys = list(self.index)

        self.tickers = {
            eid: {
                alias
                for alias in entity.get("aliases", [])
                if re.fullmatch(
                    r"[A-Z0-9.\-]{2,8}",
                    alias,
                )
            }
            for eid, entity in self.db.items()
        }

        self.max_count = max([entity.get("count", 0) for entity in self.db.values()] + [1])

    @classmethod
    def from_artifacts(cls, alias_path, profiles_path):
        """Load the saved NB03 linking artifacts."""

        with alias_path.open("r", encoding="utf-8") as file:
            alias_db = json.load(file)
        profiles = joblib.load(profiles_path)

        return cls(alias_db, profiles)

    def candidates(self, mention: str):
        """Generate exact or fuzzy entity candidates."""

        key = alias_key(mention)

        if not key:
            return [], "nil", 0.0

        if key in self.index:
            return sorted(self.index[key]), "exact", 1.0

        if len(key) >= 4:
            hit = process.extractOne(key, self.keys, scorer=fuzz.ratio, score_cutoff=self.fuzzy_cutoff)
            if hit:
                candidate_key, similarity, _ = hit

                return (sorted(self.index[candidate_key]), "fuzzy", similarity / 100.0)

        return [], "nil", 0.0

    def link(self, mention: str, document: str, start: int, end: int) -> dict:
        """Link a mention to a canonical entity."""

        candidates, method, base_score = self.candidates(mention)

        if not candidates:
            return {
                "entity_id": None,
                "canonical": None,
                "score": 0.0,
                "method": "NIL",
            }

        if len(candidates) == 1:
            eid = candidates[0]

            return {
                "entity_id": eid,
                "canonical": self.db[eid]["canonical"],
                "score": float(base_score),
                "method": method,
            }

        context = document[
            max(0, start - self.window):
            end + self.window
        ]

        context_vector = self.vectorizer.transform([context])

        positions = [
            self.eid_positions[eid]
            for eid in candidates
        ]

        similarities = cosine_similarity(context_vector, self.profile_matrix[positions]).ravel()
        scores = []

        for eid, context_similarity in zip(candidates, similarities):
            prior = (np.log1p(self.db[eid].get("count", 0)) / np.log1p(self.max_count))

            ticker_present = float(
                any(ticker in document for ticker in self.tickers[eid])
            )

            score = (
                self.weights[0] * context_similarity
                + self.weights[1] * prior
                + self.weights[2] * ticker_present
            )

            scores.append(float(score))

        best_index = int(np.argmax(scores))
        best_eid = candidates[best_index]

        return {
            "entity_id": best_eid,
            "canonical": self.db[best_eid]["canonical"],
            "score": scores[best_index],
            "method": f"{method}+disambig",
        }