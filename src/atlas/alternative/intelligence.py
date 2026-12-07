"""Alternative data intelligence research module.

Implements or investigates:

- Named entity recognition
- Entity resolution
- Event classification
- Topic clustering
- Sentiment intensity and acceleration
- Novelty detection
- Narrative emergence
- Event severity estimation
- Geographic attribution
- Company and industry association

Distinguishes between the same event repeated across publishers and genuinely
independent information. Accounts for duplicated news, syndicated articles,
bot activity, and social manipulation where detectable.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from atlas.data.storage import ResearchStore


@dataclass
class EntityMention:
    """A named entity mention in a document."""

    entity: str
    entity_type: str  # "company", "industry", "country", "commodity", "currency"
    mention_timestamp: datetime
    source_document: str
    publisher: str | None
    sentiment: float | None
    geographic_attribution: str | None


@dataclass
class EventCluster:
    """A cluster of related events (potential narrative)."""

    cluster_id: str
    topic: str
    events: list[dict[str, Any]]
    first_appearance: datetime
    peak_appearance: datetime
    narrative_strength: float
    novelty_score: float
    severity_score: float
    geographic_scope: list[str]
    companies_involved: list[str]
    industries_involved: list[str]
    is_emerging: bool


@dataclass
class IntelligenceResult:
    """Result of alternative data intelligence processing."""

    entity_mentions: list[EntityMention]
    event_clusters: list[EventCluster]
    sentiment_acceleration: float | None
    novelty_detected: bool
    duplicate_groups: list[list[str]]  # groups of duplicate document IDs
    narrative_emergence: list[dict[str, Any]]
    summary: dict[str, Any]


class AlternativeDataIntelligence:
    """Processes alternative data (news, social) for intelligence signals.

    Implements NER, entity resolution, event classification, topic clustering,
    sentiment analysis, novelty detection, narrative emergence, and
    deduplication.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ main processing
    def process_alternative_data(
        self,
        source: str,
        symbols: list[str] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        max_documents: int = 5000,
    ) -> IntelligenceResult:
        """Process alternative data for intelligence signals.

        Parameters
        ----------
        source: data source name (e.g. "newsdata", "twscrape", "synthetic").
        symbols: optional instrument filter.
        start, end: time window.
        max_documents: maximum documents to process.

        Returns an IntelligenceResult with entities, events, sentiment,
        novelty, duplicates, and narrative emergence.
        """
        if start is None:
            start = datetime.now(UTC) - timedelta(days=90)
        if end is None:
            end = datetime.now(UTC)

        df = self.store.query_records(
            source=source,
            symbols=symbols,
            start=start,
            end=end,
            limit=max_documents,
        )

        if df.empty:
            return IntelligenceResult(
                entity_mentions=[],
                event_clusters=[],
                sentiment_acceleration=None,
                novelty_detected=False,
                duplicate_groups=[],
                narrative_emergence=[],
                summary={"documents_processed": 0},
            )

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["original_timestamp"])
        df = df.sort_values("timestamp")

        # Extract documents and metadata.
        documents: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            payload = self._parse_payload(row.get("payload"))
            documents.append({
                "id": str(row["record_id"]),
                "timestamp": row["timestamp"],
                "payload": payload,
                "source": row.get("source", source),
                "entities": row.get("entities", []),
                "instrument_associations": row.get("instrument_associations", []),
            })

        # 1. Named entity recognition + entity resolution.
        entity_mentions = self._extract_entities(documents)

        # 2. Event classification.
        events = self._classify_events(documents)

        # 3. Topic clustering / narrative emergence.
        clusters = self._cluster_events(documents, events)

        # 4. Sentiment intensity and acceleration.
        sentiment_accel = self._measure_sentiment_acceleration(documents)

        # 5. Novelty detection.
        novelty = self._detect_novelty(documents)

        # 6. Duplicate detection (syndicated articles, bot activity).
        duplicate_groups = self._detect_duplicates(documents)

        # 7. Narrative emergence.
        narrative_emergence = self._detect_narrative_emergence(clusters)

        # Persist intelligence results.
        self._persist_intelligence(entity_mentions, clusters, documents)

        return IntelligenceResult(
            entity_mentions=entity_mentions,
            event_clusters=clusters,
            sentiment_acceleration=sentiment_accel,
            novelty_detected=novelty,
            duplicate_groups=duplicate_groups,
            narrative_emergence=narrative_emergence,
            summary={
                "documents_processed": len(documents),
                "entities_found": len(set(e.entity for e in entity_mentions)),
                "clusters_found": len(clusters),
                "duplicate_groups": len(duplicate_groups),
                "emerging_narratives": len(narrative_emergence),
            },
        )

    # ------------------------------------------------------------------ NER + entity resolution
    def _extract_entities(
        self,
        documents: list[dict[str, Any]],
    ) -> list[EntityMention]:
        """Extract named entities from documents using rule-based NER.

        Uses keyword matching and pattern recognition since we don't have
        access to external NER APIs in the offline demonstration.
        """
        mentions: list[EntityMention] = []

        # Known entity dictionaries (would be replaced with real NER).
        company_keywords = {
            "AAPL": ["apple", "aapl", "iphone", "macbook", "tim cook"],
            "MSFT": ["microsoft", "msft", "windows", "azure", "satya nadella"],
            "NVDA": ["nvidia", "nvda", "jensen huang", "gpu", "cuda"],
            "AMZN": ["amazon", "amzn", "jeff bezos", "aws", "whole foods"],
            "GOOGL": ["google", "googl", "alphabet", "sundar pichai", "youtube"],
            "META": ["meta", "facebook", "mark zuckerberg", "instagram", "whatsapp"],
            "TSLA": ["tesla", "tsla", "elon musk", "electric vehicle"],
            "JPM": ["jpmorgan", "jpm", "jamie dimon"],
            "XOM": ["exxon", "xom", "darren woods"],
            "WMT": ["walmart", "wmt", "doug mcmillon"],
        }

        country_keywords = {
            "US": ["united states", "usa", "u.s.", "america"],
            "CN": ["china", "cn"],
            "GB": ["uk", "united kingdom", "britain"],
            "JP": ["japan", "jp"],
        }

        commodity_keywords = {
            "OIL": ["oil", "crude", "petroleum", "wti", "brent"],
            "GOLD": ["gold", "precious metal"],
            "COPPER": ["copper"],
        }

        for doc in documents:
            payload = doc.get("payload", {})
            text_parts = []
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str):
                        text_parts.append(v.lower())
            text = " ".join(text_parts)

            timestamp = doc["timestamp"]
            source_doc = doc["id"]
            publisher = payload.get("publisher") if isinstance(payload, dict) else None

            # Company mentions.
            for company, keywords in company_keywords.items():
                if any(kw in text for kw in keywords):
                    mentions.append(EntityMention(
                        entity=company,
                        entity_type="company",
                        mention_timestamp=timestamp,
                        source_document=source_doc,
                        publisher=publisher,
                        sentiment=self._extract_sentiment(payload),
                        geographic_attribution=None,
                    ))

            # Country mentions.
            for country, keywords in country_keywords.items():
                if any(kw in text for kw in keywords):
                    mentions.append(EntityMention(
                        entity=country,
                        entity_type="country",
                        mention_timestamp=timestamp,
                        source_document=source_doc,
                        publisher=publisher,
                        sentiment=self._extract_sentiment(payload),
                        geographic_attribution=country,
                    ))

            # Commodity mentions.
            for commodity, keywords in commodity_keywords.items():
                if any(kw in text for kw in keywords):
                    mentions.append(EntityMention(
                        entity=commodity,
                        entity_type="commodity",
                        mention_timestamp=timestamp,
                        source_document=source_doc,
                        publisher=publisher,
                        sentiment=self._extract_sentiment(payload),
                        geographic_attribution=None,
                    ))

        return mentions

    def _extract_sentiment(self, payload: Any) -> float | None:
        if isinstance(payload, str):
            try:
                payload = __import__("json").loads(payload)
            except Exception:
                return None
        if isinstance(payload, dict):
            for key in ("sentiment", "sentiment_score"):
                if key in payload:
                    try:
                        return float(payload[key])
                    except (TypeError, ValueError):
                        pass
        return None

    # ------------------------------------------------------------------ event classification
    def _classify_events(
        self,
        documents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Classify documents into event types."""
        events: list[dict[str, Any]] = []

        event_keywords = {
            "earnings": ["earnings", "quarterly", "revenue", "profit", "eps"],
            "m&a": ["merger", "acquisition", "takeover", "buyout", "deal"],
            "regulatory": ["regulation", "regulatory", "antitrust", "fine", "investigation"],
            "product": ["launch", "product", "release", "unveil", "announce"],
            "leadership": ["ceo", "resign", "appoint", "board", "director"],
            "macro": ["inflation", "gdp", "employment", "fed", "interest rate"],
            "geopolitical": ["war", "conflict", "sanction", "treaty", "diplomatic"],
        }

        for doc in documents:
            payload = doc.get("payload", {})
            text_parts = []
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str):
                        text_parts.append(v.lower())
            text = " ".join(text_parts)

            classified_type = "general"
            for etype, keywords in event_keywords.items():
                if any(kw in text for kw in keywords):
                    classified_type = etype
                    break

            events.append({
                "id": doc["id"],
                "timestamp": doc["timestamp"],
                "event_type": classified_type,
                "entities": doc.get("entities", []),
                "payload": payload,
            })

        return events

    # ------------------------------------------------------------------ topic clustering / narrative emergence
    def _cluster_events(
        self,
        documents: list[dict[str, Any]],
        events: list[dict[str, Any]],
    ) -> list[EventCluster]:
        """Cluster documents into topic clusters (potential narratives)."""
        # Build text corpus.
        texts: list[str] = []
        doc_ids: list[str] = []
        for doc in documents:
            payload = doc.get("payload", {})
            text_parts = []
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str):
                        text_parts.append(v)
            text = " ".join(text_parts).strip()
            if text:
                texts.append(text)
                doc_ids.append(doc["id"])

        if len(texts) < 5:
            return []

        # TF-IDF vectorization.
        try:
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2,
            )
            tfidf = vectorizer.fit_transform(texts)
        except Exception:  # pragma: no cover - sklearn may fail
            return []

        n_docs = len(texts)
        n_clusters = min(5, max(2, n_docs // 10))

        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(tfidf)
        except Exception:  # pragma: no cover
            return []

        # Get feature names.
        feature_names = vectorizer.get_feature_names_out()

        clusters: list[EventCluster] = []
        cluster_docs: dict[int, list[dict[str, Any]]] = defaultdict(list)

        for idx, label in enumerate(labels):
            cluster_docs[int(label)].append({
                "id": doc_ids[idx],
                "timestamp": documents[idx]["timestamp"],
                "text": texts[idx],
            })

        for cluster_id, docs_in_cluster in cluster_docs.items():
            if len(docs_in_cluster) < 2:
                continue

            # Top terms for this cluster.
            cluster_center = np.asarray(kmeans.cluster_centers_[cluster_id]).ravel()
            top_indices = np.argsort(cluster_center)[-10:][::-1]
            top_terms = [feature_names[i] for i in top_indices]
            topic = " ".join(top_terms[:5])

            timestamps = [d["timestamp"] for d in docs_in_cluster]
            first_app = min(timestamps)
            peak_app = max(timestamps, key=lambda t: sum(
                1 for d in docs_in_cluster
                if abs((d["timestamp"] - t).total_seconds()) < 86400
            ))

            # Narrative strength: cluster cohesion.
            cohesion = float(np.mean([
                cosine_similarity(
                    tfidf[docs_in_cluster.index(d)].reshape(1, -1),
                    kmeans.cluster_centers_[cluster_id].reshape(1, -1),
                )[0, 0]
                for d in docs_in_cluster
            ]))

            # Novelty: how different from earlier documents.
            novelty = self._compute_novelty(docs_in_cluster, texts, doc_ids, tfidf)

            # Severity: based on magnitude of mentions.
            severity = float(min(1.0, len(docs_in_cluster) / 20.0))

            # Geographic scope.
            geo_set = set()
            for d in docs_in_cluster:
                payload = d.get("payload", {})
                if isinstance(payload, dict):
                    for c in payload.get("countries", []):
                        geo_set.add(c)
            geo_scope = list(geo_set)

            companies = []
            for d in docs_in_cluster:
                assoc = d.get("instrument_associations", [])
                if isinstance(assoc, list):
                    companies.extend(assoc)
            companies = list(set(companies))

            clusters.append(EventCluster(
                cluster_id=f"cluster_{cluster_id}",
                topic=topic,
                events=docs_in_cluster,
                first_appearance=first_app,
                peak_appearance=peak_app,
                narrative_strength=cohesion,
                novelty_score=novelty,
                severity_score=severity,
                geographic_scope=geo_scope,
                companies_involved=companies,
                industries_involved=[],
                is_emerging=novelty > 0.5 and cohesion > 0.3,
            ))

        return clusters

    def _compute_novelty(
        self,
        cluster_docs: list[dict[str, Any]],
        all_texts: list[str],
        all_ids: list[str],
        tfidf_matrix,
    ) -> float:
        """Compute novelty score for a cluster vs. earlier documents."""
        if not cluster_docs:
            return 0.0

        cluster_indices = [all_ids.index(d["id"]) for d in cluster_docs if d["id"] in all_ids]
        if not cluster_indices:
            return 0.0

        # Convert sparse matrix to dense array for indexing.
        tfidf_dense = np.asarray(tfidf_matrix.toarray() if hasattr(tfidf_matrix, "toarray") else tfidf_matrix)
        cluster_vectors = tfidf_dense[cluster_indices]
        if cluster_vectors.shape[0] == 0:
            return 0.0
        cluster_center = cluster_vectors.mean(axis=0)
        cluster_center = np.asarray(cluster_center).ravel()

        # Compare to all documents.
        sims = cosine_similarity(cluster_center.reshape(1, -1), tfidf_dense).ravel()
        avg_similarity = float(np.mean(sims))

        # Novelty = 1 - average similarity to corpus.
        return float(max(0.0, 1.0 - avg_similarity))

    # ------------------------------------------------------------------ sentiment acceleration
    def _measure_sentiment_acceleration(
        self,
        documents: list[dict[str, Any]],
    ) -> float | None:
        """Measure acceleration in sentiment intensity over time."""
        sentiments: list[tuple[datetime, float]] = []
        for doc in documents:
            payload = doc.get("payload", {})
            sentiment = self._extract_sentiment(payload)
            if sentiment is not None:
                sentiments.append((doc["timestamp"], sentiment))

        if len(sentiments) < 10:
            return None

        sentiments.sort(key=lambda x: x[0])
        n = len(sentiments)
        mid = n // 2

        early = sentiments[:mid]
        late = sentiments[mid:]

        early_avg = float(np.mean([s for _, s in early]))
        late_avg = float(np.mean([s for _, s in late]))

        if abs(early_avg) < 1e-9:
            return None

        return float((late_avg - early_avg) / abs(early_avg))

    # ------------------------------------------------------------------ novelty detection
    def _detect_novelty(
        self,
        documents: list[dict[str, Any]],
    ) -> bool:
        """Detect whether genuinely novel information has appeared."""
        if len(documents) < 20:
            return False

        # Split into early and late periods.
        timestamps = [doc["timestamp"] for doc in documents]
        mid_time = timestamps[len(timestamps) // 2]

        early_docs = [d for d in documents if d["timestamp"] < mid_time]
        late_docs = [d for d in documents if d["timestamp"] >= mid_time]

        if len(early_docs) < 5 or len(late_docs) < 5:
            return False

        # Build TF-IDF for both periods.
        early_texts = self._extract_texts(early_docs)
        late_texts = self._extract_texts(late_docs)

        if not early_texts or not late_texts:
            return False

        try:
            vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
            all_texts = early_texts + late_texts
            tfidf = vectorizer.fit_transform(all_texts)

            early_vec = tfidf[:len(early_texts)].mean(axis=0)
            late_vec = tfidf[len(early_texts):].mean(axis=0)

            sim = float(cosine_similarity(early_vec, late_vec)[0, 0])
            # Novel if similarity is low.
            return bool(sim < 0.4)
        except Exception:  # pragma: no cover
            return False

    def _extract_texts(
        self,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        texts: list[str] = []
        for doc in documents:
            payload = doc.get("payload", {})
            parts = []
            if isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, str):
                        parts.append(v)
            texts.append(" ".join(parts))
        return texts

    # ------------------------------------------------------------------ duplicate detection
    def _detect_duplicates(
        self,
        documents: list[dict[str, Any]],
    ) -> list[list[str]]:
        """Detect duplicate/syndicated documents using near-duplicate detection.

        Groups documents with very similar text (syndicated articles, bot
        activity).
        """
        texts = self._extract_texts(documents)
        ids = [doc["id"] for doc in documents]

        if len(texts) < 2:
            return []

        try:
            vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
            tfidf = vectorizer.fit_transform(texts)
            sims = cosine_similarity(tfidf)
        except Exception:  # pragma: no cover
            return []

        # Group documents with similarity > 0.9.
        visited = set()
        groups: list[list[str]] = []

        for i in range(len(ids)):
            if i in visited:
                continue
            group = [ids[i]]
            visited.add(i)
            for j in range(i + 1, len(ids)):
                if j in visited:
                    continue
                if sims[i, j] > 0.9:
                    group.append(ids[j])
                    visited.add(j)
            if len(group) > 1:
                groups.append(group)

        return groups

    # ------------------------------------------------------------------ narrative emergence
    def _detect_narrative_emergence(
        self,
        clusters: list[EventCluster],
    ) -> list[dict[str, Any]]:
        """Detect emerging narratives from topic clusters."""
        emergence: list[dict[str, Any]] = []
        for cluster in clusters:
            if cluster.is_emerging:
                emergence.append({
                    "cluster_id": cluster.cluster_id,
                    "topic": cluster.topic,
                    "first_appearance": cluster.first_appearance.isoformat(),
                    "peak_appearance": cluster.peak_appearance.isoformat(),
                    "narrative_strength": cluster.narrative_strength,
                    "novelty_score": cluster.novelty_score,
                    "severity_score": cluster.severity_score,
                    "geographic_scope": cluster.geographic_scope,
                    "companies_involved": cluster.companies_involved,
                    "industries_involved": cluster.industries_involved,
                })
        return emergence

    # ------------------------------------------------------------------ helpers
    def _parse_payload(self, payload: Any) -> dict[str, Any]:
        if isinstance(payload, str):
            try:
                return __import__("json").loads(payload)
            except Exception:
                return {}
        return payload if isinstance(payload, dict) else {}

    # ------------------------------------------------------------------ persistence
    def _persist_intelligence(
        self,
        entity_mentions: list[EntityMention],
        clusters: list[EventCluster],
        documents: list[dict[str, Any]],
    ) -> None:
        """Persist intelligence results to the database."""
        # Persist entity mentions as alternative_data_intelligence records.
        for mention in entity_mentions:
            try:
                self.store.insert_alternative_data_intelligence({
                    "source_entity": mention.entity,
                    "entity_type": mention.entity_type,
                    "source_document": mention.source_document,
                    "publisher": mention.publisher,
                    "published_at": mention.mention_timestamp,
                    "entity_type_detected": mention.entity_type,
                    "event_type": None,
                    "topic_cluster": None,
                    "sentiment_intensity": mention.sentiment,
                    "sentiment_acceleration": None,
                    "novelty_score": None,
                    "severity_score": None,
                    "geographic_attribution": mention.geographic_attribution,
                    "company_association": mention.entity if mention.entity_type == "company" else None,
                    "industry_association": None,
                    "is_duplicate": False,
                    "duplicate_of": None,
                })
            except Exception:  # pragma: no cover - persistence is best effort
                pass


__all__ = [
    "AlternativeDataIntelligence",
    "EntityMention",
    "EventCluster",
    "IntelligenceResult",
]
