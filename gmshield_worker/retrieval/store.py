"""The Qdrant collection `passages` (Story 2.1, AD-10): one point per passage, its id the passage's id, and (Story 4.2
part B) one point per record of an accepted version, its id the record's id.

The collection is created when missing: the named vectors `dense` (768 dimensions, cosine) and `sparse` (Qdrant's `idf`
modifier), a tenant keyword index on `owner`, and keyword indexes on `source` and `record_type` (whichever index is
missing is added to an existing collection). A passage's point has the payload exactly `{owner, source, kind, page,
language}`; a record's point has exactly `{owner, source, kind, page, language, record_type}`, its page the record's
first page and `record_type` its type's key (a core key or, from Story 4.4 part B, an approved type's): no text, no
title, no name, no field, nothing a GM can switch. An upsert of the same passage or record writes the same point again,
so a retried job leaves one point per item. A removal deletes by a filter on owner and source, never by a list of ids,
so it is safe to repeat, takes a version's record points with its passage points, and also takes what an index change
wrote before it was cancelled. From Story 4.5 part B a record the GM deleted loses its point by id (`remove_points`):
the filter holds the owner, the source and the ids together, so no other owner's or source's point goes.

A search (Story 2.3) is one `query_points` call per tier: a dense and a sparse prefetch (`PREFETCH` each) fused by
Qdrant's reciprocal rank fusion (`FusionQuery(Fusion.RRF)`, whose constant is `RRF_K`), `limit` points, with the filter
`owner == the job's owner AND source IN the tier's sources` and the kinds' condition on the query and on each prefetch,
every time. The kinds (`Kinds`) say which points a search may answer:

- `PASSAGES` (a question's answer passages): `record_type is empty` too. Qdrant's `is_empty` matches a point that has
  no `record_type` (or a null or empty one), so this search never gets a record's id.
- `RECORDS` (Story 4.3 part C, an answer's records search): `must_not record_type is empty`, so only record points, of
  any type, and no passage. An answer runs it beside its passages search, so records never take a passage's slot.
- `EVERYTHING` (Story 4.3 part B, the library search): no condition on `record_type`, so passages and records come back
  mixed by their fused rank.
- `records_of(key)` (a library search with a record-type filter): `record_type == key`, so only records of that
  type, and no passage.
- Story 4.4 part B, `limited(kinds, keys)` (the scope's `recordTypes`, the keys of the campaign's system): a record
  point answers only when its `record_type` is one of `keys` (`MatchAny`), so a record of a type the campaign's system
  never approved stays out; passages are untouched (`record_type is empty` or one of `keys`, when both may answer). No
  key at all leaves no record.

It answers ids and fused scores, and whether each point is a record (only `record_type` of its payload is read, and
only when records may come back; no vector). A question with no keyword token has no sparse prefetch.

The client speaks REST (no gRPC) to `GMSHIELD_QDRANT_URL` with the API key, an https URL verified against the private
authority's certificate, ignoring proxy settings from the environment. Any failure of Qdrant raises `StoreFailed`
with `STORE_UNAVAILABLE`, which the backend retries; nothing here logs, and an error's content is never kept.
"""

from __future__ import annotations

import ssl
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from gmshield_worker.retrieval.embedding import DIMENSIONS
from gmshield_worker.retrieval.keywords import Sparse
from gmshield_worker.settings import IndexSettings

COLLECTION = "passages"
DENSE = "dense"
SPARSE = "sparse"
OWNER = "owner"
SOURCE = "source"
RECORD_TYPE = "record_type"
STORE_UNAVAILABLE = "index.store_unavailable"
TIMEOUT_SECONDS = 30
PREFETCH = 40
# Qdrant's constant k of `Fusion.RRF`: a point at rank r (from 0) of a prefetch scores 1 / (r + RRF_K) for it.
RRF_K = 2


class StoreFailed(Exception):
    """Qdrant refused or could not be reached. Holds the code only."""

    def __init__(self) -> None:
        super().__init__(STORE_UNAVAILABLE)
        self.code = STORE_UNAVAILABLE


@dataclass(frozen=True)
class Found:
    """A point a search found: its id (a passage's or, from Story 4.3 part B, a record's), its fused score, and
    whether it is a record's point."""

    passage_id: str
    score: float
    record: bool = False


@dataclass(frozen=True)
class Kinds:
    """Which points a search may answer, as the module says: passages only (`records` false), passages and records,
    records only (`passages` false), or only the records of one type (`record_type`); from Story 4.4 part B, records
    of the keys `allowed` only, when it is not None."""

    records: bool = False
    record_type: str | None = None
    passages: bool = True
    allowed: tuple[str, ...] | None = None


PASSAGES = Kinds()
RECORDS = Kinds(records=True, passages=False)
EVERYTHING = Kinds(records=True)


def records_of(key: str) -> Kinds:
    """Only the records of the type `key`, never a passage (with no allowed key, nothing at all)."""
    return Kinds(records=True, record_type=key, passages=False)


def limited(kinds: Kinds, keys: Sequence[str] | None) -> Kinds:
    """`kinds` whose records are only those of `keys` (Story 4.4 part B); unchanged when `keys` is None."""
    if keys is None:
        return kinds
    return replace(kinds, allowed=tuple(keys))


@dataclass(frozen=True)
class Point:
    """One point: its id (`passage_id`, a passage's or a record's id), its two vectors and the facts of its payload;
    `record_type` only for a record's point."""

    passage_id: str
    dense: list[float]
    sparse: Sparse
    owner: str
    source: str
    kind: str | None
    page: int
    language: str | None
    record_type: str | None = None

    def payload(self) -> dict[str, Any]:
        found: dict[str, Any] = {
            OWNER: self.owner,
            SOURCE: self.source,
            "kind": self.kind,
            "page": self.page,
            "language": self.language,
        }
        if self.record_type is not None:
            found[RECORD_TYPE] = self.record_type
        return found


def _source_filter(owner: str, source: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner)),
            models.FieldCondition(key=SOURCE, match=models.MatchValue(value=source)),
        ]
    )


def _sources_filter(owner: str, sources: Sequence[str], kinds: Kinds = PASSAGES) -> models.Filter:
    """The owner's points of these sources that `kinds` allows: passage points only (a record's point has a
    `record_type`), every point, every record point, or the record points of one type; a record point of a key outside
    `kinds.allowed` (when it is not None) never."""
    must: list[models.Condition] = [
        models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner)),
        models.FieldCondition(key=SOURCE, match=models.MatchAny(any=list(sources))),
    ]
    no_type = models.IsEmptyCondition(is_empty=models.PayloadField(key=RECORD_TYPE))
    allowed = kinds.allowed
    if not kinds.records or (allowed is not None and not allowed and kinds.passages):
        # Passages only: no record at all, or none of an allowed key.
        must.append(no_type)
        return models.Filter(must=must)
    if allowed is not None and (not allowed or (kinds.record_type is not None and kinds.record_type not in allowed)):
        # Records only, of no allowed key: a filter nothing matches.
        return models.Filter(must=[*must, no_type], must_not=[no_type])
    in_allowed = (
        None if allowed is None else models.FieldCondition(key=RECORD_TYPE, match=models.MatchAny(any=list(allowed)))
    )
    if kinds.record_type is not None:
        must.append(models.FieldCondition(key=RECORD_TYPE, match=models.MatchValue(value=kinds.record_type)))
    elif not kinds.passages:
        if in_allowed is not None:
            must.append(in_allowed)
            return models.Filter(must=must)
        return models.Filter(must=must, must_not=[no_type])
    elif in_allowed is not None:
        # Passages, and the records of an allowed key.
        must.append(models.Filter(should=[no_type, in_allowed]))
    return models.Filter(must=must)


@dataclass
class PassageStore:
    """The collection `passages` through one client."""

    client: QdrantClient

    def ensure_collection(self) -> None:
        """Creates the collection when it does not exist, and whichever of its three payload indexes is missing (a start
        that stopped between them is finished by the next job, and a collection made before Story 4.2 part B gets its
        `record_type` index)."""
        indexes = {
            OWNER: models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            SOURCE: models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
            RECORD_TYPE: models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        }
        try:
            if not self.client.collection_exists(COLLECTION):
                self.client.create_collection(
                    COLLECTION,
                    vectors_config={DENSE: models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)},
                    sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
                )
            schema = self.client.get_collection(COLLECTION).payload_schema
            for name, params in indexes.items():
                if name not in schema:
                    self.client.create_payload_index(COLLECTION, name, field_schema=params, wait=True)
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def upsert(self, points: Sequence[Point]) -> None:
        """Writes the points (a point already there is replaced), and returns once they are applied."""
        if not points:
            return
        try:
            self.client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(
                        id=point.passage_id,
                        vector={
                            DENSE: point.dense,
                            SPARSE: models.SparseVector(indices=point.sparse.indices, values=point.sparse.values),
                        },
                        payload=point.payload(),
                    )
                    for point in points
                ],
                wait=True,
            )
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def remove(self, owner: str, source: str) -> None:
        """Deletes every point of the owner's source, by a filter on both (its passages' and its records' points);
        nothing when there is none."""
        try:
            self.client.delete(
                COLLECTION, points_selector=models.FilterSelector(filter=_source_filter(owner, source)), wait=True
            )
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def remove_owner(self, owner: str) -> None:
        """Deletes every point of the owner (Story 8.7 part A: its account is deleted), by a filter on the owner alone,
        which has a tenant index; safe to repeat, and nothing when there is none."""
        selector = models.Filter(must=[models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner))])
        try:
            self.client.delete(COLLECTION, points_selector=models.FilterSelector(filter=selector), wait=True)
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def remove_points(self, owner: str, source: str, ids: Sequence[str]) -> None:
        """Deletes the points with these ids (Story 4.5 part B: a record the GM deleted), by a filter on the owner, the
        source and the ids together, so a point of another owner or source is never touched, whatever its id; safe to
        repeat, and nothing when none is there."""
        if not ids:
            return
        selector = models.Filter(
            must=[
                models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner)),
                models.FieldCondition(key=SOURCE, match=models.MatchValue(value=source)),
                models.HasIdCondition(has_id=list(ids)),
            ]
        )
        try:
            self.client.delete(COLLECTION, points_selector=models.FilterSelector(filter=selector), wait=True)
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def search(
        self,
        owner: str,
        sources: Sequence[str],
        dense: Sequence[float],
        sparse: Sparse,
        limit: int,
        *,
        kinds: Kinds = PASSAGES,
    ) -> list[Found]:
        """The owner's points of these sources that `kinds` allows nearest the question, fused by RRF, best first;
        nothing, and no call, without a source."""
        if not sources:
            return []
        allowed = _sources_filter(owner, sources, kinds)
        prefetch = [models.Prefetch(query=list(dense), using=DENSE, limit=PREFETCH, filter=allowed)]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    limit=PREFETCH,
                    filter=allowed,
                )
            )
        try:
            answer = self.client.query_points(
                COLLECTION,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=allowed,
                limit=limit,
                with_payload=models.PayloadSelectorInclude(include=[RECORD_TYPE]) if kinds.records else False,
                with_vectors=False,
            )
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error
        return [
            Found(str(point.id), float(point.score), bool((point.payload or {}).get(RECORD_TYPE)))
            for point in answer.points
        ]

    def similarities(
        self, owner: str, sources: Sequence[str], dense: Sequence[float], ids: Sequence[str]
    ) -> dict[str, float]:
        """The cosine similarity to the question of each of these passages that the owner's sources hold. A fused score
        only says a rank; this compares with that of a passage another search of the same question found. Nothing, and
        no call, without a source or an id."""
        if not sources or not ids:
            return {}
        allowed = _sources_filter(owner, sources)
        wanted = models.Filter(must=[allowed, models.HasIdCondition(has_id=list(ids))])
        try:
            answer = self.client.query_points(
                COLLECTION,
                query=list(dense),
                using=DENSE,
                query_filter=wanted,
                limit=len(ids),
                with_payload=False,
                with_vectors=False,
            )
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error
        return {str(point.id): float(point.score) for point in answer.points}

    def count(self, owner: str, source: str) -> int:
        """How many points the owner's source has."""
        try:
            return self.client.count(COLLECTION, count_filter=_source_filter(owner, source), exact=True).count
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error

    def count_split(self, owner: str, source: str) -> tuple[int, int]:
        """Story 10.6 part A: the owner's source's points, exactly counted, as `(passages, records)`: the points with
        no `record_type` and the record or artifact points that have one."""
        no_type = models.IsEmptyCondition(is_empty=models.PayloadField(key=RECORD_TYPE))
        owned: list[models.Condition] = [
            models.FieldCondition(key=OWNER, match=models.MatchValue(value=owner)),
            models.FieldCondition(key=SOURCE, match=models.MatchValue(value=source)),
        ]
        try:
            passages = self.client.count(
                COLLECTION, count_filter=models.Filter(must=[*owned, no_type]), exact=True
            ).count
            records = self.client.count(
                COLLECTION, count_filter=models.Filter(must=owned, must_not=[no_type]), exact=True
            ).count
        except (ApiException, httpx.HTTPError, ValueError) as error:
            raise StoreFailed from error
        return passages, records


def qdrant_client(settings: IndexSettings) -> QdrantClient:
    """A REST client of the configured Qdrant: https verified against the private authority, no proxy."""
    extra: dict[str, Any] = {"trust_env": False}
    if urlsplit(settings.qdrant_url).scheme == "https":
        extra["verify"] = ssl.create_default_context(cafile=settings.ca_file)
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=TIMEOUT_SECONDS,
        prefer_grpc=False,
        check_compatibility=False,
        **extra,
    )


@contextmanager
def passage_store(settings: IndexSettings) -> Iterator[PassageStore]:
    """A store over a new client for one job, closed after it."""
    try:
        client = qdrant_client(settings)
    except (OSError, ValueError) as error:
        raise StoreFailed from error
    try:
        yield PassageStore(client)
    finally:
        client.close()
