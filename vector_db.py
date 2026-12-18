import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchAny,
    MatchValue,
    FilterSelector,
)


def chunk_id(source_id: str, index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{index}"))


class QdrantStorage: 
    # This is just for local dev
    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072): 
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection): 
            self.client.create_collection(
                collection_name=self.collection, 
                # This is what's used to compare the distance between vectors, use cosine for the embeddings
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            
    def upsert(self, ids, vectors, payloads): 
        # Payloads is human readable data, these will be inserted into the vector database
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)
    
    def get_point(self, point_id: str):
        points = self.client.retrieve(
            collection_name=self.collection,
            ids=[point_id],
            with_payload=True,
            with_vectors=True,
        )
        return points[0] if points else None

    def get_source_chunks(self, source_id: str) -> list[str]:
        """Load the posting in ingestion order, including previously indexed documents."""
        source_filter = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source_id))])
        chunks = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=source_filter,
                offset=offset,
                limit=128,
                with_payload=["text"],
                with_vectors=False,
            )
            for point in points:
                chunks[str(point.id)] = point.payload["text"]
            if offset is None:
                break

        # Qdrant scrolls by point ID. Reconstruct the original sequence from the UUIDs.
        ordered_ids = [chunk_id(source_id, index) for index in range(len(chunks))]
        if any(point_id not in chunks for point_id in ordered_ids):
            return []
        return [chunks[point_id] for point_id in ordered_ids]

    def list_sources(self):
        """List distinct indexed documents and count their stored chunks."""
        sources = {}
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=["source", "filename"],
                with_vectors=False,
            )

            for point in points:
                payload = point.payload or {}
                source_id = payload.get("source")
                if not source_id:
                    continue

                fallback_name = str(source_id).rstrip("/").rsplit("/", 1)[-1]
                filename = payload.get("filename") or fallback_name or str(source_id)
                if source_id not in sources:
                    sources[source_id] = {"filename": filename, "chunks": 0}
                sources[source_id]["chunks"] += 1

            if offset is None:
                break

        return [
            {"source_id": source_id, **details}
            for source_id, details in sorted(
                sources.items(), key=lambda item: item[1]["filename"].lower()
            )
        ]

    def delete_sources(self, source_ids: list[str]):
        """Delete every stored chunk belonging to the selected source IDs."""
        source_ids = list(dict.fromkeys(source_ids))
        if not source_ids:
            return None

        return self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source",
                            match=MatchAny(any=source_ids),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def search_sources(self, query_vector, top_k: int):
        """Rank distinct documents by their highest-scoring chunk."""
        results = self.client.query_points_groups(
            collection_name=self.collection,
            query=query_vector,
            group_by="source",
            group_size=1,
            limit=top_k,
            with_payload=["filename", "text"],
        )
        matches = []
        for group in results.groups:
            hit = group.hits[0]
            payload = hit.payload or {}
            matches.append({
                "source_id": str(group.id),
                "filename": payload.get("filename") or str(group.id),
                "score": hit.score,
                "excerpt": payload.get("text", ""),
            })
        return matches

    def search(self, query_vector, top_k: int = 5):
        '''
        Search for the top_k most similar CHUNKS in the vector database to the query_vector.
        Returns a dictionary with two keys: "contexts" (list of text chunks) and "sources" (list of source IDs).
        '''
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector, 
            with_payload=True,
            # Only look for top k results in the vector database
            limit=top_k
        ).points
        contexts = []
        sources = set()
        for r in results: 
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text: 
                contexts.append(text)
                sources.add(source)       
        return {"contexts": contexts, "sources": list(sources)}
