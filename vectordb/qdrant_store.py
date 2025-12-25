from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from uuid import uuid4

client = QdrantClient(path="./qdrant_data")
model = SentenceTransformer("all-MiniLM-L6-v2")

COLLECTION = "rag_docs"

def init_db():
    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config={"size": 384, "distance": "Cosine"}
    )

def add_text(text: str, source: str):
    vector = model.encode(text).tolist()

    point = PointStruct(
        id=str(uuid4()),
        vector=vector,
        payload={
            "content": text,
            "source": source
        }
    )

    client.upsert(
        collection_name=COLLECTION,
        points=[point]
    )

def search_docs(query: str, limit: int = 3):
    vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit,
        with_payload=True
    )

    # `results` can be either a list or an object with `.points`
    points = results if isinstance(results, list) else results.points

    return [p.payload["content"] for p in points]
