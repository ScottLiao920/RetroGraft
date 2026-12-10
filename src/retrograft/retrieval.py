"""Similarity-based retrieval of complete route demonstrations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, Sequence

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


class RouteRetriever(Protocol):
    def retrieve(self, target: str, k: int) -> list[dict[str, str]]: ...


class NullRetriever:
    def retrieve(self, target: str, k: int) -> list[dict[str, str]]:
        return []


class MorganEmbeddings:
    """LangChain-compatible radius-2 Morgan count-fingerprint embeddings."""

    def __init__(self, radius: int = 2, size: int = 2048):
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=size,
        )

    def embed_documents(self, texts: Sequence[Any]) -> list[list[float]]:
        output = []
        for text in texts:
            if hasattr(text, "metadata"):
                text = text.metadata.get("product", "")
            output.append(self.embed_query(str(text)))
        return output

    def embed_query(self, text: str) -> list[float]:
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                text = str(payload.get("molecule", ""))
        except (json.JSONDecodeError, TypeError):
            pass
        if ">>" in text:
            text = text.split(">>", 1)[0]
        molecule = Chem.MolFromSmiles(text) if text else None
        if molecule is None:
            return []
        return self.generator.GetCountFingerprint(molecule).ToList()


class FaissRouteRetriever:
    """Loads a trusted LangChain FAISS route index and returns similar routes."""

    def __init__(self, index_dir: str | Path):
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_community.vectorstores.utils import DistanceStrategy
        except ImportError as exc:
            raise RuntimeError(
                "route retrieval requires: pip install -e '.[retrieval]'"
            ) from exc

        self.index_dir = Path(index_dir)
        if not self.index_dir.exists():
            raise FileNotFoundError(self.index_dir)
        self._store = FAISS.load_local(
            str(self.index_dir),
            embeddings=MorganEmbeddings(),
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.JACCARD,
        )

    def retrieve(self, target: str, k: int) -> list[dict[str, str]]:
        if k <= 0:
            return []
        output: list[dict[str, str]] = []
        seen: set[str] = set()
        try:
            documents = self._store.similarity_search(target, k=k)
        except Exception:
            return []
        for document in documents:
            product = str(document.metadata.get("product", ""))
            if not product or product in seen:
                continue
            seen.add(product)
            output.append(
                {
                    "product": product,
                    "route": str(document.page_content),
                }
            )
        return output[:k]


def build_faiss_route_index(
    records: Sequence[dict[str, str]],
    output_dir: str | Path,
) -> None:
    """Build the route index expected by :class:`FaissRouteRetriever`."""

    try:
        from langchain_community.vectorstores import FAISS
        from langchain_community.vectorstores.utils import DistanceStrategy
        from langchain_core.documents import Document
    except ImportError as exc:
        raise RuntimeError(
            "index construction requires: pip install -e '.[retrieval]'"
        ) from exc

    documents = [
        Document(
            page_content=str(record["route"]),
            metadata={"product": str(record["target"])},
        )
        for record in records
        if record.get("target") and record.get("route")
    ]
    if not documents:
        raise ValueError("no valid route-corpus records")
    store = FAISS.from_documents(
        documents,
        MorganEmbeddings(),
        distance_strategy=DistanceStrategy.JACCARD,
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    store.save_local(str(output_dir))
