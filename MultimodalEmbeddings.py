from typing import List
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel

from tqdm import tqdm
from utils import get_clip_embeddings, encode_image


class MultimodalEmbeddings(BaseModel, Embeddings):

    # -----------------------------------
    # TEXT EMBEDDINGS
    # -----------------------------------

    def embed_documents(self, texts: List[str]) -> List[List[float]]:

        embeddings = []

        for text in texts:

            embedding = get_clip_embeddings(text)

            # FIX: flatten nested embeddings
            if hasattr(embedding, "tolist"):
                embedding = embedding.tolist()

            # If embedding becomes [[...]]
            if isinstance(embedding, list) and len(embedding) > 0:
                if isinstance(embedding[0], list):
                    embedding = embedding[0]

            embeddings.append(embedding)

        return embeddings

    # -----------------------------------
    # QUERY EMBEDDING
    # -----------------------------------

    def embed_query(self, text: str) -> List[float]:

        embedding = get_clip_embeddings(text)

        # FIX: flatten nested embeddings
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        # If embedding becomes [[...]]
        if isinstance(embedding, list) and len(embedding) > 0:
            if isinstance(embedding[0], list):
                embedding = embedding[0]

        return embedding

    # -----------------------------------
    # IMAGE + TEXT EMBEDDINGS
    # -----------------------------------

    def embed_image_text_pairs(
        self,
        texts: List[str],
        images: List[str],
        batch_size=2
    ) -> List[List[float]]:

        # Ensure equal lengths
        assert len(texts) == len(images), (
            "Length of captions must equal length of images"
        )

        embeddings = []

        for path_to_img, text in tqdm(
            zip(images, texts),
            total=len(texts)
        ):

            embedding = get_clip_embeddings(
                text,
                encode_image(path_to_img)
            )

            # FIX: flatten nested embeddings
            if hasattr(embedding, "tolist"):
                embedding = embedding.tolist()

            # If embedding becomes [[...]]
            if isinstance(embedding, list) and len(embedding) > 0:
                if isinstance(embedding[0], list):
                    embedding = embedding[0]

            embeddings.append(embedding)

        return embeddings