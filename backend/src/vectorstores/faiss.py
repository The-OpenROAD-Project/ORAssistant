import os
import time
import logging
from typing import Any, Optional, Union
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ..tools.process_md import process_md
from ..tools.process_pdf import process_pdf_docs
from ..tools.process_html import process_html
from ..tools.process_json import generate_knowledge_base
from ..tools.vertex_models import vertex_model_kwargs

logging.basicConfig(level=os.environ.get("LOGLEVEL", "INFO").upper())

load_dotenv()


_quota_retry_wait = wait_exponential(multiplier=2, min=60, max=600)
_transient_retry_wait = wait_exponential(multiplier=2, min=2, max=30)


def _is_retryable_embedding_error(error: BaseException) -> bool:
    message = str(error)
    return any(
        marker in message
        for marker in ("RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503")
    )


def _is_temporary_unavailability(error: BaseException) -> bool:
    return "UNAVAILABLE" in str(error) or "503" in str(error)


def _wait_for_embedding_retry(retry_state: RetryCallState) -> float:
    if retry_state.outcome is None:
        return _quota_retry_wait(retry_state)

    error = retry_state.outcome.exception()
    if error is not None and _is_temporary_unavailability(error):
        return _transient_retry_wait(retry_state)
    return _quota_retry_wait(retry_state)


class _RetryingGoogleGenerativeAIEmbeddings(GoogleGenerativeAIEmbeddings):
    """Gemini embeddings that retry a query on temporary unavailability.

    Each question embeds its query in one call, so a single 503 used to fail
    the whole request. Quota errors are not retried here: their backoff is too
    long to hold a request open.
    """

    @retry(
        stop=stop_after_attempt(5),
        wait=_transient_retry_wait,
        retry=retry_if_exception(_is_temporary_unavailability),
        reraise=True,
    )
    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return super().embed_query(text, **kwargs)


class _VertexEmbeddings(_RetryingGoogleGenerativeAIEmbeddings):
    def _batch_size(self, requested: int) -> int:
        if requested < 1:
            raise ValueError("batch_size must be positive")
        # The Vertex client accepts one text for Gemini embeddings and up
        # to five for other text models. Model names can include a path.
        model = self.model.rsplit("/", 1)[-1]
        return 1 if model.startswith("gemini-embedding") else min(requested, 5)

    def embed_documents(
        self, texts: list[str], *, batch_size: int = 5, **kwargs: Any
    ) -> list[list[float]]:
        return super().embed_documents(
            texts, batch_size=self._batch_size(batch_size), **kwargs
        )

    async def aembed_documents(
        self, texts: list[str], *, batch_size: int = 5, **kwargs: Any
    ) -> list[list[float]]:
        return await super().aembed_documents(
            texts, batch_size=self._batch_size(batch_size), **kwargs
        )


EmbeddingModel = Union[HuggingFaceEmbeddings, GoogleGenerativeAIEmbeddings]


def create_embedding_model(
    embeddings_type: str, model_name: str, use_cuda: bool = False
) -> EmbeddingModel:
    """Build the embedding model for an EMBEDDINGS_TYPE value.

    Every caller uses this function, so a shared model has the same
    configuration as one built by FAISSVectorDatabase.
    """
    if embeddings_type == "GOOGLE_GENAI":
        logging.info("Using Google GenerativeAI embeddings...")
        return _RetryingGoogleGenerativeAIEmbeddings(
            model=model_name, task_type="retrieval_document"
        )
    if embeddings_type == "GOOGLE_VERTEXAI":
        logging.info("Using Google VertexAI embeddings...")
        return _VertexEmbeddings(**vertex_model_kwargs(model_name))
    if embeddings_type == "HF":
        logging.info("Using HuggingFace embeddings...")
        return HuggingFaceEmbeddings(
            model_name=model_name,
            multi_process=False,
            encode_kwargs={"normalize_embeddings": True},
            model_kwargs={"device": "cuda" if use_cuda else "cpu"},
        )
    raise ValueError("Invalid embeddings type specified.")


class FAISSVectorDatabase:
    def __init__(
        self,
        embeddings_type: str,
        embeddings_model_name: str,
        distance_strategy: DistanceStrategy = DistanceStrategy.COSINE,
        debug: bool = False,
        use_cuda: bool = False,
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        self.embeddings_model_name = embeddings_model_name

        self.embedding_model: EmbeddingModel = (
            embedding_model
            if embedding_model is not None
            else create_embedding_model(
                embeddings_type, self.embeddings_model_name, use_cuda
            )
        )

        self.debug = debug
        self.distance_strategy = distance_strategy

        self.processed_docs: list[Document] = []

        self._faiss_db: Optional[FAISS] = None

    @property
    def faiss_db(self) -> Optional[FAISS]:
        return self._faiss_db

    @retry(
        stop=stop_after_attempt(5),
        wait=_wait_for_embedding_retry,
        retry=retry_if_exception(_is_retryable_embedding_error),
        reraise=True,
    )
    def _embed_and_add(self, documents: list[Document]) -> None:
        if self._faiss_db is None:
            self._faiss_db = FAISS.from_documents(
                documents=documents,
                embedding=self.embedding_model,
                distance_strategy=self.distance_strategy,
            )
        else:
            self._faiss_db.add_documents(documents)

    def _add_to_db(self, documents: list[Document], batch_size: int = 100) -> None:
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            self._embed_and_add(batch)
            if i + batch_size < len(documents):
                time.sleep(1)

    def add_md_docs(
        self, folder_paths: list[str], chunk_size: int = 500, return_docs: bool = False
    ) -> Optional[list[Document]]:
        logging.info("Processing markdown docs...")
        if not isinstance(folder_paths, list):
            raise ValueError("folder_paths must be a list.")

        processed_mddocs: list[Document] = []

        for folder_path in folder_paths:
            logging.debug(f"Processing [{folder_path}]...")
            processed_mddocs.extend(
                process_md(
                    folder_path=folder_path,
                    chunk_size=chunk_size,
                    split_text=True,
                )
            )

        if processed_mddocs:
            logging.info(f"Adding {folder_paths} to FAISS database...\n")
            self._add_to_db(documents=processed_mddocs)
            self.processed_docs.extend(processed_mddocs)
        else:
            logging.warning("No markdown documents processed.")

        if return_docs:
            return processed_mddocs

        return None

    def add_md_manpages(
        self, folder_paths: list[str], chunk_size: int = 500, return_docs: bool = False
    ) -> Optional[list[Document]]:
        logging.info("Processing markdown manpages...")
        if not isinstance(folder_paths, list):
            raise ValueError("folder_paths must be a list.")

        processed_manpages: list[Document] = []
        for folder_path in folder_paths:
            logging.debug(f"Processing [{folder_path}]...")
            processed_manpages.extend(
                process_md(
                    folder_path=folder_path, split_text=False, chunk_size=chunk_size
                )
            )

        if processed_manpages:
            logging.info(f"Adding {folder_paths} to FAISS database...\n")
            self._add_to_db(documents=processed_manpages)
            self.processed_docs.extend(processed_manpages)
        else:
            logging.warning("No manpages documents processed.")

        if return_docs:
            return processed_manpages

        return None

    def add_html(
        self, folder_paths: list[str], chunk_size: int = 500, return_docs: bool = False
    ) -> Optional[list[Document]]:
        logging.info("Process HTML docs...")
        if not isinstance(folder_paths, list):
            raise ValueError("folder_paths must be a list.")

        processed_html_docs: list[Document] = []
        for folder_path in folder_paths:
            logging.debug(f"Processing [{folder_path}]...")
            processed_html_docs.extend(
                process_html(
                    folder_path=folder_path, split_text=True, chunk_size=chunk_size
                )
            )

        if processed_html_docs:
            logging.info(f"Adding {folder_paths} to FAISS database...\n")
            self._add_to_db(documents=processed_html_docs)
            self.processed_docs.extend(processed_html_docs)
        else:
            logging.warning(f"Could not add {folder_paths}. No HTML docs processed.")

        if return_docs:
            return processed_html_docs

        return None

    def add_documents(
        self, folder_paths: list[str], file_type: str, return_docs: bool = False
    ) -> Optional[list[Document]]:
        logging.info("Processing docs...")
        if not isinstance(folder_paths, list):
            raise ValueError("folder_paths must be a list.")

        processed_otherdocs: list[Document] = []

        for file_path in folder_paths:
            logging.debug(f"Processing [{file_path}]...")
            if file_type == "pdf":
                processed_otherdocs.extend(process_pdf_docs(file_path=file_path))
            else:
                raise ValueError("File type not supported.")

        if processed_otherdocs:
            logging.info(f"Adding [{folder_paths}] to FAISS database...\n")
            self._add_to_db(documents=processed_otherdocs)
            self.processed_docs.extend(processed_otherdocs)
        else:
            logging.warning("No PDF documents processed.")

        if return_docs:
            return processed_otherdocs

        return None

    def get_db_path(self) -> str:
        env_path = os.getenv("FAISS_DB_PATH")
        if env_path:
            return os.path.abspath(env_path)
        cur_path = os.path.abspath(__file__)
        path = os.path.join(cur_path, "../../../", "faiss_db")
        path = os.path.abspath(path)  # Ensure proper parent directory
        return path

    def save_db(self, name: str) -> None:
        if self._faiss_db is None:
            raise ValueError("No documents in FAISS database")
        else:
            save_path = f"{self.get_db_path()}/{name}"
            self._faiss_db.save_local(save_path)

    def load_db(self, name: str) -> None:
        load_path = f"{self.get_db_path()}/{name}"
        self._faiss_db = FAISS.load_local(
            load_path, self.embedding_model, allow_dangerous_deserialization=True
        )

    def get_documents(self) -> list[Document]:
        return self._faiss_db.docstore._dict.values()  # type: ignore

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=60, max=600),
        retry=retry_if_exception(
            lambda e: "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e)
        ),
        reraise=True,
    )
    def process_json(self, folder_paths: list[str]) -> FAISS:
        logging.info("Processing json files...")
        if not isinstance(folder_paths, list):
            raise ValueError("folder_paths must be a list.")

        embeddings = self.embedding_model
        json_docs_processed = generate_knowledge_base(folder_paths)
        json_vector_db = FAISS.from_documents(
            json_docs_processed, embeddings, distance_strategy=DistanceStrategy.COSINE
        )
        return json_vector_db

    def get_relevant_documents(self, query: str, k: int = 2) -> str:
        if self._faiss_db is None:
            raise ValueError("No documents in FAISS database")
        retrieved_docs = self._faiss_db.similarity_search(query=query, k=k)
        retrieved_text = ""

        for doc in retrieved_docs:
            retrieved_text += doc.page_content.replace("\n", "") + "\n\n"

        return retrieved_text
