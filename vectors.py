# vectors.py

import os
import base64
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

class EmbeddingsManager:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en",
        device: str = "cpu",
        encode_kwargs: dict = {"normalize_embeddings": True},
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "vector_db",
    ):
        """
        Initializes the EmbeddingsManager with the specified model and Qdrant settings.

        Args:
            model_name (str): The HuggingFace model name for embeddings.
            device (str): The device to run the model on ('cpu' or 'cuda').
            encode_kwargs (dict): Additional keyword arguments for encoding.
            qdrant_url (str): The URL for the Qdrant instance.
            collection_name (str): The name of the Qdrant collection.
        """
        self.model_name = model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        # Qdrant local mode uses an exclusive file lock per folder, so isolate by process.
        self.local_qdrant_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"qdrant_local_{os.getpid()}",
        )

        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )

    def _create_vector_store(self, use_local: bool = False) -> QdrantVectorStore:
        """Create a Qdrant vector store client and ensure collection exists."""
        client = (
            QdrantClient(path=self.local_qdrant_path)
            if use_local
            else QdrantClient(url=self.qdrant_url, prefer_grpc=False)
        )

        try:
            client.get_collection(self.collection_name)
        except Exception:
            vector_size = len(self.embeddings.embed_query("dimension_probe"))
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        return QdrantVectorStore(
            client=client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

    def create_embeddings(self, pdf_path: str):
        """
        Processes the PDF, creates embeddings, and stores them in Qdrant.

        Args:
            pdf_path (str): The file path to the PDF document.

        Returns:
            str: Success message upon completion.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"The file {pdf_path} does not exist.")

        # Load and preprocess the document
        loader = UnstructuredPDFLoader(pdf_path)
        docs = loader.load()
        if not docs:
            raise ValueError("No documents were loaded from the PDF.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=250
        )
        splits = text_splitter.split_documents(docs)
        if not splits:
            raise ValueError("No text chunks were created from the documents.")

        # Create and store embeddings in Qdrant
        try:
            vector_store = self._create_vector_store(use_local=False)
            try:
                vector_store.add_documents(splits)
            finally:
                vector_store.client.close()
            return "✅ Vector DB Successfully Created and Stored in Qdrant!"
        except Exception:
            # Fallback to local embedded Qdrant storage if server mode is unavailable.
            try:
                vector_store = self._create_vector_store(use_local=True)
                try:
                    vector_store.add_documents(splits)
                finally:
                    vector_store.client.close()
                return "✅ Vector DB created using local Qdrant storage (Docker Qdrant not reachable)."
            except Exception as e:
                raise ConnectionError(f"Failed to initialize Qdrant (server and local modes): {e}")

