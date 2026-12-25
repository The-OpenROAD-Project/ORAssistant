import pytest
from unittest.mock import Mock

from src.chains.mmr_retriever_chain import MMRRetrieverChain


class TestMMRRetrieverChain:
    """Test suite for MMRRetrieverChain class."""

    def test_init_with_all_parameters(self):
        """Test MMRRetrieverChain initialization with all parameters."""
        mock_llm = Mock()
        prompt_template = "Test prompt: {query}"
        embeddings_config = {"type": "HF", "name": "test-model"}

        chain = MMRRetrieverChain(
            llm_model=mock_llm,
            prompt_template_str=prompt_template,
            embeddings_config=embeddings_config,
            use_cuda=True,
            chunk_size=1000,
            markdown_docs_path=["./data/markdown"],
            manpages_path=["./data/manpages"],
            html_docs_path=["./data/html"],
            other_docs_path=["./data/pdf"],
        )

        assert chain.llm_model == mock_llm
        assert chain.embeddings_config == embeddings_config
        assert chain.use_cuda is True
        assert chain.chunk_size == 1000

        assert chain.retriever is None

    def test_init_with_minimal_parameters(self):
        """Test MMRRetrieverChain initialization with minimal parameters."""
        chain = MMRRetrieverChain()

        assert chain.llm_model is None
        assert chain.embeddings_config is None
        assert chain.use_cuda is False
        assert chain.chunk_size == 500
        assert chain.retriever is None

    def test_inherits_from_similarity_retriever_chain(self):
        """Test that MMRRetrieverChain properly inherits from SimilarityRetrieverChain."""
        chain = MMRRetrieverChain()

        assert hasattr(chain, "name")
        assert hasattr(chain, "embeddings_config")
        assert hasattr(chain, "markdown_docs_path")

        assert hasattr(chain, "create_llm_chain")
        assert hasattr(chain, "get_llm_chain")

    def test_create_mmr_retriever_with_provided_vector_db(self):
        """Test creating MMR retriever with provided vector database."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_faiss_db = Mock()
        mock_retriever = Mock()

        mock_vector_db.faiss_db = mock_faiss_db
        mock_faiss_db.as_retriever.return_value = mock_retriever

        chain.create_mmr_retriever(
            vector_db=mock_vector_db, lambda_mult=0.7, search_k=3
        )

        assert chain.vector_db is mock_vector_db
        assert chain.retriever is mock_retriever

        mock_faiss_db.as_retriever.assert_called_once_with(
            search_type="mmr", search_kwargs={"k": 3, "lambda_mult": 0.7}
        )

    def test_create_mmr_retriever_with_default_parameters(self):
        """Test creating MMR retriever with default parameters."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_faiss_db = Mock()
        mock_retriever = Mock()

        mock_vector_db.faiss_db = mock_faiss_db
        mock_faiss_db.as_retriever.return_value = mock_retriever

        chain.create_mmr_retriever(vector_db=mock_vector_db)

        mock_faiss_db.as_retriever.assert_called_once_with(
            search_type="mmr", search_kwargs={"k": 5, "lambda_mult": 0.8}
        )

    def test_create_mmr_retriever_with_none_faiss_db(self):
        """Test creating MMR retriever when vector_db.faiss_db is None."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_vector_db.faiss_db = None

        chain.create_mmr_retriever(vector_db=mock_vector_db)

        assert chain.vector_db is mock_vector_db
        assert chain.retriever is None

    def test_retriever_property_initial_state(self):
        """Test that retriever property starts as None."""
        chain = MMRRetrieverChain()
        assert chain.retriever is None

    def test_retriever_property_after_creation(self):
        """Test that retriever property is set after creation."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_faiss_db = Mock()
        mock_retriever = Mock()

        mock_vector_db.faiss_db = mock_faiss_db
        mock_faiss_db.as_retriever.return_value = mock_retriever

        chain.create_mmr_retriever(vector_db=mock_vector_db)

        assert chain.retriever is mock_retriever

    @pytest.mark.unit
    def test_inheritance_chain(self):
        """Test the complete inheritance chain."""
        chain = MMRRetrieverChain()

        from src.chains.similarity_retriever_chain import SimilarityRetrieverChain

        assert isinstance(chain, SimilarityRetrieverChain)

        from src.chains.base_chain import BaseChain

        assert isinstance(chain, BaseChain)

    def test_lambda_mult_parameter_validation(self):
        """Test different lambda_mult parameter values."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_faiss_db = Mock()
        mock_retriever = Mock()

        mock_vector_db.faiss_db = mock_faiss_db
        mock_faiss_db.as_retriever.return_value = mock_retriever

        # 0.0 is max diversity and 1.0 is max relevance.
        chain.create_mmr_retriever(vector_db=mock_vector_db, lambda_mult=0.0)
        mock_faiss_db.as_retriever.assert_called_with(
            search_type="mmr", search_kwargs={"k": 5, "lambda_mult": 0.0}
        )

        mock_faiss_db.reset_mock()

        chain.create_mmr_retriever(vector_db=mock_vector_db, lambda_mult=1.0)
        mock_faiss_db.as_retriever.assert_called_with(
            search_type="mmr", search_kwargs={"k": 5, "lambda_mult": 1.0}
        )

    def test_search_k_parameter_validation(self):
        """Test different search_k parameter values."""
        chain = MMRRetrieverChain()

        mock_vector_db = Mock()
        mock_faiss_db = Mock()
        mock_retriever = Mock()

        mock_vector_db.faiss_db = mock_faiss_db
        mock_faiss_db.as_retriever.return_value = mock_retriever

        for k in [1, 3, 10, 20]:
            mock_faiss_db.reset_mock()
            chain.create_mmr_retriever(vector_db=mock_vector_db, search_k=k)
            mock_faiss_db.as_retriever.assert_called_with(
                search_type="mmr", search_kwargs={"k": k, "lambda_mult": 0.8}
            )

    @pytest.mark.integration
    def test_mmr_retriever_chain_realistic_workflow(self):
        """Test MMRRetrieverChain with realistic configuration."""
        chain = MMRRetrieverChain(
            prompt_template_str="Answer the question: {query}",
            embeddings_config={"type": "HF", "name": "all-MiniLM-L6-v2"},
            chunk_size=500,
            markdown_docs_path=["./data/markdown/OR_docs"],
            manpages_path=["./data/markdown/manpages"],
        )

        assert chain.chunk_size == 500
        assert chain.embeddings_config["type"] == "HF"
        assert len(chain.markdown_docs_path) == 1
        assert len(chain.manpages_path) == 1
        assert chain.retriever is None

        assert hasattr(chain, "name")
        assert chain.name.startswith("similarity_INST")

    def test_parameters_passed_to_parent(self):
        """Test that parameters are correctly passed to parent class."""
        embeddings_config = {"type": "GOOGLE_GENAI", "name": "models/embedding-001"}

        chain = MMRRetrieverChain(
            embeddings_config=embeddings_config,
            use_cuda=True,
            chunk_size=1000,
            markdown_docs_path=["path1", "path2"],
            html_docs_path=["html_path"],
        )

        assert chain.embeddings_config == embeddings_config
        assert chain.use_cuda is True
        assert chain.chunk_size == 1000
        assert chain.markdown_docs_path == ["path1", "path2"]
        assert chain.html_docs_path == ["html_path"]
