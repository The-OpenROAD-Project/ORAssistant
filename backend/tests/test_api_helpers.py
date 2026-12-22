import threading

import pytest
from unittest.mock import Mock, patch
from fastapi import HTTPException

from src.api.models.response_model import SuggestedQuestionInput, SuggestedQuestions


class TestApiHelpers:
    """Test suite for API helper functions."""

    @patch("src.api.routers.helpers.client")
    @patch("src.api.routers.helpers.SuggestedQuestions.model_validate")
    async def test_get_suggested_questions_success(self, mock_validate, mock_client):
        """Test successful suggested questions generation."""
        from src.api.routers.helpers import get_suggested_questions

        # Mock the OpenAI client response
        mock_response = Mock()
        mock_parsed = Mock()
        mock_response.choices = [Mock(message=Mock(parsed=mock_parsed))]
        mock_client.beta.chat.completions.parse.return_value = mock_response

        # Mock validation
        mock_validate.return_value = mock_parsed

        # Create test input
        input_data = SuggestedQuestionInput(
            latest_question="How to use OpenROAD?",
            assistant_answer="OpenROAD is a tool for...",
        )

        result = await get_suggested_questions(input_data)

        assert result == mock_parsed
        mock_client.beta.chat.completions.parse.assert_called_once()

    @patch("src.api.routers.helpers.client")
    async def test_get_suggested_questions_calls_gemini_off_the_event_loop(
        self, mock_client
    ):
        """The blocking client call runs in a worker thread, not on the event loop."""
        from src.api.routers.helpers import get_suggested_questions

        suggestions = SuggestedQuestions(suggested_questions=["What is CTS?"])
        call_threads = []

        def parse(**kwargs):
            call_threads.append(threading.current_thread())
            return Mock(choices=[Mock(message=Mock(parsed=suggestions))])

        mock_client.beta.chat.completions.parse.side_effect = parse

        input_data = SuggestedQuestionInput(
            latest_question="What is OpenROAD?", assistant_answer="A tool."
        )

        result = await get_suggested_questions(input_data)

        assert result == suggestions
        assert len(call_threads) == 1
        assert call_threads[0] is not threading.current_thread()

    @patch("src.api.routers.helpers.client")
    async def test_get_suggested_questions_client_error(self, mock_client):
        """Test suggested questions generation with client error."""
        from src.api.routers.helpers import get_suggested_questions

        # Mock client to raise an exception
        mock_client.beta.chat.completions.parse.side_effect = Exception("API Error")

        input_data = SuggestedQuestionInput(
            latest_question="Test question", assistant_answer="Test answer"
        )

        with pytest.raises(HTTPException) as exc_info:
            await get_suggested_questions(input_data)

        assert exc_info.value.status_code == 500
        assert "Failed to get suggested questions" in str(exc_info.value.detail)

    @patch("src.api.routers.helpers.client")
    @patch("src.api.routers.helpers.SuggestedQuestions.model_validate")
    async def test_get_suggested_questions_invalid_response(
        self, mock_validate, mock_client
    ):
        """Test suggested questions generation with invalid response."""
        from src.api.routers.helpers import get_suggested_questions

        # Mock the OpenAI client response with None parsed content
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(parsed=None))]
        mock_client.beta.chat.completions.parse.return_value = mock_response

        input_data = SuggestedQuestionInput(
            latest_question="Test question", assistant_answer="Test answer"
        )

        with pytest.raises(HTTPException) as exc_info:
            await get_suggested_questions(input_data)

        assert exc_info.value.status_code == 500

    def test_constants_defined(self):
        """Test that constants are properly defined."""
        from src.api.routers.helpers import model

        assert model == "gemini-3.6-flash"
        # GOOGLE_API_KEY should be set or raise error during module import

    def test_resolve_gemini_model_maps_known_versions(self):
        """_resolve_gemini_model maps GOOGLE_GEMINI values to model names (issue #259)."""
        from src.api.routers.helpers import _resolve_gemini_model

        assert _resolve_gemini_model("3.6_flash") == "gemini-3.6-flash"
        assert _resolve_gemini_model("2.5_flash") == "gemini-2.5-flash"
        assert _resolve_gemini_model("2.5_pro") == "gemini-2.5-pro"

    def test_resolve_gemini_model_defaults_for_unknown_or_unset(self):
        """_resolve_gemini_model falls back to the supported model for unset values."""
        from src.api.routers.helpers import _resolve_gemini_model

        assert _resolve_gemini_model(None) == "gemini-3.6-flash"
        assert _resolve_gemini_model("") == "gemini-3.6-flash"
        assert _resolve_gemini_model("nonexistent") == "gemini-3.6-flash"

    def test_router_configuration(self):
        """Test that router is properly configured."""
        from src.api.routers.helpers import router

        assert router.prefix == "/helpers"
        assert "helpers" in router.tags
