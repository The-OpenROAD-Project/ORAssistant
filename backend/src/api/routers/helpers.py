import os
from fastapi import APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.concurrency import run_in_threadpool
from ..models.response_model import SuggestedQuestionInput, SuggestedQuestions
from ...prompts.prompt_templates import suggested_questions_prompt_template
from openai import OpenAI

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is not set")

_GEMINI_MODEL_MAP = {
    "3.6_flash": "gemini-3.6-flash",
    "2.5_flash": "gemini-2.5-flash",
    "2.5_pro": "gemini-2.5-pro",
}


def _resolve_gemini_model(gemini_version: str | None) -> str:
    return _GEMINI_MODEL_MAP.get(gemini_version or "", "gemini-3.6-flash")


model = _resolve_gemini_model(os.getenv("GOOGLE_GEMINI"))
client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=GOOGLE_API_KEY,
)

router = APIRouter(prefix="/helpers", tags=["helpers"])


# Main Router
@router.post("/suggestedQuestions")
async def get_suggested_questions(
    suggested_question_input: SuggestedQuestionInput,
) -> SuggestedQuestions:
    full_prompt = suggested_questions_prompt_template.format(
        latest_question=suggested_question_input.latest_question,
        assistant_answer=suggested_question_input.assistant_answer,
    )

    try:
        # The client blocks until Gemini answers, so call it from a worker
        # thread and keep the event loop free for other requests.
        response = await run_in_threadpool(
            lambda: client.beta.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": full_prompt},
                ],
                response_format=SuggestedQuestions,
            )
        )
        response_data = response.choices[0].message.parsed
        if not response_data or not SuggestedQuestions.model_validate(response_data):
            raise ValueError(
                f"Invalid response format from the model, got {response_data}"
            )
        return SuggestedQuestions.model_validate(response_data)

    except Exception as e:
        raise HTTPException(
            status_code=500, detail="Failed to get suggested questions: " + str(e)
        )
