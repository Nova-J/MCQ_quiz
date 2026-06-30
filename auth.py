import os
from authlib.integrations.requests_client import OAuth2Session
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")

AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"

SCOPES = "openid email profile https://www.googleapis.com/auth/forms.body"


def get_login_url(redirect_uri: str) -> tuple[str, str]:
    """
    Step B helper. Builds the Google consent-screen URL.
    Returns (url, state) -- the state must be stashed (e.g. in
    st.session_state) so it can be checked when Google redirects back.
    """
    session = OAuth2Session(
        CLIENT_ID,
        CLIENT_SECRET,
        scope=SCOPES,
        redirect_uri=redirect_uri,
    )
    uri, state = session.create_authorization_url(
        AUTHORIZATION_ENDPOINT,
        access_type="offline",   # ask for a refresh_token
        prompt="consent",
    )
    return uri, state


def exchange_code_for_token(code: str, redirect_uri: str, state: str | None = None) -> dict:
    """
    Step D helper. Exchanges the ?code=... query param for an access/refresh token.
    """
    session = OAuth2Session(
        CLIENT_ID,
        CLIENT_SECRET,
        redirect_uri=redirect_uri,
        state=state,
    )
    token = session.fetch_token(TOKEN_ENDPOINT, code=code)
    return token


def get_authenticated_service(token: dict) -> OAuth2Session:
    """
    Returns an authenticated session you can use to call Google APIs
    (e.g. Forms API) with the stored token.
    """
    session = OAuth2Session(CLIENT_ID, CLIENT_SECRET, token=token)
    return session


def get_user_info(token: dict) -> dict:
    """Convenience helper: fetch the logged-in user's basic profile."""
    session = get_authenticated_service(token)
    resp = session.get(USERINFO_ENDPOINT)
    resp.raise_for_status()
    return resp.json()

# ---------------------------------------------------------------------------
# Module 3: Google Forms integration
# ---------------------------------------------------------------------------

FORMS_API_BASE = "https://forms.googleapis.com/v1/forms"


def create_form(token: dict, title: str) -> dict:
    """
    Creates a brand-new (empty) Google Form and returns the API response,
    which includes 'formId' and 'responderUri'.
    """
    session = get_authenticated_service(token)
    body = {
        "info": {
            "title": title,
            "documentTitle": title,
        }
    }
    resp = session.post(FORMS_API_BASE, json=body)
    _raise_with_body(resp)
    return resp.json()


def _raise_with_body(resp):
    """Like resp.raise_for_status(), but includes Google's actual error
    message from the response body instead of just the generic HTTP status."""
    if resp.status_code >= 400:
        raise RuntimeError(f"Google API error {resp.status_code}: {resp.text}")


def enable_quiz_mode(token: dict, form_id: str) -> dict:
    """
    Flips the form into quiz mode so that 'correct answer' / point values
    on questions are actually graded.
    """
    session = get_authenticated_service(token)
    body = {
        "requests": [
            {
                "updateSettings": {
                    "settings": {"quizSettings": {"isQuiz": True}},
                    "updateMask": "quizSettings.isQuiz",
                }
            }
        ]
    }
    resp = session.post(f"{FORMS_API_BASE}/{form_id}:batchUpdate", json=body)
    _raise_with_body(resp)
    return resp.json()


def sanitize_questions(questions: list[dict]) -> list[dict]:
    """
    Filters out questions that Google's Forms API would reject, and fixes
    the common case where the AI returns correct_answer as just a letter
    (e.g. 'B') instead of the matching option text.
    """
    clean = []
    for q in questions:
        options = q.get("options", [])
        correct_answer = q.get("correct_answer")
        question_text = q.get("question")

        if not question_text or not options or correct_answer is None:
            continue

        options = [str(o).strip() for o in options]
        correct_answer = str(correct_answer).strip()

        # Common AI quirk: correct_answer is just "A"/"B"/"C"/"D" instead of
        # the actual option text. Map it to the real option if so.
        letter_map = {chr(65 + i): opt for i, opt in enumerate(options)}  # A,B,C,D -> option
        if correct_answer.upper() in letter_map and correct_answer not in options:
            correct_answer = letter_map[correct_answer.upper()]

        # If it still doesn't match any option exactly, this question can't
        # be graded correctly by Forms -- skip it rather than fail the batch.
        if correct_answer not in options:
            continue

        clean.append({
            "question": question_text,
            "options": options,
            "correct_answer": correct_answer,
        })

    return clean


def build_question_requests(questions: list[dict]) -> list[dict]:
    """
    Converts AI-generated question dicts (question, options, correct_answer)
    into the 'requests' list shape expected by Forms batchUpdate.
    Questions are sanitized first so a single malformed question can't
    cause Google to reject the entire batch.
    """
    questions = sanitize_questions(questions)
    requests = []
    for index, q in enumerate(questions):
        options = q.get("options", [])
        correct_answer = q.get("correct_answer")

        requests.append(
            {
                "createItem": {
                    "item": {
                        "title": q.get("question", f"Question {index + 1}"),
                        "questionItem": {
                            "question": {
                                "required": True,
                                "choiceQuestion": {
                                    "type": "RADIO",
                                    "options": [{"value": opt} for opt in options],
                                },
                                "grading": {
                                    "pointValue": 1,
                                    "correctAnswers": {
                                        "answers": [{"value": correct_answer}]
                                    },
                                },
                            }
                        },
                    },
                    "location": {"index": index},
                }
            }
        )
    return requests


def push_questions_to_form(token: dict, form_id: str, questions: list[dict]) -> dict:
    """
    Sends all questions to the given form in a single batchUpdate call.
    """
    session = get_authenticated_service(token)
    requests = build_question_requests(questions)
    if not requests:
        raise ValueError(
            "No valid questions to push -- all questions were filtered out "
            "during sanitization (missing options or correct_answer didn't "
            "match any option)."
        )
    body = {"requests": requests}
    resp = session.post(f"{FORMS_API_BASE}/{form_id}:batchUpdate", json=body)
    _raise_with_body(resp)
    return resp.json()


def create_quiz_from_questions(token: dict, title: str, questions: list[dict]) -> str:
    """
    High-level helper: creates the form, enables quiz mode, pushes all
    questions, and returns the shareable responderUri link.
    """
    form = create_form(token, title)
    form_id = form["formId"]
    enable_quiz_mode(token, form_id)
    push_questions_to_form(token, form_id, questions)
    return form["responderUri"]