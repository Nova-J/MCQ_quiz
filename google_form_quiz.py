import streamlit as st
import pdfplumber
import os
import json
import csv
import io
from dotenv import load_dotenv
from openai import OpenAI
import auth

REDIRECT_URI = "http://localhost:8501/"  # must match Cloud Console EXACTLY

load_dotenv()
client = OpenAI(
    api_key=os.getenv("Groq_Key"),
    base_url="https://api.groq.com/openai/v1",
)


# ---------------------------------------------------------------------------
# Login (Steps A-D)
# ---------------------------------------------------------------------------
def login_flow():
    """Steps A-D: show the login button, handle the redirect-back, store the token."""
    params = st.query_params

    if "user" not in st.session_state and "code" in params:
        returned_state = params.get("state")
        expected_state = st.session_state.get("oauth_state")

        if expected_state and returned_state != expected_state:
            st.error("State mismatch -- please try logging in again.")
            st.query_params.clear()
            return

        try:
            token = auth.exchange_code_for_token(
                code=params["code"],
                redirect_uri=REDIRECT_URI,
                state=expected_state,
            )
            st.session_state["token"] = token
            st.session_state["user"] = auth.get_user_info(token)
        except Exception as e:
            st.error(f"Login failed: {e}")
        finally:
            st.query_params.clear()

    if "user" not in st.session_state:
        login_url, state = auth.get_login_url(REDIRECT_URI)
        st.session_state["oauth_state"] = state
        st.link_button("Login with Google", login_url)
        st.stop()


login_flow()

user = st.session_state["user"]
st.sidebar.success(f"Logged in as {user.get('email', 'unknown')}")


# ---------------------------------------------------------------------------
# Module 1: PDF text extraction
# ---------------------------------------------------------------------------
def extract_data(feed):
    text_chunks = []
    with pdfplumber.open(feed) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_chunks.append(text)
    return "\n".join(text_chunks)


def chunk_text(text, max_chars=12000):
    """
    Splits text into roughly max_chars-sized pieces, breaking on paragraph
    boundaries where possible so chunks don't cut mid-sentence too badly.
    """
    paragraphs = text.split("\n")
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 > max_chars:
            if current:
                chunks.append(current)
            current = para
        else:
            current = current + "\n" + para if current else para

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------------------------
# Module 2: AI question generation (chunked, to stay under the
# Groq free-tier token-per-minute limit)
# ---------------------------------------------------------------------------
def generate_questions_chunked(data, difficulty, questions_per_chunk=3, max_total_questions=20):
    chunks = chunk_text(data, max_chars=12000)
    all_questions = []

    for chunk in chunks:
        if len(all_questions) >= max_total_questions:
            break

        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": f"""You are an exam question generator.
Based on the following content, generate {questions_per_chunk} MCQ questions
at {difficulty} difficulty level.
Choices must be in the form (A,B,C,D).
Return the output strictly as a JSON array of objects, each with fields:
question, options (list), correct_answer.
Do not include any text outside the JSON array.
Content: {chunk}""",
                }
            ],
        )
        raw_text = completion.choices[0].message.content

        try:
            chunk_questions = json.loads(raw_text)
            if isinstance(chunk_questions, list):
                all_questions.extend(chunk_questions)
        except json.JSONDecodeError:
            continue

    return all_questions[:max_total_questions]


# ---------------------------------------------------------------------------
# Module 4: Streamlit dashboard -- upload form
# ---------------------------------------------------------------------------
st.subheader("Upload a file to generate questions")

with st.form("question_generator"):
    uploaded_file = st.file_uploader("Choose your .pdf file", type="pdf")
    difficulty = st.slider("Select difficulty", 1, 10)
    submitted = st.form_submit_button("Generate Questions")

if submitted:
    if uploaded_file is not None:
        data = extract_data(uploaded_file)
        st.success("Data extracted successfully")

        # Single generation call, stored once and reused everywhere below
        # (preview, CSV download, Forms push) -- no duplicate API calls.
        questions = generate_questions_chunked(data, difficulty)
        st.session_state["generated_questions"] = questions if questions else None

        if not questions:
            st.warning("Could not generate any questions -- please try again.")
    else:
        st.warning("Please upload a file")


# ---------------------------------------------------------------------------
# Module 4: Preview generated questions + CSV download
# ---------------------------------------------------------------------------
if st.session_state.get("generated_questions"):
    st.subheader("Preview Generated Questions")

    for i, q in enumerate(st.session_state["generated_questions"], start=1):
        with st.container(border=True):
            st.markdown(f"**Q{i}. {q.get('question', '')}**")
            options = q.get("options", [])
            labels = ["A", "B", "C", "D"]
            for label, opt in zip(labels, options):
                st.write(f"{label}. {opt}")
            st.caption(f"Correct answer: {q.get('correct_answer', 'N/A')}")

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["No.", "Question", "Option A", "Option B", "Option C", "Option D", "Correct Answer"])
    for i, q in enumerate(st.session_state["generated_questions"], start=1):
        opts = q.get("options", [])
        opts_padded = opts + [""] * (4 - len(opts))
        writer.writerow([i, q.get("question", "")] + opts_padded[:4] + [q.get("correct_answer", "")])

    st.download_button(
        label="Download Questions as CSV",
        data=csv_buffer.getvalue(),
        file_name="generated_questions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Module 3: Push generated questions into a Google Form
# ---------------------------------------------------------------------------
if st.session_state.get("generated_questions"):
    form_title = st.text_input("Form title", value="Generated Quiz")

    if st.button("Create Google Form"):
        try:
            responder_link = auth.create_quiz_from_questions(
                token=st.session_state["token"],
                title=form_title,
                questions=st.session_state["generated_questions"],
            )
            st.success("Google Form created!")
            st.write(f"Shareable link: {responder_link}")
        except Exception as e:
            st.error(f"Failed to create Google Form: {e}")