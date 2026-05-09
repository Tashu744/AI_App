import os
import tempfile
import tomllib
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from streamlit.errors import StreamlitSecretNotFoundError

_APP_DIR = Path(__file__).resolve().parent
_SESSION_OPENAI_KEY = "_persisted_openai_api_key"

try:
    from dotenv import load_dotenv

    load_dotenv(_APP_DIR / ".env")
except ImportError:
    pass


def _key_from_app_secrets_toml() -> str:
    path = _APP_DIR / ".streamlit" / "secrets.toml"
    if not path.is_file():
        return ""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, ValueError):
        return ""
    raw = data.get("OPENAI_API_KEY")
    return str(raw).strip() if raw is not None else ""


def _resolve_openai_api_key() -> str:
    pasted = (st.session_state.get(_SESSION_OPENAI_KEY) or "").strip()
    if pasted:
        return pasted

    env = (os.getenv("OPENAI_API_KEY") or "").strip()
    if env:
        return env

    disk = _key_from_app_secrets_toml()
    if disk:
        return disk

    try:
        raw = st.secrets.get("OPENAI_API_KEY")
        return str(raw).strip() if raw is not None else ""
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return ""


st.set_page_config(page_title="RAG Chat App", page_icon="🤖", layout="wide")

openai_api_key = _resolve_openai_api_key()

if not openai_api_key:
    secrets_path = _APP_DIR / ".streamlit" / "secrets.toml"
    st.warning(
        "No OpenAI API key detected. Paste your key below, or configure a file (see expandable section)."
    )
    pasted = st.text_input(
        "OpenAI API key",
        type="password",
        help="Stored only in this browser session (Streamlit session state). Prefer .env or secrets.toml for repeatable setup.",
        key="_openai_key_input_field",
    )
    if st.button("Continue"):
        if pasted.strip():
            st.session_state[_SESSION_OPENAI_KEY] = pasted.strip()
            st.rerun()
        else:
            st.error("Enter a non-empty API key.")

    with st.expander("Or set OPENAI_API_KEY via file / environment"):
        st.markdown(
            f"- **Recommended:** copy `.streamlit/secrets.toml.example` to `{secrets_path}` "
            "and replace the placeholder value.\n\n"
            "- Create `.env` in the app folder: `OPENAI_API_KEY=sk-...`\n\n"
            "- Right now there is **no** `secrets.toml` or `.env` in your project folder, "
            "so the app cannot read a key until you add one.\n\n"
            "Restart Streamlit after editing files."
        )
    st.stop()

# 🎯 Sidebar
with st.sidebar:
    st.title("📂 Upload Document")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.session_state.db = None
        st.success("Chat cleared!")

# 🧠 Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "db" not in st.session_state:
    st.session_state.db = None

# 🏠 Main Title
st.title("🤖 Chat with Your PDF")
st.caption("Ask questions and get answers with sources")

# 📄 Process PDF
if uploaded_file:

    if st.session_state.db is None:

        with st.spinner("Processing PDF... ⏳"):

            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                file_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(file_path)
            documents = loader.load()

            # Split into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            chunks = splitter.split_documents(documents)

            # Create embeddings + vector DB
            embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
            st.session_state.db = FAISS.from_documents(chunks, embeddings)

        st.success("✅ Document ready!")

    db = st.session_state.db

    # 💬 Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 💬 Input box
    user_input = st.chat_input("Ask a question...")

    if user_input:

        # Show user message
        st.chat_message("user").markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # 🔄 Processing
        with st.spinner("Thinking... 🤔"):

            # Retrieve relevant chunks
            results = db.similarity_search(user_input, k=3)
            context = "\n\n".join([doc.page_content for doc in results])

            # LLM
            llm = ChatOpenAI(openai_api_key=openai_api_key)

            response = llm.invoke(f"""
You are a helpful assistant.
Answer ONLY from the context.
If not found, say "Not found in document".

Context:
{context}

Question:
{user_input}
""")

        # Show assistant response
        st.chat_message("assistant").markdown(response.content)
        st.session_state.messages.append({"role": "assistant", "content": response.content})

        # 📌 Sources Section
        st.markdown("### 📌 Sources")

        for i, doc in enumerate(results):
            page = doc.metadata.get("page", "Unknown")

            st.markdown(f"""
            <div style="
                border:1px solid #ddd;
                padding:12px;
                border-radius:12px;
                margin-bottom:10px;
                background-color:#f9f9f9;
            ">
            <b>Source {i+1} (Page {page})</b><br><br>
            {doc.page_content[:300]}...
            </div>
            """, unsafe_allow_html=True)

else:
    st.info("👈 Upload a PDF from sidebar to start")