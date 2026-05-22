import streamlit as st
import tempfile
import os
import time
import gc 
from concurrent.futures import ThreadPoolExecutor

# ML Imports
from sentence_transformers import SentenceTransformer

# Local Imports
from pdf_loader import load_pdf
from chunker import chunk_pages
from embedder import build_vector_store
from rag import ask_rag_stream

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Pro ChatPDF",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# --- CACHED RESOURCES ---
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# --- SIDEBAR ---
with st.sidebar:
    st.title("🤖 Pro ChatPDF")
    st.caption("Local RAG with Ollama")
    st.divider()
    
    with st.expander("⚙️ Model Settings", expanded=False):
        model_choice = st.selectbox(
            "LLM Model", 
            ["mistral", "llama3.2:1b", "llama3.2:3b", "gemma:2b"], 
            index=0
        )
        temp_val = st.slider("Creativity", 0.0, 1.0, 0.3)
    
    st.subheader("📄 Documents")
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("🔄 Process", type="primary")
    with col2:
        clear_btn = st.button("🗑️ Clear Chat")

    if clear_btn:
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.session_state.processed_files = []
        gc.collect() # Force Garbage Collection
        st.toast("Chat and Memory Cleared!", icon="🧹")
        st.rerun()

    if st.session_state.vector_store:
        st.success(f"📚 Ready: {len(st.session_state.processed_files)} Files")

# --- PROCESSING LOGIC ---
def process_pdfs(files):
    if not files:
        st.warning("Please upload files first.")
        return None, None

    all_pages = []
    start_time = time.time()
    
    with st.status("🚀 Processing Documents...", expanded=True) as status:
        
        # 1. Read
        status.write("📖 Reading PDF files...")
        def read_file(pdf_file):
            pdf_file.seek(0)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.read())
                tmp_path = tmp.name
            try:
                pages = load_pdf(tmp_path)
                for p in pages: p["filename"] = pdf_file.name
                return pages
            finally:
                if os.path.exists(tmp_path): os.unlink(tmp_path)

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(read_file, files))
            for p in results: all_pages.extend(p)
        
        # 2. Chunk
        status.write(f"✂️ Chunking {len(all_pages)} pages...")
        chunks = chunk_pages(all_pages)
        
        # 3. Embed
        status.write(f"🧠 Generating embeddings for {len(chunks)} chunks...")
        vector_store = build_vector_store(chunks, embedding_model)
        
        status.update(label=f"✅ Done! ({time.time() - start_time:.2f}s)", state="complete", expanded=False)
    
    return vector_store, [f.name for f in files]

if process_btn and uploaded_files:
    vs, filenames = process_pdfs(uploaded_files)
    if vs:
        st.session_state.vector_store = vs
        st.session_state.processed_files = filenames
        st.rerun()

# --- CHAT AREA ---
if not st.session_state.messages and not st.session_state.vector_store:
    st.title("👋 Welcome to Pro ChatPDF")
    st.markdown("Upload PDFs in the sidebar and click **Process** to start.")
else:
    st.header("💬 Chat with Documents")
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar="🧑‍💻" if message["role"] == "user" else "🤖"):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("🔍 Verified Sources"):
                    for s in message["sources"]:
                        st.markdown(f"**{s['filename']}** (Page {s['page']})")
                        st.caption(s['snippet'])

    if question := st.chat_input("Ask a question..."):
        if st.session_state.vector_store is None:
            st.error("⚠️ Please process PDFs first.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(question)

            with st.chat_message("assistant", avatar="🤖"):
                response_placeholder = st.empty()
                full_response = ""
                final_sources = []
                
                stream_gen = ask_rag_stream(
                    st.session_state.vector_store, 
                    question,
                    embedding_model,
                    history=st.session_state.messages,
                    model_name=model_choice,
                    temperature=temp_val
                )
                
                try:
                    for token, sources in stream_gen:
                        if sources:
                            final_sources = sources
                        elif token:
                            full_response += token
                            response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    
                    if final_sources:
                        with st.expander("🔍 Verified Sources"):
                            for s in final_sources:
                                st.markdown(f"**{s['filename']}** (Page {s['page']})")
                                st.caption(s['snippet'])

                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": final_sources
                    })
                    
                except Exception as e:
                    st.error(f"Error: {e}")