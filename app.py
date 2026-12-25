
import streamlit as st

from src.retrieval.semantic_search import semantic_search
from src.retrieval.bm25_search import bm25_search
from src.retrieval.hybrid_retrieval import hybrid_search
from src.generation.answer_generator import generate_answer


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Cognify AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Cognify AI")
st.subheader("Enterprise Knowledge Intelligence")

st.write(
    "Search your Python knowledge base using semantic, "
    "keyword-based, or hybrid retrieval and generate "
    "grounded AI answers."
)


# ----------------------------------
# SESSION STATE INITIALIZATION
# ----------------------------------

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "search_query" not in st.session_state:
    st.session_state.search_query = None

if "ai_response" not in st.session_state:
    st.session_state.ai_response = None

if "search_method" not in st.session_state:
    st.session_state.search_method = None


# ----------------------------------
# CLEAR OLD SEARCH DATA
# ----------------------------------

def clear_search_state():
    st.session_state.search_results = None
    st.session_state.search_query = None
    st.session_state.ai_response = None
    st.session_state.search_method = None


# ----------------------------------
# SEARCH SETTINGS
# ----------------------------------

st.sidebar.header("Search Settings")

method = st.sidebar.selectbox(
    "Choose Retrieval Method",
    ["Hybrid Search", "Semantic Search", "BM25 Search"],
    on_change=clear_search_state
)

search_functions = {
    "Semantic Search": semantic_search,
    "BM25 Search": bm25_search,
    "Hybrid Search": hybrid_search
}

st.sidebar.markdown("---")

st.sidebar.info(
    "Cognify AI uses Sentence Transformers, ChromaDB, "
    "BM25, Reciprocal Rank Fusion and Gemini."
)


# ----------------------------------
# QUESTION INPUT
# ----------------------------------

query = st.text_input(
    "Enter your question",
    placeholder="Example: How do I handle errors in Python?",
    on_change=clear_search_state
)


# ----------------------------------
# 1. SEARCH KNOWLEDGE BASE
# ----------------------------------

if st.button("Search Knowledge Base", type="primary"):

    if not query.strip():
        st.warning("Please enter a question before searching.")

    else:
        try:
            with st.spinner("Searching knowledge base..."):

                results = search_functions[method](query.strip())

            st.session_state.search_results = results
            st.session_state.search_query = query.strip()
            st.session_state.ai_response = None
            st.session_state.search_method = method

        except Exception as error:
            st.error("An error occurred while searching.")
            st.exception(error)


# ----------------------------------
# 2. DISPLAY SEARCH RESULTS
# ----------------------------------

has_current_results = (
    st.session_state.search_method == method
    and st.session_state.search_query == query.strip()
)

results = (
    st.session_state.search_results
    if has_current_results
    else None
)

if results is not None:

    st.markdown(f"### Search Results — {method}")

    if not results:
        st.warning("No relevant documents found.")

    else:
        unique_results = []
        seen_sources = set()

        for result in results:
            source = result.get("source_url", "")

            if source not in seen_sources:
                seen_sources.add(source)
                unique_results.append(result)

        st.write(
            f"Found **{len(unique_results)} unique documents**."
        )

        for index, result in enumerate(unique_results, start=1):

            title = result.get("title", f"Result {index}")
            source = result.get("source_url", "")

            content = (
                result.get("text")
                or result.get("content")
                or result.get("chunk")
                or "No text content available."
            )

            with st.expander(
                f"{index}. {title}",
                expanded=(index == 1)
            ):

                if source:
                    st.markdown(
                        f"**Source:** [{source}]({source})"
                    )

                score = (
                    result.get("semantic_similarity")
                    if result.get("semantic_similarity") is not None
                    else result.get("similarity")
                )

                if score is None:
                    score = result.get("score")

                if score is None:
                    score = result.get("bm25_score")

                if score is not None:
                    st.write(f"**Retrieval Score:** {score}")

                st.markdown("**Retrieved Content:**")
                st.write(content)


# ----------------------------------
# 3. GENERATE GROUNDED AI ANSWER
# ----------------------------------

if results:

    st.markdown("---")
    st.subheader("AI Answer Generation")

    if method == "Hybrid Search":

        st.caption(
            "Generate an answer grounded in the retrieved knowledge "
            "base using Gemini."
        )

        if st.button("Generate AI Answer", type="primary"):

            try:
                with st.spinner("Generating grounded AI answer..."):

                    response = generate_answer(
                        question=st.session_state.search_query,
                        retrieved_chunks=results
                    )

                st.session_state.ai_response = response

            except Exception as error:
                st.error(
                    "Unable to generate the AI answer. "
                    "Please check Gemini API availability and configuration."
                )
                st.exception(error)

    else:

        st.info(
            "AI Answer Generation currently uses Hybrid Search. "
            "Your selected retrieval method is available for "
            "document search. Select Hybrid Search to generate "
            "a grounded AI answer."
        )


# ----------------------------------
# 4. DISPLAY AI ANSWER AND SOURCES
# ----------------------------------

response = st.session_state.ai_response

if response and has_current_results and method == "Hybrid Search":

    st.markdown("---")
    st.subheader("Cognify AI Response")

    st.markdown(response.get("answer", "No answer generated."))

    sources = response.get("sources", [])

    if sources:

        st.markdown("### Sources")

        for source in sources:

            citation = source.get("citation", "")
            title = source.get("title", "Unknown source")
            url = source.get("source_url", "")

            if url:
                st.markdown(
                    f"**{citation} {title}** — [{url}]({url})"
                )
            else:
                st.write(f"**{citation} {title}**")

    else:
        st.caption("No supporting sources were returned.")


# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("---")

st.caption(
    "Cognify AI | Python • Machine Learning • Generative AI"
)
