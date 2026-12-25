
from src.generation.gemini_client import generate_text
from src.retrieval.hybrid_retrieval import hybrid_search
from src.caching.response_cache import ResponseCache


MIN_SEMANTIC_SIMILARITY = 20.0

# Reuse one cache instance throughout the application.
_response_cache = None


def get_response_cache():
    global _response_cache

    if _response_cache is None:
        _response_cache = ResponseCache(
            similarity_threshold=0.85
        )

    return _response_cache


def build_context(retrieved_chunks):
    """Build context with unique source references."""

    context_parts = []
    sources = []
    source_to_citation = {}

    for chunk in retrieved_chunks:
        title = chunk.get("title", "Unknown title")
        source_url = chunk.get("source_url", "")
        text = chunk.get("text", "").strip()

        if not text:
            continue

        source_key = source_url or title

        if source_key not in source_to_citation:
            citation_number = f"[{len(sources) + 1}]"
            source_to_citation[source_key] = citation_number

            sources.append({
                "citation": citation_number,
                "title": title,
                "source_url": source_url
            })

        citation_number = source_to_citation[source_key]

        context_parts.append(
            f"[Source {citation_number}]\n"
            f"Title: {title}\n"
            f"URL: {source_url}\n"
            f"Content:\n{text}"
        )

    return "\n\n".join(context_parts), sources


def is_relevant_context(retrieved_chunks):
    """Check whether retrieved context is sufficiently relevant."""

    if not retrieved_chunks:
        return False

    scores = []

    for chunk in retrieved_chunks:
        score = chunk.get("semantic_similarity", 0)

        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0

        scores.append(score)

    if not scores:
        return False

    return max(scores) >= MIN_SEMANTIC_SIMILARITY


def generate_answer(question, retrieved_chunks=None, use_cache=True):
    """
    Generate a grounded answer using retrieved knowledge.
    Supports exact and semantic response caching.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    cache = None

    # 1. Check cache before retrieval.
    if use_cache:
        try:
            cache = get_response_cache()
            cached_response = cache.get(question)

            if cached_response is not None:
                print(
                    f"Response cache hit: "
                    f"{cached_response['cache_type']}"
                )
                return cached_response

        except Exception as error:
            print(f"Cache lookup warning: {error}")

    # 2. Retrieve relevant knowledge.
    if retrieved_chunks is None:
        retrieved_chunks = hybrid_search(question)

    # 3. Handle empty retrieval.
    if not retrieved_chunks:
        return {
            "answer": (
                "I could not find relevant information "
                "in the knowledge base to answer this question."
            ),
            "sources": [],
            "retrieved_chunks": []
        }

    # 4. Handle out-of-scope questions.
    if not is_relevant_context(retrieved_chunks):
        return {
            "answer": (
                "This question appears to be outside the scope "
                "of the available knowledge base. I can currently "
                "answer questions related to the documents available "
                "in the knowledge base."
            ),
            "sources": [],
            "retrieved_chunks": retrieved_chunks
        }

    context, sources = build_context(retrieved_chunks)

    if not context:
        return {
            "answer": (
                "The knowledge base does not contain sufficient "
                "information to answer this question."
            ),
            "sources": [],
            "retrieved_chunks": retrieved_chunks
        }

    # 5. Generate answer using Gemini.
    prompt = f"""
You are Cognify AI, an enterprise knowledge assistant.

Answer the user's question using ONLY the provided context.

STRICT RULES:
1. Do not invent facts or use outside knowledge.
2. If the context does not contain enough information,
   clearly say that the knowledge base does not provide
   sufficient information.
3. Cite factual statements using source numbers such as [1].
4. Only cite sources that actually support the statement.
5. Give a clear and concise answer.
6. If sources disagree, mention the disagreement.
7. Do not answer unrelated questions using general knowledge.

KNOWLEDGE BASE CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    answer = generate_text(prompt, temperature=0.2)

    response = {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks
    }

    # 6. Cache only successfully generated grounded answers.
    if use_cache and cache is not None and answer:
        try:
            cache.set(question, response)
            print("Response saved to cache.")
        except Exception as error:
            print(f"Cache save warning: {error}")

    return response
