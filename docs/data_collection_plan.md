# Cognify AI - Data Collection Plan

## 1. Objective

To build a curated technical knowledge base for a Retrieval-Augmented Generation (RAG) system.

The current implementation focuses on official Python documentation. The knowledge base is designed to support future expansion into Machine Learning and Generative AI documentation.

The collected information is used for document ingestion, text processing, embedding generation, retrieval and evaluation.

## 2. Data Sources

### Python Programming

**Source:** Official Python Documentation

**URL:** https://docs.python.org/3/tutorial/

**Topics covered or targeted:**
- Python fundamentals
- Data types
- Control flow
- Functions
- Error handling and exceptions
- Modules and packages

The current dataset contains curated Python documentation pages collected from the official documentation website.

### Future Data Sources

The following sources are planned for future knowledge-base expansion. They are not part of the current ingested dataset.

**Machine Learning**

Source: Scikit-learn Documentation

URL: https://scikit-learn.org/stable/user_guide.html

Planned topics:
- Supervised learning
- Classification
- Regression
- Model evaluation
- Data preprocessing

**Generative AI**

Source: Hugging Face Documentation

URL: https://huggingface.co/docs

Planned topics:
- Transformers
- Tokenization
- Embeddings
- Large Language Models
- Natural Language Processing

## 3. Initial Dataset

The current implementation uses a curated collection of official Python documentation pages.

The dataset is stored locally as structured JSON files.

The collection is not claimed to contain 24 documents or an equal distribution across Python, Machine Learning and Generative AI.

The actual number of documents may change as additional pages are collected and processed.

## 4. Data Collection Method

The ingestion pipeline uses the following approach:

1. Collect publicly available technical documentation.
2. Retrieve page content from the official documentation source.
3. Extract relevant HTML content.
4. Preserve document titles and source URLs.
5. Clean unnecessary HTML elements.
6. Generate content hashes for duplicate detection.
7. Store processed document data in structured JSON files.

## 5. Data Preprocessing

The collected data undergoes the following preprocessing steps:

1. HTML content extraction.
2. Removal of unnecessary elements such as navigation and scripts.
3. Text cleaning and whitespace normalization.
4. Removal of empty content.
5. Duplicate detection using SHA-256 content hashing.
6. Text chunking with configurable chunk size and overlap.
7. Preservation of source metadata.
8. Generation of embeddings for processed chunks.

**Current chunking configuration:**
- Chunk size: 500 words
- Chunk overlap: 75 words

Alternative chunk configurations are evaluated separately in the chunk-size experiment.

## 6. Metadata Design

Document-level metadata includes:

- Document ID
- Document title
- Source URL
- Knowledge domain
- Content hash

Chunk-level metadata includes:

- Chunk ID
- Document ID
- Chunk index
- Text content
- Source URL
- Document title
- Domain

Metadata is preserved to support retrieval, source traceability and answer citations.

## 7. Data Quality Considerations

- Prefer official and trustworthy documentation sources.
- Preserve technical terminology and original meaning.
- Avoid collecting irrelevant content.
- Detect duplicate documents using content hashing.
- Preserve original source URLs.
- Check extracted content before embedding generation.
- Maintain consistent document and chunk metadata.

## 8. Storage and Output

The ingestion pipeline produces structured document and chunk data in JSON format.

Processed text chunks are converted into embeddings using Sentence Transformers.

The generated embeddings and associated metadata are stored in the ChromaDB collection named `knowledge_base`.

The resulting knowledge base is used by semantic search, BM25 retrieval and hybrid retrieval components.

## 9. Limitations and Future Improvements

- The current dataset focuses primarily on Python documentation.
- Machine Learning and Generative AI documentation are planned future additions.
- The available corpus is relatively small and may limit retrieval generalization.
- Additional official documentation sources can be integrated.
- Larger and more diverse datasets can improve retrieval evaluation.
- Periodic data refresh and source validation can improve knowledge-base quality.