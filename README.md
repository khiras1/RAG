# RAG System Implementation

This project implements a comprehensive Retrieval-Augmented Generation (RAG) system, demonstrating the complete pipeline from data preparation through retrieval to generation. The implementation is based on modern NLP techniques using Hugging Face transformers, FAISS for efficient similarity search, and LangChain for orchestration.

## Overview

The notebook (`RAG_System.ipynb`) contains a complete RAG system implementation divided into two main parts:

### Part 1: Retrieval Components Analysis
- **Tutorial with Hugging Face**: Loading and processing GitHub issues dataset
- **Bi-Encoder Analysis**: Evaluating sentence transformers for semantic search
- **FAISS vs Brute-Force**: Performance comparison for similarity search
- **Re-Ranker Analysis**: Cross-encoder implementation for improved ranking
- **Evaluation Metrics**: Implementation of Recall@K, MRR, MAP@K, NDCG@K

### Part 2: Complete RAG Pipeline
- **Data Preparation**: IMDB movie reviews dataset processing
- **Embedding Generation**: Creating vector representations for documents
- **Index Construction**: FAISS indexing for efficient retrieval
- **LangChain Integration**: Prompt engineering and LLM orchestration
- **End-to-End RAG**: Complete retrieval + generation pipeline

## Key Features

- **Efficient Retrieval**: FAISS-based similarity search with optional re-ranking
- **Modern Embeddings**: Sentence transformers (multi-qa-mpnet-base-dot-v1)
- **Advanced Re-Ranking**: Cross-encoder (ms-marco-MiniLM-L-6-v2) for improved accuracy
- **LLM Integration**: LangChain with OpenAI/Clarin API (Llama 3.1)
- **Comprehensive Evaluation**: Multiple metrics for retrieval quality assessment
- **Visualization**: Performance comparisons and result analysis

## Technologies Used

- **Core Libraries**: PyTorch, NumPy, Pandas, Matplotlib
- **NLP**: Transformers, Sentence Transformers, Datasets
- **Search**: FAISS for vector similarity search
- **LLM Framework**: LangChain, OpenAI API
- **Data**: Hugging Face Datasets (GitHub issues, SQuAD, IMDB)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd RAG
```

2. Install dependencies:
```bash
pip install torch numpy pandas matplotlib faiss-cpu datasets sentence-transformers transformers langchain-openai python-dotenv
```

3. Set up environment variables:
Create a `.env` file with your API keys:
```
CLARINPL=your_clarin_api_key
```

## Usage

Open the Jupyter notebook and run the cells sequentially:

```bash
jupyter notebook RAG_System.ipynb
```

The notebook is self-contained and includes:
- Data loading and preprocessing
- Model training/inference
- Evaluation and visualization
- Example queries and results

## Project Structure

```
RAG/
├── RAG_System.ipynb          # Main implementation notebook
├── answers_embeddings.pt     # Pre-computed embeddings (generated)
├── imdb_embeddings.pt        # IMDB embeddings (generated)
└── README.md                 # This file
```

## Key Components

### 1. Embedding Models
- **Bi-Encoder**: `sentence-transformers/multi-qa-mpnet-base-dot-v1`
- **Cross-Encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2`

### 2. Datasets
- **GitHub Issues**: For initial retrieval tutorial
- **SQuAD**: For retriever evaluation
- **IMDB Reviews**: For RAG demonstration

### 3. Evaluation Metrics
- Recall@K: Hit rate for top-K results
- MRR: Mean Reciprocal Rank
- MAP@K: Mean Average Precision
- NDCG@K: Normalized Discounted Cumulative Gain

## Results

The implementation demonstrates:
- **Performance Gains**: FAISS provides significant speedup over brute-force search
- **Quality Improvement**: Re-ranking enhances retrieval accuracy
- **RAG Effectiveness**: Context-augmented generation produces relevant answers

## Academic Context

This project was developed as "Lista 3" (Assignment 3), Natural Language Processing course, showcasing practical implementation of state-of-the-art RAG techniques.

## License

This project is for educational purposes. Please ensure compliance with dataset licenses and API terms of service.