```markdown
# ASK_WHO — WHO Guideline Recommendation Guidance Application (RGA) ⚕️

## 📘 Overview
**ASK_WHO** is an intelligent, AI-powered application designed to streamline access to and interpretation of **World Health Organization (WHO)** guidelines. It acts as a specialized assistant for medical professionals, researchers, and policymakers, enabling them to efficiently navigate complex recommendations.

The system employs a powerful combination of **document retrieval**, **semantic search (FAISS, BM25)**, and cutting-edge **conversational AI** models to deliver context-aware and accurate answers from the official WHO corpus.

---

## 🧠 Core Features
* **WHO Guideline Search and Retrieval:** Rapidly locate relevant documents and recommendations.
* **Hybrid Retrieval:** Utilizes both **BM25** (keyword-based) and **FAISS** (semantic vector search) for high-accuracy results.
* **Conversational Interface:** An intuitive, chat-based interface powered by **Large Language Models (LLMs)**.
* **Contextual Reasoning:** Provides deep analysis, document summarization, and concise answers based on the retrieved context.
* **Extensible Architecture:** Designed to easily integrate new WHO datasets and guidelines.

---

## ⚙️ Project Structure
The repository is structured to separate concerns, making development and maintenance straightforward:

```

ASK\_WHO/
├── backend/            \# Backend services and APIs for core logic
├── frontend/           \# User interface components and Streamlit app logic
├── data/               \# Raw WHO guideline documents and dataset files
├── faiss\_store/        \# Vector database indices for semantic search
├── who/                \# WHO-specific document processing and parsing modules
├── src/                \# Core logic, helper utilities, and abstract modules
├── notebook/           \# Jupyter notebooks for experiments and data exploration
├── app.py              \# Main application entry point (e.g., FastAPI/Flask)
├── groq\_api\_test.py    \# Script for testing the Groq LLM API integration
├── requirements.txt    \# Python dependency list
├── pyproject.toml      \# Project configuration (e.g., using Poetry/Rye)
├── .env.example        \# Template for environment variables
└── README.md           \# This project documentation file

````

---

## 🚀 Setup & Execution

### 1️⃣ Prerequisites
Ensure the following are installed on your system:
* **Python 3.10+**
* **`pip`** or **`uv`** for dependency management.
* *(Recommended on Windows: WSL 2 with Ubuntu 22.04+)*

### 2️⃣ Clone the Repository
```bash
git clone [https://github.com/yourusername/ask_who.git](https://github.com/yourusername/ask_who.git)
cd ask_who
````

### 3️⃣ Create and Activate Virtual Environment

Using a virtual environment is crucial for managing dependencies.

```bash
python -m venv .venv
# On Linux/Mac:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 5️⃣ Configure Environment Variables

Create a file named **`.env`** in the root directory and populate it with your API keys. *Do not commit this file.* Use the provided `WHO_API_KEY` placeholder file to guide you.

```
# .env file content example:
OPENAI_API_KEY=your_openai_key_here
GROQ_API_KEY=your_groq_key_here
# Add other necessary keys (e.g., database connection strings)
```

### 6️⃣ Run the Core Application

Start the main backend service.

```bash
python app.py
```

### 7️⃣ Run the Streamlit Interface (Frontend)

Launch the user interface for interaction.

```bash
streamlit run app_streamlit.py
```

### 8️⃣ (Optional) Test LLM API Integration

Verify that the Groq model is working correctly.

```bash
python groq_api_test.py
```

-----

## 📂 Data & Models

  * **Guideline Source:** WHO guideline documents are stored in the `/data` directory.
  * **Vector Index:** Embeddings and FAISS search indices are compiled and stored in `/faiss_store`.
  * **Cache:** Retrieval-specific data, such as the inverted index for BM25, is cached in `/bm25_cache.pkl`.

## 🧪 Notebooks

The `/notebook` folder contains exploratory and developmental Jupyter notebooks:

  * `data_preprocessing.ipynb`: Scripts for processing and cleaning raw WHO data.
  * `retrieval_evaluation.ipynb`: Benchmarking and testing retrieval accuracy for hybrid search.
  * `pipeline_tuning.ipynb`: Experiments for fine-tuning query pipelines and LLM prompts.

-----

## 🤝 Contributors

This project was developed as part of the **WHO RGA Initiative**, dedicated to combining advanced AI technology with global health policy support to improve decision-making worldwide.

-----

## 📜 License

This project is open-source and distributed under the **MIT License**.

-----

## 🏁 Future Work

We are actively working on the following enhancements:

  * **Multilingual Support:** Integration with multilingual WHO datasets to serve a global audience.
  * **Advanced Summarization:** Improving the fidelity and conciseness of document summaries.
  * **Citation Tracking:** Implementing robust citation tracking and referencing for all generated answers.
  * **Interactive Dashboard:** Developing a web-based visualization dashboard for research insights and trend analysis.