# Simple RAG System over Machine Learning Books

A question-answering system that runs locally and answers questions about machine learning using only the content of five textbooks. It retrieves the most relevant passages from a vector database, gives them to a small language model, and shows the answer together with the books and pages it came from. When the books do not contain a relevant answer, it says so instead of making one up.

## Author

**Name**: Alejandro Cons Andablo <br>
**Affiliation**: Universidad Nacional Autónoma de México (UNAM) <br>
**Course**: Sistemas de Información y Servicios Web <br>
**Contact**: alexmixsep@gmail.com

## Demo

<p align="center">
  <img src="demo.gif" width="100%" alt="Terminal demo of the RAG system answering questions about machine learning with sources and distances">
</p>

The demo shows three kinds of questions:

- **Questions covered by the books**, such as *"What is the difference between supervised and unsupervised learning?"*. The answer is followed by every retrieved passage: book, page and distance (lower means more similar).
- **A question outside the books** (*"What is my name?"*). No passage is close enough, so the language model is never called and the system answers that it found no relevant information.
- **A request for an explanation with an example** (*"Define a neuron..."*), answered from the retrieved context.

## How it works

The system has two stages: indexing the books once, and answering questions.

**Indexing** (`indexate.py`)

1. **Extract.** Each PDF in `docs/` is read page by page with PyMuPDF, keeping the page number.
2. **Chunk.** Each page is cut into chunks of 700 characters that overlap by 100, so an idea that falls on a boundary is not lost.
3. **Embed.** Each chunk becomes a 384-dimensional vector with `all-MiniLM-L6-v2`.
4. **Store.** Chunks, vectors and metadata (book and page) are saved in ChromaDB. Each chunk has an id like `book.pdf-p36-c120`, and saving uses *upsert*, so running the indexer again updates records instead of duplicating them.

**Answering** (`main.py`)

1. **Embed the question** with the same model.
2. **Retrieve** the 10 closest chunks by cosine distance.
3. **Filter.** Chunks with a distance above 0.50 are discarded. If none remain, the system stops here and says it found nothing relevant.
4. **Build the context** with the remaining chunks, each labeled with its book and page.
5. **Generate.** `qwen2.5:3b-instruct`, running in Ollama with temperature 0, answers using only that context. The system prompt tells it not to use outside knowledge, not to invent facts and to say when the context is not enough.
6. **Show the sources:** book, page and distance for every retrieved chunk.

Cosine distance goes from 0 (practically identical) through 1 (unrelated) to 2 (opposite directions).

### Parameters

| Parameter | Value | Where to change it |
|---|---|---|
| Chunk size / overlap | 700 / 100 characters | `chunk_pages` in `src/chunking.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `EMBED_MODEL_NAME` in `src/embeddings.py` |
| Vector database | ChromaDB, folder `database/`, cosine distance | `src/vector_store.py` |
| Chunks retrieved | 10 | `n_result` in `main.py` |
| Distance threshold | 0.50 | `max_distance` in `main.py` |
| Language model | `qwen2.5:3b-instruct`, temperature 0 | `src/generation.py` |

## Technology

| Task | Tool |
|---|---|
| PDF text extraction | PyMuPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| Language model | Qwen2.5 3B Instruct through Ollama |
| Language | Python |

## Requirements

- Linux
- **Python 3.12 or newer** (the code uses f-strings that older versions cannot parse)
- [Ollama](https://ollama.com). Install it with your system's package manager, because uninstalling a manual installation later can be tricky.
- Disk space: the Python dependencies include PyTorch with its CUDA libraries (several GB) and the language model is about 2 GB.

## Installation

Clone the repository and, from its root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct
```

### Documents

The system is built on five open textbooks. `docs/download_docs.txt` lists their sources. To download them with the names used in the demo:

```bash
mkdir -p docs
wget -O docs/course_in_machine_learning.pdf http://ciml.info/dl/v0_99/ciml-v0_99-all.pdf
wget -O docs/statistical_learning.pdf https://www.stat.berkeley.edu/~rabbee/s154/ISLR_First_Printing.pdf
wget -O docs/nn_and_deep_learning.pdf "https://jingyuexing.github.io/Ebook/Machine_Learning/Neural%20Networks%20and%20Deep%20Learning-eng.pdf"
wget -O docs/deep_learning.pdf https://deeplearning.cs.cmu.edu/F20/document/readings/d2l-en.pdf
wget -O docs/data_science.pdf https://assets.openstax.org/oscms-prodcms/media/documents/Principles-of-Data-Science-WEB.pdf
```

The file names matter: they are what the answer shows as the source of each passage.

To use your own documents instead, put your PDFs in `docs/`.

### Indexing

```bash
python indexate.py
```

This extracts, chunks, embeds and stores every PDF in `docs/`. With the five books above, the collection ends up with 10,197 chunks. It only needs to be done once, and again when you add or change documents.

## Usage

```bash
python main.py
```

Type a question and press Enter. Type `q` to quit. The books are in English, so questions work best in English.

Each answer ends with the list of retrieved passages, from the closest to the farthest:

```
- deep_learning.pdf (página 960) | Distancia: 0.2988
- deep_learning.pdf (página 36) | Distancia: 0.3205
```

## Project structure

```
.
├── main.py              question loop: retrieve, filter, generate, show sources
├── indexate.py          builds the vector database from the PDFs in docs/
├── requirements.txt
├── demo.gif
├── docs/
│   └── download_docs.txt    sources of the books (the PDFs are not in the repository)
└── src/
    ├── extract.py       PDF to pages
    ├── chunking.py      pages to chunks
    ├── embeddings.py    embedding model
    ├── vector_store.py  ChromaDB collection
    ├── retrieval.py     search and distance filter
    └── generation.py    prompt and call to the language model
```

The PDFs (`docs/*.pdf`) and the `database/` folder are generated locally and are ignored by Git.