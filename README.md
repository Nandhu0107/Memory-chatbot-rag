# Memory Chatbot with RAG

A command-line chatbot that remembers what the user tells it. Statements are embedded and stored in ChromaDB, and relevant memories are retrieved to answer later questions, including after a restart.

## How It Works

1. Statements of three or more words are embedded with `all-MiniLM-L6-v2` and saved to a persistent ChromaDB collection.
2. Questions retrieve up to four memories by cosine distance; matches further than 0.65 are ignored.
3. `Qwen2.5-1.5B-Instruct` answers from those memories and the last three conversation turns.
4. If nothing relevant is found, the bot says so instead of calling the model.

## Getting Started

```bash
git clone https://github.com/Nandhu0107/memory-chatbot-rag.git
cd memory-chatbot-rag
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python main.py
```

Models are downloaded on first run. CUDA is used when available. Edit `seed_facts` in `main.py` to change the starting memories.

## Commands

| Command | Action |
|---|---|
| `/search <text>` | Show the closest memories and their distances |
| `/inspect` | List stored memories |
| `/persist` | Count memories saved on disk |
| `/clear` | Delete chat memories, keeping seed facts |
| `/reset` | Delete everything and restore seed facts |
| `exit` | Quit |

## Limitations

Questions are detected with simple keyword rules, and retrieval quality has not been formally benchmarked.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
