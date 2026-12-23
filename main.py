import os, time, uuid, warnings
from datetime import datetime
import torch
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

Chat_model_name = "Qwen/Qwen2.5-1.5B-Instruct"
Emb_model = "sentence-transformers/all-MiniLM-L6-v2"
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
max_tokens, top_k_memory, max_distance, history_turns, min_words_to_save = 256, 4, 0.65, 3, 3
os.makedirs(db_path, exist_ok = True)

embeder = SentenceTransformer(Emb_model, device = device)
collection = chromadb.PersistentClient(path = db_path).get_or_create_collection(
    name = "chat_memory", metadata = {"hnsw:space": "cosine"})
tokenizer = AutoTokenizer.from_pretrained(Chat_model_name)
chat_model = AutoModelForCausalLM.from_pretrained(Chat_model_name, dtype = dtype).to(device).eval()

def embd_texts(texts):
    if isinstance(texts, str):
        texts = [texts]
    return embeder.encode(texts, normalize_embeddings = True, show_progress_bar = False).tolist()

def chat(messages, max_token = max_tokens, temperature = 0.4):
    prompt = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
    inputs = tokenizer(prompt, return_tensors = "pt").to(device)
    with torch.no_grad():
        out = chat_model.generate(**inputs, max_new_tokens = max_token, do_sample = True, temperature = temperature,
                                  top_p = 0.9, pad_token_id = tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens = True).strip()

def build_memory_record(text, role = "user", kind = "chat"):
    return {"id": str(uuid.uuid4()), "document": text,
            "metadata": {"role": role, "kind": kind, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "created_at": time.time()}}

def add_memory(text, role = "user", kind = "chat"):
    r = build_memory_record(text, role, kind)
    collection.add(ids = [r["id"]], documents = [r["document"]], embeddings = embd_texts(text), metadatas = [r["metadata"]])
    return r["id"]

def search_memory(query, top_k = top_k_memory, kind = None):
    if collection.count() == 0:
        return []
    extra = {"where": {"kind": kind}} if kind else {}
    res = collection.query(query_embeddings = embd_texts(query), n_results = min(top_k, collection.count()), **extra)
    return [{"text": d, "metadata": m, "distance": x}
            for d, m, x in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

def delete_memory(memory_id):
    collection.delete(ids = [memory_id])

SYSTEM_PROMPT = (
    "You are a friendly assistant with long-term memory, built with Qwen2.5 and ChromaDB. "
    "Your name is MemoryBot. You are not Claude or ChatGPT. "
    "You will be given relevant memories retrieved from a vector database. "
    "The memories are written in first person by the user, so answer using 'you' and 'your'. "
    "Answer only using the memories given. "
    "If the memories do not contain the answer, say you do not know. "
    "Never make up names, numbers or facts. "
    "Keep answers short and clear.")

question_words = ("what", "who", "whom", "whose", "when", "where", "why", "how", "which", "is", "are", "was",
                  "were", "do", "does", "did", "can", "could", "will", "would", "should", "tell", "give", "show", "explain")
identity_replies = {
    "who are you": "I am MemoryBot, a chatbot with long-term memory, built with Qwen2.5 and ChromaDB.",
    "what are you": "I am MemoryBot, a chatbot with long-term memory, built with Qwen2.5 and ChromaDB.",
    "what is your name": "I am MemoryBot, a chatbot with long-term memory.",
    "what's your name": "I am MemoryBot, a chatbot with long-term memory."}
chat_history = []

def is_question(text):
    t = text.strip().lower()
    return t.endswith("?") or t.split()[0] in question_words

def build_context(query):
    memories = [m for m in search_memory(query) if m["distance"] <= max_distance]
    memory_text = "\n".join("- " + m["text"] for m in memories) or "No relevant memories found."
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\nRelevant memories:\n" + memory_text}]
    messages += chat_history[-history_turns * 2:]
    messages.append({"role": "user", "content": query})
    return messages, memories

def answer(query):
    key = query.strip().lower().rstrip("?").strip()
    if key in identity_replies:
        return identity_replies[key], []
    messages, memories = build_context(query)
    if is_question(query):
        reply = chat(messages) if memories else "I don't have that in my memory yet. Tell me and I will remember it."
    else:
        if len(query.split()) >= min_words_to_save:
            add_memory(query)
        reply = "Okay, I will remember that."
    chat_history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": reply}])
    return reply, memories

seed_facts = [
    "My name is Alex.",
    "I live in Chennai, Tamil Nadu.",
    "I am learning data science and machine learning.",
    "My favourite sport is cricket."]

def seed_memory():
    if not collection.get(where = {"kind": "fact"})["ids"]:
        for fact in seed_facts:
            add_memory(fact, role = "system", kind = "fact")

def show_search(query):
    results = search_memory(query)
    if not results:
        print("No memories found.")
    for m in results:
        print(f"{m['distance']:.3f} | {m['metadata']['kind']} | {m['metadata']['timestamp']} | {m['text']}")

def inspect_db(limit = 20):
    data = collection.get(limit = limit, include = ["documents", "metadatas", "embeddings"])
    print("Total memories:", collection.count(), "| Vector size:", len(data["embeddings"][0]) if data["ids"] else 0)
    for i, doc, m in zip(data["ids"], data["documents"], data["metadatas"]):
        print(i[:8], "|", m["role"], "|", m["kind"], "|", m["timestamp"], "|", doc)

def persistence_check():
    metas = collection.get(include = ["metadatas"])["metadatas"]
    kinds = {}
    for m in metas:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    print("Memories saved on disk:", len(metas), "| By kind:", kinds)

def reset_all():
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids = ids)
    seed_memory()

def chat_loop():
    print("Chatbot ready. Commands: /search <text>, /inspect, /persist, /clear, /reset, exit")
    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break
        if query.startswith("/search"):
            show_search(query[7:].strip() or "memory")
        elif query == "/inspect":
            inspect_db()
        elif query == "/persist":
            persistence_check()
        elif query == "/clear":
            collection.delete(where = {"kind": "chat"})
            print("Chat memories cleared. Total memories now:", collection.count())
        elif query == "/reset":
            reset_all()
            print("Database reset. Total memories now:", collection.count())
        else:
            reply, used = answer(query)
            print("Bot:", reply, f"\n   (memories used: {len(used)})")

if __name__ == "__main__":
    print("Memories on disk at start:", collection.count())
    seed_memory()
    chat_loop()