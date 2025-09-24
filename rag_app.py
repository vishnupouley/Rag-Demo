from typing import List, Dict, Tuple
from dotenv import load_dotenv
import gradio as gr
import textwrap
import os

from llm_client import LLMClient
from retriever import Retriever

# -----------------------------------
# Config & environment
# -----------------------------------
load_dotenv()

# Tokens / model settings
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
if not HUGGINGFACE_TOKEN:
    raise ValueError("Please set HUGGINGFACE_API_TOKEN in .env")

HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "google/flan-t5-large")  # a chat-capable model

LOCAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# -----------------------------------
# Context + provenance builder (must be before its usage)
# -----------------------------------
def build_context_with_provenance(top_items: List[Tuple[int, float]], paragraphs: List[str], max_chars: int = 2500) -> Tuple[str, List[str]]:
    """
    top_items: list of (index, score)
    paragraphs: list of all paragraphs corresponding to indices
    Returns:
      - context string: concatenation of top paragraphs (may truncate if too long)
      - sources: list of provenance strings (idx + score + snippet)
    """
    sources = []
    parts = []
    for (idx, score) in top_items:
        # safety: check idx in range
        if idx < 0 or idx >= len(paragraphs):
            continue
        txt = paragraphs[idx]
        parts.append(txt)
        snippet = txt[:200].replace("\n", " ").strip()
        sources.append(f"[{idx}] score={score:.4f} : {snippet}...")
    context = "\n\n".join(parts)
    if len(context) > max_chars:
        context = context[:max_chars] + " ... (truncated)"
    return context, sources

# -----------------------------------
# Gradio UI with history
# -----------------------------------
def create_app_chat():
    retriever = Retriever(embed_model_name=LOCAL_EMBED_MODEL)
    llm = LLMClient(hf_token=HUGGINGFACE_TOKEN, hf_chat_model=HF_CHAT_MODEL)

    with gr.Blocks() as demo:
        gr.Markdown("# RAG Chat (Fixed) — FAISS + HF Chat Model")
        history_state = gr.State([])

        with gr.Row():
            with gr.Column():
                wiki_title = gr.Textbox(value="Hayao_Miyazaki", label="Wikipedia page title (underscores)")
                query_in = gr.Textbox(value="What was Studio Ghibli's first film?", label="Query")
                chunk_style = gr.Radio(choices=["paragraphs", "chars"], value="paragraphs", label="Chunk style")
                top_k = gr.Slider(minimum=1, maximum=10, step=1, value=3, label="Top K paragraphs")
                run_btn = gr.Button("Ask")
            with gr.Column():
                provider_out = gr.Textbox(label="Provider", interactive=False)
                paragraphs_out = gr.Textbox(label="Retrieved Paragraphs", lines=10)
                sources_out = gr.Textbox(label="Provenance", lines=5)
                answer_out = gr.Textbox(label="Answer", lines=5)

        def run_rag_chat(wiki_title: str, query: str, chunk_style: str, top_k: int, history: List[Dict[str, str]]):
            # 1) fetch paragraphs + index
            retriever.load_wikipedia(wiki_title, chunk_style=chunk_style)
            retriever.prepare_embeddings_and_index(wiki_title, chunk_style=chunk_style)
            # 2) retrieval
            hits, texts = retriever.query(query, top_k=top_k)
            # 3) build context + sources
            context, sources = build_context_with_provenance(hits, retriever.paragraphs)
            # 4) build message history
            messages = []
            if not history:
                messages.append({"role":"system", "content":"You are a helpful assistant. Use the context to answer questions. If you don't know, say you don't know."})
            # include past messages
            messages.extend(history)
            messages.append({"role":"user", "content": context + "\n\nQUESTION: " + query})

            result = llm.generate_chat(messages, max_tokens=256, temperature=0.0)
            answer = result["text"]
            provider = result["provider"]

            new_history = history + [{"role":"user", "content": query}, {"role":"assistant", "content": answer}]

            pretty_hits = []
            for (idx, score), txt in zip(hits, texts):
                pretty = f"--- paragraph idx={idx} (score={score:.4f}) ---\n{textwrap.fill(txt, width=90)}"
                pretty_hits.append(pretty)

            return provider, "\n\n".join(pretty_hits), "\n".join(sources), answer, new_history

        run_btn.click(
            run_rag_chat,
            inputs=[wiki_title, query_in, chunk_style, top_k, history_state],
            outputs=[provider_out, paragraphs_out, sources_out, answer_out, history_state]
        )

    return demo

if __name__ == "__main__":
    app = create_app_chat()
    app.launch(server_name="0.0.0.0", server_port=7865, share=False)
