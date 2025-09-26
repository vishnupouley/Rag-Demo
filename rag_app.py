from dotenv import load_dotenv
from typing import List, Dict
import gradio as gr
import traceback
import textwrap
import inspect
import os

from wiki_retriever import Retriever
from llm_client import LLMClient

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
# Gradio UI with history
# -----------------------------------
def create_app_chat():
    retriever = Retriever(embed_model_name=LOCAL_EMBED_MODEL)
    llm = LLMClient(hf_token=HUGGINGFACE_TOKEN, hf_chat_model=HF_CHAT_MODEL)

    with gr.Blocks() as demo:
        gr.Markdown("# RAG Chat — FAISS + HF (single-file)")
        with gr.Row():
            with gr.Column():
                wiki_title = gr.Textbox(value="Cristiano_Ronaldo", label="Wikipedia page title (use underscores)")
                query_in = gr.Textbox(value="How many goals did Ronaldo score overall in his career till September 2025? How many left for 1000?", label="Query")
                chunk_style = gr.Radio(choices=["paragraphs", "chars"], value="paragraphs", label="Chunk style")
                top_k = gr.Slider(minimum=1, maximum=10, step=1, value=3, label="Top K paragraphs")
                force_recompute = gr.Checkbox(value=False, label="Force recompute embeddings & index (ignore cache)")
                run_btn = gr.Button("Ask")
            with gr.Column():
                provider_out = gr.Textbox(label="Provider (which backend served the answer)")
                paragraphs_out = gr.Textbox(label="Retrieved Paragraphs", lines=12)
                sources_out = gr.Textbox(label="Provenance (snippets)", lines=6)
                answer_out = gr.Textbox(label="LLM Answer", lines=6)
                debug_out = gr.Textbox(label="Debug/Status", lines=6)

        history_state = gr.State([])

        def run_rag(wiki_title: str, query: str, chunk_style: str, top_k: int, force_recompute: bool, history: List[Dict[str,str]]):
            debug_msgs = []
            try:
                # 1) load page and paragraphs
                paras = retriever.load_wikipedia(wiki_title, chunk_style=chunk_style)
                debug_msgs.append(f"Loaded page: {len(paras)} paragraphs. Latest revision: {retriever.latest_revision}")
                # 2) prepare embeddings + index (revision-aware)
                retriever.prepare_embeddings_and_index(wiki_title, chunk_style=chunk_style, force_recompute=force_recompute)
                debug_msgs.append("Embeddings & FAISS index ready.")
            except Exception as e:
                tb = traceback.format_exc()
                return "none", "", "", f"ERROR during retrieval setup: {e}\n{tb}", "\n".join(debug_msgs)

            # 3) defensive call to retrieval: support different possible method names
            retrieval_fn = None
            for name in ("query", "search", "get_most_similar_paragraphs", "retrieve"):
                if hasattr(retriever, name) and callable(getattr(retriever, name)):
                    retrieval_fn = getattr(retriever, name)
                    break
            if retrieval_fn is None:
                return "none", "", "", f"ERROR: retriever object missing query method. Available attributes: {dir(retriever)}", "\n".join(debug_msgs)

            try:
                # If the function expects different args, try to adapt:
                sig = inspect.signature(retrieval_fn)
                if len(sig.parameters) == 2:
                    # probably (query_text, top_k)
                    hits, texts = retrieval_fn(query, top_k)
                else:
                    # try calling with named args and fallback
                    try:
                        hits, texts = retrieval_fn(query_text=query, top_k=top_k)
                    except Exception:
                        # last resort: call with single arg and assume return shape
                        res = retrieval_fn(query)
                        if isinstance(res, tuple) and len(res) == 2:
                            hits, texts = res
                        else:
                            raise RuntimeError("Retriever returned unexpected shape")
                debug_msgs.append(f"Retrieved top {len(hits)} hits.")
            except Exception as e:
                tb = traceback.format_exc()
                return "none", "", "", f"ERROR during retrieval query: {e}\n{tb}", "\n".join(debug_msgs)

            # 4) build context & provenance
            # hits is expected as [(idx, score), ...]
            # if it's list of ints or something, attempt to normalize
            try:
                context_parts = []
                sources = []
                for (idx, score) in hits:
                    idx = int(idx)
                    score = float(score)
                    snippet = retriever.paragraphs[idx][:200].replace("\n"," ").strip()
                    context_parts.append(retriever.paragraphs[idx])
                    sources.append(f"[{idx}] score={score:.4f} : {snippet}...")
                context = "\n\n".join(context_parts)
                # truncate if too long
                if len(context) > 3000:
                    context = context[:3000] + " ... (truncated)"
            except Exception as e:
                return "none", "", "", f"ERROR building context: {e}\n{traceback.format_exc()}", "\n".join(debug_msgs)

            # 5) prepare messages (include revision metadata)
            page_rev = retriever.latest_revision or "unknown"
            messages = []
            if not history:
                messages.append({"role":"system", "content":"You are a concise, conservative assistant. Use only the CONTEXT. If the answer is not in the context, say 'I don't know'."})
            else:
                messages.extend(history)
            # give the model explicit signal about context recency
            messages.append({"role":"system", "content": f"CONTEXT_LAST_UPDATED: {page_rev}"})
            messages.append({"role":"user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"})

            # 6) call LLM
            gen = llm.generate_chat(messages, max_tokens=400, temperature=0.0)
            answer = gen.get("text", "")
            provider = gen.get("provider", "unknown")

            # 7) update history and produce pretty outputs
            new_history = history + [{"role":"user","content":query}, {"role":"assistant","content":answer}]
            pretty_hits = [f"--- paragraph idx={idx} (score={score:.4f}) ---\n{textwrap.fill(txt, width=90)}" for (idx, score), txt in zip(hits, texts)]
            debug_msgs.append("LLM call done. Provider: " + provider)
            return provider, "\n\n".join(pretty_hits), "\n".join(sources), answer, "\n".join(debug_msgs), new_history

        # note: Gradio output ordering: we return provider, paragraphs, sources, answer, debug, history
        run_btn.click(
            run_rag,
            inputs=[wiki_title, query_in, chunk_style, top_k, force_recompute, history_state],
            outputs=[provider_out, paragraphs_out, sources_out, answer_out, debug_out, history_state]
        )

    return demo

if __name__ == "__main__":
    app = create_app_chat()
    app.launch(server_name="0.0.0.0", server_port=7865, share=False)
