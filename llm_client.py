import traceback
from typing import List, Dict, Any
from huggingface_hub import InferenceClient

# -----------------------------------
# LLMClient with robust HF chat method
# -----------------------------------
class LLMClient:
    def __init__(self, hf_token: str, hf_chat_model: str):
        print("> Loading Hugging Face client with model:", hf_chat_model)
        if not hf_token:
            raise ValueError("Hugging Face token required in HUGGINGFACE_API_TOKEN")
        self.hf_client = InferenceClient(token=hf_token)
        self.hf_chat_model = hf_chat_model

    def _try_call(self, func, /, *a, **kw):
        try:
            return func(*a, **kw)
        except TypeError as e:
            # often caused by unexpected keyword args - allow fallback attempts
            raise
        except Exception as e:
            # bubble up for outer handling
            raise

    def _call_hf_chat(self, messages: List[Dict[str, str]], max_tokens: int, temperature: float):
        """
        Try multiple HF client methods for chat. Fall back to text_generation with
        different parameter names if necessary.
        """
        # 1) chat_completions.create
        if hasattr(self.hf_client, "chat_completions") and hasattr(self.hf_client.chat_completions, "create"):
            try:
                return self.hf_client.chat_completions.create(
                    model=self.hf_chat_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                print("hf: chat_completions.create failed:", e)

        # 2) chat_completion (some versions)
        if hasattr(self.hf_client, "chat_completion"):
            try:
                return self.hf_client.chat_completion(
                    model=self.hf_chat_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                print("hf: chat_completion failed:", e)

        # 3) Direct chat_completions (some SDK shapes)
        if hasattr(self.hf_client, "chat_completions"):
            try:
                # maybe chat_completions is callable
                chatmeth = getattr(self.hf_client, "chat_completions")
                if callable(chatmeth):
                    return chatmeth(model=self.hf_chat_model, messages=messages, max_tokens=max_tokens, temperature=temperature)
            except Exception as e:
                print("hf: alternative chat_completions failed:", e)

        # 4) fallback to text_generation (try different keyword names)
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        # Try 'inputs' then 'prompt' keys
        for key in ("inputs", "prompt", "text"):
            try:
                kwargs = {"model": self.hf_chat_model, key: prompt, "max_new_tokens": max_tokens, "temperature": temperature}
                return self.hf_client.text_generation(**kwargs)
            except TypeError as e:
                # wrong parameter name for this client version - try next
                continue
            except Exception as e:
                # some other error occurred - surface it
                print(f"hf: text_generation with key={key} raised:", e)
                raise
        # If we get here, none of the attempts worked
        raise RuntimeError("Hugging Face InferenceClient: no supported chat/text method worked for this client version.")

    def generate_chat(self, messages: List[Dict[str, str]], max_tokens: int = 256, temperature: float = 0.0) -> Dict[str, Any]:
        try:
            out = self._call_hf_chat(messages, max_tokens, temperature)
        except Exception as e:
            # return an informative failure structure
            tb = traceback.format_exc()
            return {"text": f"ERROR: HF call failed: {e}\n{tb}", "provider": "none", "raw": None}

        # Normalize return shapes
        try:
            if isinstance(out, dict) and "choices" in out:
                choice = out["choices"][0]
                # OpenAI-like shape: choice['message']['content']
                if isinstance(choice.get("message"), dict) and "content" in choice["message"]:
                    content = choice["message"]["content"]
                else:
                    content = choice.get("text") or choice.get("generated_text") or str(choice)
            elif isinstance(out, list) and len(out) > 0:
                first = out[0]
                content = first.get("generated_text") or first.get("text") or str(first)
            else:
                content = str(out)
        except Exception:
            content = str(out)

        return {"text": content, "provider": "huggingface", "raw": out}