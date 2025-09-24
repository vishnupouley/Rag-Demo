import traceback
from typing import List, Dict, Any
from huggingface_hub import InferenceClient

# -----------------------------------
# LLMClient with robust HF chat method
# -----------------------------------
class LLMClient:
    def __init__(self, hf_token: str, hf_chat_model: str):
        if not hf_token:
            raise ValueError("Please configure HUGGINGFACE_API_TOKEN in .env")
        self.hf_client = InferenceClient(token=hf_token)
        self.hf_chat_model = hf_chat_model

    def _call_hf_chat(self, messages: List[Dict[str, str]], max_tokens: int, temperature: float):
        # Try multiple methods
        # 1) chat_completions.create(...)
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
        # 2) chat_completion(...)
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
        # 3) fallback to text_generation
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        try:
            return self.hf_client.text_generation(
                model=self.hf_chat_model,
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as e:
            raise Exception(f"hf: text_generation failed: {e}\nStacktrace: {traceback.format_exc()}")

    def generate_chat(self,
                      messages: List[Dict[str, str]],
                      max_tokens: int = 256,
                      temperature: float = 0.0
                     ) -> Dict[str, Any]:
        try:
            try:
                out = self._call_hf_chat(messages, max_tokens, temperature)
            except Exception as e:
                print(f"Error calling HF chat model '{self.hf_chat_model}': {e}")
                return {"text": f"ERROR: could not access model {self.hf_chat_model}. Check model name or permissions.", "provider":"none", "raw":str(e)}
            # Normalize
            content = None
            if isinstance(out, dict) and "choices" in out:
                choice = out["choices"][0]
                if isinstance(choice.get("message"), dict) and "content" in choice["message"]:
                    content = choice["message"]["content"]
                else:
                    content = choice.get("text") or choice.get("generated_text") or str(choice)
            elif isinstance(out, list) and len(out) > 0:
                first = out[0]
                content = first.get("generated_text") or first.get("text") or str(first)
            else:
                content = str(out)
            return {"text": content, "provider": "huggingface-chat", "raw": out}
        except Exception as e:
            print("HF Chat Completion failed (final):", e)
            return {"text": f"ERROR: {e}", "provider": "none", "raw": None}