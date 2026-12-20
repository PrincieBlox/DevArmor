import json
import os
import re
import urllib.error
import urllib.request

from devarmor.repair.prompts import BugsBugePrompt, RepairPromptStrategy, SYSTEM_INSTRUCTION
from devarmor.schemas import LocalizationResult, PatchResult, SourceArtifact

_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1).strip() + "\n" if match else text.strip() + "\n"


class LlmClientAdapter:
    """Adapter isolating Gemini / OpenAI-compatible LLM APIs behind PatchResult."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        prompt_strategy: RepairPromptStrategy | None = None,
        timeout: int = 45,
    ) -> None:
        self.provider = (provider or os.getenv("DEVARMOR_LLM_PROVIDER", "gemini")).lower()
        self.model = model or os.getenv("DEVARMOR_LLM_MODEL", "gemini-3.8-flash")
        self.prompt_strategy = prompt_strategy or BugsBugePrompt()
        self.timeout = timeout

    def _call_gemini(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise KeyError("GEMINI_API_KEY")
        from google import genai
        from google.genai import types

        with genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1")) as client:
            resp = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                ),
            )
            return resp.text or ""

    def _call_openai_compat(self, prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise KeyError("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def generate_patch(
        self,
        artifact: SourceArtifact,
        localization: LocalizationResult | None,
        feedback: str = "",
    ) -> PatchResult:
        prompt = self.prompt_strategy.build_prompt(artifact.code, localization, feedback=feedback)
        try:
            raw = self._call_gemini(prompt) if self.provider == "gemini" else self._call_openai_compat(prompt)
        except KeyError as missing:
            return PatchResult(
                status="SKIPPED_NO_API_KEY",
                strategy=f"{self.provider}:{self.prompt_strategy.name}",
                error=f"Missing environment variable: {missing}",
            )
        except ImportError as exc:
            return PatchResult(
                status="SKIPPED_NO_API_KEY",
                strategy=f"{self.provider}:{self.prompt_strategy.name}",
                error=f"SDK not installed ({exc}). Run: uv add google-genai",
            )
        except (urllib.error.URLError, RuntimeError, KeyError, IndexError, ValueError) as exc:
            return PatchResult(
                status="ERROR",
                strategy=f"{self.provider}:{self.prompt_strategy.name}",
                error=str(exc),
            )

        patched = extract_python_code(raw)
        if not patched.strip():
            return PatchResult(
                status="ERROR",
                strategy=f"{self.provider}:{self.prompt_strategy.name}",
                error="LLM returned empty patch.",
            )
        return PatchResult(
            status="PROPOSED",
            strategy=f"{self.provider}:{self.model}:{self.prompt_strategy.name}",
            patched_code=patched,
        )