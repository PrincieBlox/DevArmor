from typing import Protocol

from devarmor.schemas import LocalizationResult

SYSTEM_INSTRUCTION = (
    "You are a Python security engineer. Return ONLY the complete fixed Python file "
    "with no markdown explanations outside a single ```python code block. "
    "Preserve function signatures and legitimate behavior while fixing the vulnerability."
)


class RepairPromptStrategy(Protocol):
    """Strategy interface enabling unlocalized vs <BUGS>/<BUGE> repair ablation."""

    name: str

    def build_prompt(
        self, code: str, localization: LocalizationResult | None, feedback: str = ""
    ) -> str: ...


class UnlocalizedPrompt:
    """Whole-file repair prompt baseline (no XAI spans)."""

    name = "unlocalized"

    def build_prompt(
        self, code: str, localization: LocalizationResult | None, feedback: str = ""
    ) -> str:
        fb = f"\n\nPrevious verification failure:\n{feedback}\nFix that failure." if feedback else ""
        return (
            "Find and fix the security vulnerability in this Python file.\n"
            "Preserve behavior and return only the patched Python source.\n\n"
            f"```python\n{code}\n```{fb}"
        )


class BugsBugePrompt:
    """GNNExplainer-localized prompt marking suspicious lines with <BUGS> ... <BUGE>."""

    name = "localized"

    def build_prompt(
        self, code: str, localization: LocalizationResult | None, feedback: str = ""
    ) -> str:
        snippet = localization.localized_code if localization is not None else code
        lines = localization.flagged_lines if localization is not None else []
        fb = f"\n\nPrevious verification failure:\n{feedback}\nFix that failure." if feedback else ""
        return (
            f"Suspicious lines flagged by GNNExplainer: {lines} (wrapped in <BUGS> ... <BUGE>).\n"
            "Remove the <BUGS>/<BUGE> markers and return the complete patched Python file.\n"
            "Apply the smallest secure change that eliminates the vulnerability without breaking tests.\n\n"
            f"```python\n{snippet}\n```{fb}"
        )