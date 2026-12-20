import json
import os
import re
import urllib.error
import urllib.request

from devarmor.schemas import AuditRecord

_HUNK_RE = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_diff_right_lines(patch_text: str) -> set[int]:
    """Return right-side (new file) line numbers present in a unified diff hunk."""
    valid: set[int] = set()
    cur_line = 0
    for line in patch_text.splitlines():
        m = _HUNK_RE.match(line)
        if m:
            cur_line = int(m.group(1))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            valid.add(cur_line)
            cur_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            continue
        elif line.startswith(" "):
            valid.add(cur_line)
            cur_line += 1
    return valid


class GitHubPRAdapter:
    """Adapter posting inline GitHub PR suggestion comments (with issue-comment fallback)."""

    API_VERSION = "2026-03-10"

    def __init__(
        self,
        repo: str | None = None,
        pr_number: int | None = None,
        token: str | None = None,
        commit_sha: str | None = None,
        timeout: int = 20,
    ) -> None:
        self.repo = repo or os.getenv("GITHUB_REPOSITORY", "")
        raw_pr = pr_number if pr_number is not None else os.getenv("PR_NUMBER", "")
        self.pr_number = int(raw_pr) if str(raw_pr).isdigit() else None
        self.token = token or os.getenv("GITHUB_TOKEN", "")
        self.commit_sha = commit_sha or os.getenv("GITHUB_SHA", "")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict | list:
        url = f"https://api.github.com{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": self.API_VERSION,
                "Content-Type": "application/json",
            },
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def format_comment(self, record: AuditRecord) -> str:
        det = record.detection
        ver = record.verification
        loc = record.localization
        lines = [
            f"### DevArmor Security Alert — `{record.final_status}`",
            f"- **File:** `{record.source_path}`",
        ]
        if det:
            lines.append(
                f"- **Scores:** `p_bert={det.p_bert}`, `p_gnn={det.p_gnn}`, `p_fused={det.p_fused}`"
            )
        if loc and loc.flagged_lines:
            lines.append(f"- **Flagged lines (GNNExplainer):** `{loc.flagged_lines}`")
        if ver:
            lines.append(f"- **Verification:** `{ver.status}` ({ver.notes})")
        if record.patch and record.patch.patched_code and loc and loc.flagged_lines:
            start = min(loc.flagged_lines)
            end = max(loc.flagged_lines)
            patched_lines = record.patch.patched_code.splitlines()
            snippet = "\n".join(patched_lines[start - 1 : end])
            lines.append(f"\n```suggestion\n{snippet}\n```")
        elif record.patch and record.patch.unified_diff:
            lines.append(f"\n```diff\n{record.patch.unified_diff}\n```")
        return "\n".join(lines)

    def _file_diff_lines(self, rel_path: str) -> set[int]:
        files = self._request("GET", f"/repos/{self.repo}/pulls/{self.pr_number}/files")
        for f in files:
            if f.get("filename") == rel_path:
                return parse_diff_right_lines(f.get("patch", ""))
        return set()

    def post_review_comment(self, record: AuditRecord) -> bool:
        if not (self.repo and self.pr_number and self.token):
            return False
        body = self.format_comment(record)
        loc = record.localization
        if self.commit_sha and loc and loc.flagged_lines:
            start_line = min(loc.flagged_lines)
            end_line = max(loc.flagged_lines)
            diff_lines = self._file_diff_lines(record.source_path)
            if start_line in diff_lines and end_line in diff_lines:
                payload = {
                    "body": body,
                    "commit_id": self.commit_sha,
                    "path": record.source_path,
                    "line": end_line,
                    "side": "RIGHT",
                }
                if start_line < end_line:
                    payload["start_line"] = start_line
                    payload["start_side"] = "RIGHT"
                try:
                    self._request("POST", f"/repos/{self.repo}/pulls/{self.pr_number}/comments", payload)
                    return True
                except urllib.error.HTTPError as exc:
                    if exc.code != 422:
                        raise

        self._request(
            "POST",
            f"/repos/{self.repo}/issues/{self.pr_number}/comments",
            {"body": body},
        )
        return True