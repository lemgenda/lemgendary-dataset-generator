"""Non-destructive multi-protocol source accessibility prober."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

from core.kaggle_credentials import (
    ENV_API_TOKEN,
    ENV_KEY,
    ENV_USERNAME,
    is_access_token,
    stored_credential,
)
from core.paths import PROJECT_ROOT
from core.secrets import get_suite_pat
from sources.base import load_hf_credentials

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 10.0
_DRIVE_ID_RE = re.compile(r"(?:gdrive://|id=|/d/|folders/)([A-Za-z0-9_-]{10,})")
_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|/|file:///)")


@dataclass(frozen=True)
class SourceProbeResult:
    """Result of probing one source URI or knowledge source."""

    ref: str
    scheme: str
    status: str  # accessible | auth_missing | forbidden | not_found | invalid | error
    accessible: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict."""
        return asdict(self)


def _resolve_kaggle_auth() -> tuple[dict[str, str], tuple[str, str] | None]:
    cred = stored_credential()
    headers: dict[str, str] = {}
    auth: tuple[str, str] | None = None
    if cred is not None:
        if cred.is_access_token:
            headers["Authorization"] = f"Bearer {cred.secret}"
        elif cred.username:
            auth = (cred.username, cred.secret)
    elif os.environ.get(ENV_API_TOKEN):
        token = os.environ[ENV_API_TOKEN].strip()
        if is_access_token(token):
            headers["Authorization"] = f"Bearer {token}"
    elif os.environ.get(ENV_USERNAME) and os.environ.get(ENV_KEY):
        auth = (os.environ[ENV_USERNAME], os.environ[ENV_KEY])
    return headers, auth


def _probe_kaggle(slug_or_uri: str) -> SourceProbeResult:
    slug = slug_or_uri.removeprefix("kaggle://").strip("/")
    if slug.count("/") != 1:
        return SourceProbeResult(
            ref=slug_or_uri,
            scheme="kaggle",
            status="invalid",
            accessible=False,
            message="Kaggle ref must use 'kaggle://<owner>/<dataset-slug>'.",
        )
    headers, auth = _resolve_kaggle_auth()

    if not headers and not auth:
        return SourceProbeResult(
            ref=slug_or_uri,
            scheme="kaggle",
            status="auth_missing",
            accessible=False,
            message="Kaggle credentials are not configured in Secrets Vault.",
        )
    owner, dataset_slug = slug.split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/view/{owner}/{dataset_slug}"
    try:
        resp = requests.get(url, auth=auth, headers=headers, timeout=_PROBE_TIMEOUT_S)
    except requests.RequestException as exc:
        return SourceProbeResult(
            ref=slug_or_uri,
            scheme="kaggle",
            status="error",
            accessible=False,
            message=f"Kaggle network error: {exc}",
        )
    if resp.status_code == HTTPStatus.OK:
        status_txt, ok, msg = "accessible", True, f"Kaggle dataset '{slug}' is accessible."
    elif resp.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        status_txt, ok = "forbidden", False
        msg = f"Kaggle returned HTTP {resp.status_code} (private or terms not accepted)."
    elif resp.status_code == HTTPStatus.NOT_FOUND:
        status_txt, ok = "not_found", False
        msg = f"Kaggle dataset '{slug}' was not found (HTTP 404)."
    else:
        status_txt, ok = "error", False
        msg = f"Kaggle returned HTTP {resp.status_code}."
    return SourceProbeResult(
        ref=slug_or_uri,
        scheme="kaggle",
        status=status_txt,
        accessible=ok,
        message=msg,
    )


def _probe_huggingface(uri: str) -> SourceProbeResult:
    body = uri.removeprefix("hf://").strip("/")
    repo_id, _, subfile = body.partition(":")
    if repo_id.count("/") != 1:
        return SourceProbeResult(
            ref=uri,
            scheme="hf",
            status="invalid",
            accessible=False,
            message="Hugging Face ref must use 'hf://<org>/<repo>[:subfile]'.",
        )
    load_hf_credentials()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        api.dataset_info(repo_id=repo_id)
        if subfile:
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            if subfile not in files:
                return SourceProbeResult(
                    ref=uri,
                    scheme="hf",
                    status="not_found",
                    accessible=False,
                    message=f"Hugging Face repo '{repo_id}' exists, but '{subfile}' was not found.",
                )
        return SourceProbeResult(
            ref=uri,
            scheme="hf",
            status="accessible",
            accessible=True,
            message=f"Hugging Face dataset '{body}' is accessible.",
        )
    except RepositoryNotFoundError:
        return SourceProbeResult(
            ref=uri,
            scheme="hf",
            status="not_found",
            accessible=False,
            message=f"Hugging Face dataset '{repo_id}' was not found.",
        )
    except HfHubHTTPError as exc:
        code = getattr(exc.response, "status_code", None)
        status = "forbidden" if code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN) else "error"
        return SourceProbeResult(
            ref=uri,
            scheme="hf",
            status=status,
            accessible=False,
            message=f"Hugging Face error ({code or 'HTTP'}): {exc}",
        )
    except (OSError, ValueError) as exc:
        return SourceProbeResult(
            ref=uri,
            scheme="hf",
            status="error",
            accessible=False,
            message=f"Hugging Face probe error: {exc}",
        )


def _probe_github(uri: str) -> SourceProbeResult:
    if uri.startswith("gh://"):
        slug = uri.removeprefix("gh://").strip("/")
        if slug.count("/") < 1:
            return SourceProbeResult(
                ref=uri,
                scheme="gh",
                status="invalid",
                accessible=False,
                message="GitHub ref must use 'gh://<owner>/<repo>'.",
            )
        owner, repo = slug.split("/", 2)[:2]
        repo_url = f"https://github.com/{owner}/{repo}.git"
    else:
        repo_url = uri

    token = get_suite_pat()
    git_env = os.environ.copy()
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    askpass_dir: str | None = None
    if token:
        askpass_dir = tempfile.mkdtemp(prefix="lemgendary-probe-askpass-")
        askpass = Path(askpass_dir) / "askpass.sh"
        askpass.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  *Username*) exec printf '%s\\n' \"x-access-token\" ;;\n"
            "  *Password*) exec printf '%s\\n' \"${LEMGENDARY_GIT_TOKEN}\" ;;\n"
            "  *) exec printf '\\n' ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        try:
            os.chmod(askpass, stat.S_IRWXU)
        except OSError as exc:
            logger.debug("askpass chmod failed: %s", exc)
        git_env["GIT_ASKPASS"] = str(askpass)
        git_env["LEMGENDARY_GIT_TOKEN"] = token

    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--heads", repo_url],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
            env=git_env,
            creationflags=cflags,
            check=False,
        )
        if proc.returncode == 0:
            return SourceProbeResult(
                ref=uri,
                scheme="gh",
                status="accessible",
                accessible=True,
                message=f"GitHub repository '{repo_url}' is reachable.",
            )
        stderr = (proc.stderr or "").strip()
        lower = stderr.lower()
        status = "forbidden" if "authentication" in lower or "403" in lower else "not_found"
        return SourceProbeResult(
            ref=uri,
            scheme="gh",
            status=status,
            accessible=False,
            message=stderr or f"git ls-remote failed with exit {proc.returncode}.",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return SourceProbeResult(
            ref=uri,
            scheme="gh",
            status="error",
            accessible=False,
            message=f"GitHub probe failed: {exc}",
        )
    finally:
        if askpass_dir:
            shutil.rmtree(askpass_dir, ignore_errors=True)


def _probe_gdrive(uri: str) -> SourceProbeResult:
    match = _DRIVE_ID_RE.search(uri)
    if not match:
        return SourceProbeResult(
            ref=uri,
            scheme="gdrive",
            status="invalid",
            accessible=False,
            message="Google Drive ref must contain a valid file or folder ID.",
        )
    drive_id = match.group(1)
    url = f"https://drive.google.com/uc?id={drive_id}&export=download"
    try:
        with requests.get(url, stream=True, allow_redirects=True, timeout=_PROBE_TIMEOUT_S) as resp:
            if resp.status_code == HTTPStatus.OK:
                return SourceProbeResult(
                    ref=uri,
                    scheme="gdrive",
                    status="accessible",
                    accessible=True,
                    message=f"Google Drive item '{drive_id}' is reachable.",
                )
            status = (
                "forbidden"
                if resp.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN)
                else "not_found"
            )
            return SourceProbeResult(
                ref=uri,
                scheme="gdrive",
                status=status,
                accessible=False,
                message=f"Google Drive returned HTTP {resp.status_code}.",
            )
    except requests.RequestException as exc:
        return SourceProbeResult(
            ref=uri,
            scheme="gdrive",
            status="error",
            accessible=False,
            message=f"Google Drive probe error: {exc}",
        )


def _probe_http(uri: str) -> SourceProbeResult:
    try:
        with requests.head(uri, allow_redirects=True, timeout=_PROBE_TIMEOUT_S) as resp:
            if resp.status_code < HTTPStatus.BAD_REQUEST:
                return SourceProbeResult(
                    ref=uri,
                    scheme="https",
                    status="accessible",
                    accessible=True,
                    message=f"URL responded HTTP {resp.status_code}.",
                )
            return SourceProbeResult(
                ref=uri,
                scheme="https",
                status="not_found" if resp.status_code == HTTPStatus.NOT_FOUND else "error",
                accessible=False,
                message=f"URL responded HTTP {resp.status_code}.",
            )
    except requests.RequestException as exc:
        return SourceProbeResult(
            ref=uri,
            scheme="https",
            status="error",
            accessible=False,
            message=f"HTTP probe error: {exc}",
        )


def _probe_local(path_str: str, glob_pattern: str | None = None) -> SourceProbeResult:
    if _ABS_PATH_RE.match(path_str.strip()):
        return SourceProbeResult(
            ref=path_str,
            scheme="local",
            status="invalid",
            accessible=False,
            message="Absolute paths are forbidden; use a relative path from workspace/project.",
        )
    candidate = (PROJECT_ROOT / path_str).resolve()
    if not candidate.exists():
        candidate = (PROJECT_ROOT.parent / path_str).resolve()
    if not candidate.exists():
        return SourceProbeResult(
            ref=path_str,
            scheme="local",
            status="not_found",
            accessible=False,
            message=f"Relative path '{path_str}' does not exist on disk.",
        )
    if candidate.is_dir() and glob_pattern:
        matched = len(list(candidate.glob(glob_pattern)))
        return SourceProbeResult(
            ref=path_str,
            scheme="local",
            status="accessible" if matched > 0 else "not_found",
            accessible=matched > 0,
            message=f"Directory exists ({matched} file(s) matching '{glob_pattern}').",
        )
    return SourceProbeResult(
        ref=path_str,
        scheme="local",
        status="accessible",
        accessible=True,
        message=f"Local path '{path_str}' exists.",
    )


def probe_source_ref(ref_str: str) -> SourceProbeResult:
    """Probe one dataset source URI non-destructively."""
    cleaned = ref_str.strip()
    if not cleaned:
        return SourceProbeResult(
            ref=ref_str,
            scheme="unknown",
            status="invalid",
            accessible=False,
            message="Source ref cannot be empty.",
        )
    dispatch: tuple[tuple[Callable[[str], bool], Callable[[str], SourceProbeResult]], ...] = (
        (lambda s: s.startswith("kaggle://"), _probe_kaggle),
        (lambda s: s.startswith("hf://"), _probe_huggingface),
        (lambda s: s.startswith(("gh://", "https://github.com/")), _probe_github),
        (lambda s: s.startswith("gdrive://") or "drive.google.com" in s, _probe_gdrive),
        (lambda s: s.startswith(("http://", "https://")), _probe_http),
    )
    prober = next((fn for match, fn in dispatch if match(cleaned)), _probe_local)
    return prober(cleaned)


def probe_knowledge_source(ks: dict[str, Any]) -> SourceProbeResult:
    """Probe an ``llm_pipeline.knowledge_sources[]`` entry."""
    ks_type = str(ks.get("type") or "")
    if ks_type == "remote_url":
        url = str(ks.get("url") or "").strip()
        if not url:
            return SourceProbeResult(
                ref="(remote_url)",
                scheme="https",
                status="invalid",
                accessible=False,
                message="remote_url knowledge source requires 'url'.",
            )
        return _probe_http(url)
    path_str = str(ks.get("path") or "").strip()
    if not path_str:
        return SourceProbeResult(
            ref=f"({ks_type})",
            scheme="local",
            status="invalid",
            accessible=False,
            message=f"Knowledge source '{ks_type}' requires 'path'.",
        )
    glob_pat = str(ks.get("glob") or "").strip() or None
    return _probe_local(path_str, glob_pat)


def probe_mt5_source() -> SourceProbeResult:
    """Verify MetaTrader 5 availability for ``mt5_terminal`` datasets."""
    if sys.platform != "win32":
        return SourceProbeResult(
            ref="mt5_terminal",
            scheme="mt5_terminal",
            status="error",
            accessible=False,
            message="MetaTrader 5 terminal ingestion is only supported on Windows.",
        )
    return SourceProbeResult(
        ref="mt5_terminal",
        scheme="mt5_terminal",
        status="accessible",
        accessible=True,
        message="Windows MT5 terminal ingestion mode is supported.",
    )
