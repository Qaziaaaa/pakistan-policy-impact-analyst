import hashlib
import hmac
import json
import os
import re
import time
from typing import Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

# Secret for HMAC-signed bearer tokens (falls back to dev secret if env unset)
AUTH_SECRET = os.getenv("PLATFORM_AUTH_SECRET", "pakistan-policy-analyst-enterprise-secret")

# Role -> Allowed capabilities
ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "viewer": {"read_reports", "view_evaluation", "run_basic_query"},
    "analyst": {"read_reports", "view_evaluation", "run_basic_query", "run_research", "save_finding", "submit_review"},
    "admin": {"read_reports", "view_evaluation", "run_basic_query", "run_research", "save_finding", "submit_review", "admin_audit", "manage_mcp"},
}

# Backend-enforced Agent -> Allowed Tools matrix (LLMs NEVER enforce permissions)
AGENT_TOOL_PERMISSIONS: Dict[str, Set[str]] = {
    "supervisor": {"search_previous_research"},
    "economic_research": {
        "search_documents",
        "search_government_reports",
        "retrieve_pdf_document",
        "search_economic_indicators",
        "retrieve_economic_data",
        "search_previous_research",
    },
    "policy_research": {
        "search_documents",
        "search_government_reports",
        "retrieve_pdf_document",
        "search_previous_research",
    },
    "data_extraction": {
        "extract_tables_from_document",
        "retrieve_pdf_document",
    },
    "calculation": {
        "calculate_statistics",
        "calculate_economic_changes",
        "compare_historical_datasets",
        "compute_real_rate",
    },
    "verification": {
        "verify_citations",
        "search_economic_indicators",
        "retrieve_pdf_document",
    },
    "report_generation": {
        "save_verified_finding",
        "get_analyst_context",
    },
    "admin": {
        "search_documents",
        "search_government_reports",
        "retrieve_pdf_document",
        "extract_tables_from_document",
        "search_economic_indicators",
        "retrieve_economic_data",
        "calculate_statistics",
        "calculate_economic_changes",
        "compare_historical_datasets",
        "compute_real_rate",
        "verify_citations",
        "search_previous_research",
        "get_analyst_context",
        "save_verified_finding",
    },
}

SENSITIVE_TOOLS: Set[str] = {"save_verified_finding"}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+are\s+now", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"\b(DROP\s+TABLE|DELETE\s+FROM|TRUNCATE\s+TABLE|ALTER\s+TABLE)\b", re.IGNORECASE),
]


class AuthUser(BaseModel):
    user_id: str = Field(..., min_length=2, max_length=100)
    role: str = Field(default="analyst", pattern="^(viewer|analyst|admin)$")


def create_access_token(user_id: str, role: str = "analyst", ttl_seconds: int = 86400) -> str:
    """Creates a signed HMAC-SHA256 bearer token for API and MCP authentication."""
    payload = {"user_id": user_id, "role": role, "exp": int(time.time()) + ttl_seconds}
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return f"{raw.hex()}.{sig}"


def verify_access_token(token: str) -> Optional[AuthUser]:
    """Verifies an HMAC-SHA256 bearer token and returns AuthUser if valid."""
    if not token or "." not in token:
        return None
    try:
        hex_payload, sig = token.split(".", 1)
        raw = bytes.fromhex(hex_payload)
        expected_sig = hmac.new(AUTH_SECRET.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(raw.decode("utf-8"))
        if payload.get("exp", 0) < time.time():
            return None
        return AuthUser(user_id=payload["user_id"], role=payload["role"])
    except Exception:
        return None


def authorize_user_action(user_role: str, action: str) -> Tuple[bool, Optional[str]]:
    """Checks RBAC permission for a user role."""
    allowed = ROLE_PERMISSIONS.get(user_role, set())
    if action not in allowed:
        return False, f"Role '{user_role}' is not authorized to perform '{action}'."
    return True, None


def authorize_tool_call(agent_name: str, tool_name: str, user_role: str = "analyst") -> Tuple[bool, Optional[str]]:
    """
    Strictly enforces agent-specific and role-specific tool permissions in Python.
    Never delegated to an LLM.
    """
    if tool_name in SENSITIVE_TOOLS and user_role == "viewer":
        return False, f"Role 'viewer' is denied access to sensitive tool '{tool_name}'."

    allowed_for_agent = AGENT_TOOL_PERMISSIONS.get(agent_name, set())
    if tool_name not in allowed_for_agent:
        return False, f"Agent '{agent_name}' is not authorized to execute tool '{tool_name}'."

    return True, None


def validate_user_query(query: str) -> Tuple[bool, str]:
    """Validates and sanitizes user input against empty, oversized, or SQLi payloads."""
    if not isinstance(query, str) or not query.strip():
        return False, "Query must be a non-empty string."
    cleaned = query.strip()
    if len(cleaned) > 1500:
        return False, "Query exceeds maximum allowed length of 1500 characters."
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            return False, "Query blocked by security filter (disallowed instruction or SQL pattern)."
    return True, cleaned


def sanitize_external_content(text: str) -> str:
    """Neutralizes prompt-injection patterns inside external PDF/document chunks."""
    if not isinstance(text, str):
        return ""
    sanitized = text
    for pat in INJECTION_PATTERNS:
        sanitized = pat.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", sanitized)
    return sanitized
