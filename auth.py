"""Password-based access control for SOCIALIQ."""
from __future__ import annotations
import hashlib, hmac, os, re, secrets

DEFAULT_ITERATIONS = 600_000
_PATTERN = re.compile(r"^pbkdf2_sha256\$(\d+)\$([0-9a-f]{32})\$([0-9a-f]{64})$")

def hash_password(password: str, *, salt: str | None = None, iterations: int = DEFAULT_ITERATIONS) -> str:
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")
    salt_hex = salt or secrets.token_hex(16)
    if not re.fullmatch(r"[0-9a-f]{32}", salt_hex):
        raise ValueError("Invalid salt.")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), iterations).hex()
    return f"pbkdf2_sha256${iterations}${salt_hex}${digest}"

def verify_password(password: str, encoded_hash: str) -> bool:
    if not isinstance(password, str) or not isinstance(encoded_hash, str):
        return False
    match = _PATTERN.fullmatch(encoded_hash.strip())
    if not match:
        return False
    iterations, salt_hex, expected = match.groups()
    iterations = int(iterations)
    if not 100_000 <= iterations <= 5_000_000:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), iterations).hex()
    return hmac.compare_digest(actual, expected)

def configured_password_hash(streamlit_secrets=None) -> str:
    value = os.getenv("SOCIALIQ_PASSWORD_HASH", "").strip()
    if value:
        return value
    if streamlit_secrets is not None:
        try:
            return str(streamlit_secrets.get("password_hash", "")).strip()
        except Exception:
            pass
    return ""
