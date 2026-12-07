"""Password hashing with scrypt from the standard library.

The cost (OWASP's minimum: n = 2^17, r = 8, p = 1, about 128 MiB and a quarter
of a second per hash) is stored with each hash, so raising it later leaves
existing hashes verifiable.
"""

import base64
import hashlib
import hmac
import secrets

R = 8
P = 1
KEY_BYTES = 32
SALT_BYTES = 16

# For new passwords; the sign-up form reads them from GET /reference
MIN_LENGTH = 8
MAX_LENGTH = 256


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _derive(password: str, salt: bytes, log_n: int, r: int, p: int) -> bytes:
    n = 2**log_n
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=2 * 128 * r * n * p,
        dklen=KEY_BYTES,
    )


def hash_password(password: str, log_n: int = 17) -> str:
    """``scrypt$<log2 n>$<r>$<p>$<salt>$<hash>``, salt and hash in base64."""
    salt = secrets.token_bytes(SALT_BYTES)
    key = _derive(password, salt, log_n, R, P)
    return f"scrypt${log_n}${R}${P}${_b64(salt)}${_b64(key)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, log_n, r, p, salt, key = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    derived = _derive(password, base64.b64decode(salt), int(log_n), int(r), int(p))
    return hmac.compare_digest(derived, base64.b64decode(key))
