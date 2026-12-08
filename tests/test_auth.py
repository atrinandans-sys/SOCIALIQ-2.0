import pytest
from auth import hash_password, verify_password

def test_hash_and_verify_password():
    encoded = hash_password("A-strong-private-password-2026")
    assert encoded.startswith("pbkdf2_sha256$")
    assert verify_password("A-strong-private-password-2026", encoded)
    assert not verify_password("wrong-password", encoded)

def test_hash_uses_unique_salts():
    assert hash_password("A-strong-private-password-2026") != hash_password("A-strong-private-password-2026")

def test_rejects_short_password():
    with pytest.raises(ValueError):
        hash_password("short")

def test_rejects_malformed_hash():
    assert not verify_password("anything", "not-a-valid-hash")
