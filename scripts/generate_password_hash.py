"""Generate a SOCIALIQ password hash without storing the plaintext password."""
from getpass import getpass
import sys
from pathlib import Path

# Make the project root importable when this file is run directly from scripts/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import hash_password

def main():
    password = getpass("Choose a private password (minimum 12 characters): ")
    confirm = getpass("Re-enter password: ")
    if password != confirm:
        raise SystemExit("Passwords do not match.")
    try:
        encoded = hash_password(password)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("\nCopy this line into .streamlit/secrets.toml:")
    print(f'password_hash = "{encoded}"')
    print("Keep secrets.toml private. Do not commit or share it.")

if __name__ == "__main__":
    main()
