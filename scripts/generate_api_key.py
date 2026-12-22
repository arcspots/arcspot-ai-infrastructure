"""Create an API key and its ARCSPOT_API_KEYS_JSON entry."""

import argparse
import hashlib
import json
import secrets


def generate(key_id: str) -> tuple[str, dict[str, str]]:
    """Return a new secret and the configuration entry that accepts it."""
    secret = f"arcspot-{secrets.token_urlsafe(32)}"
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()

    return secret, {"id": key_id, "key_sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="name of the client, shown in metrics")
    secret, entry = generate(parser.parse_args().id)

    print(f"API key (shown once, give it to the client): {secret}")
    print(f"Entry for ARCSPOT_API_KEYS_JSON: {json.dumps(entry)}")


if __name__ == "__main__":
    main()
