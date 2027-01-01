
import sys

from app.config import Settings
from app.model_loader import load_model
from app.fingerprint import (
    verify_fingerprint,
    EXPECTED_FINGERPRINT,
)


def main() -> int:
    try:
        settings = Settings.from_env()
        if not settings.fingerprint_payload_path:
            raise ValueError("FINGERPRINT_PAYLOAD_PATH is required")

        print("Loading model...")
        model = load_model(settings)

        print("Verifying model fingerprint...")
        print(f"Expected: {EXPECTED_FINGERPRINT}")

        observed = verify_fingerprint(
            model,
            settings.fingerprint_payload_path,
        )

        print(f"Observed: {observed}")
        print(f"Model version: {settings.model_version}")
        print("MATCH: Model fingerprint verified")

        return 0

    except Exception as exc:
        print(
            f"FAILED: {type(exc).__name__}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
