
import argparse
import sys

from app.config import Settings
from app.model_loader import load_model
from app.fingerprint import (
    verify_fingerprint,
    EXPECTED_FINGERPRINT,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the fraud model fingerprint"
    )

    parser.add_argument(
        "--reference-root",
        help="Absolute directory authorized to contain the reference file",
    )

    parser.add_argument(
        "--payloads",
        required=True,
        help="Path to reference transactions JSONL file",
    )

    args = parser.parse_args()

    try:
        settings = Settings.from_env()

        print("Loading model...")
        model = load_model(settings)

        print("Verifying model fingerprint...")
        print(f"Expected: {EXPECTED_FINGERPRINT}")

        observed = verify_fingerprint(
            model,
            args.payloads,
            allowed_root=args.reference_root,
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
