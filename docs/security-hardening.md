# Security hardening and reproducible validation

## Dependency installation and regeneration

`requirements.txt` and `requirements-dev.txt` remain the human-maintained inputs.
`requirements.lock` and `requirements-dev.lock` pin the complete dependency closure,
including distribution SHA-256 hashes and platform markers. Docker installs the
runtime lock; CI and Windows development install the development lock:

```text
python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock
python -m pip check
```

The locks were generated with uv 0.14.0 for Python 3.12, using the tested Windows
environment at commit `15f1aff` as `requirements-constraints.txt`. This preserves
existing versions instead of implicitly upgrading transitive packages. Linux-only
dependencies absent from that environment are resolved and pinned in the lock.
No model-critical version was changed. PyYAML 6.0.5, already installed transitively,
is now an explicit input because the service directly parses model metadata.

Install `requirements-security-tools.txt` in an isolated tooling environment, then
regenerate both locks from the repository root:

```text
uv --no-config --no-python-downloads pip compile requirements.txt --constraint requirements-constraints.txt --universal --python-version 3.12 --only-binary :all: --generate-hashes --default-index https://pypi.org/simple --output-file requirements.lock
uv --no-config --no-python-downloads pip compile requirements-dev.txt --constraint requirements-constraints.txt --constraint requirements.lock --universal --python-version 3.12 --only-binary :all: --generate-hashes --default-index https://pypi.org/simple --output-file requirements-dev.lock
```

Review changes to constraints and locks together. An intentional security upgrade
must change the relevant constraint explicitly and rerun model fingerprint tests.
The validated deployment targets are Linux x86-64 and Windows x86-64, Python 3.12;
the universal resolver output is not proof that every other architecture works.
The Python image tag and apt package versions remain floating: these locks provide
Python dependency reproducibility, not a fully immutable operating-system image.

## Reference-file trust boundary

The reference path is an operator/CLI setting, not an HTTP input. Nevertheless,
the previous unrestricted `Path.open()` could read any file accessible to the
process if that configuration was changed. References must now be JSONL regular
files within the absolute operator-approved `FINGERPRINT_REFERENCE_ROOT`.
Parent traversal, outside-root paths, alternate data streams, directories,
oversized files, and symlinks/reparse points are rejected.

Linux defaults to `/reference`; Windows defaults to `reference` under the working
directory. Relative payload names resolve within that root. The existing exact
read-only mount `/reference.jsonl` remains supported when the root setting is
unset; the exact configured path is mapped to the fixed `reference.jsonl` leaf
under `/`, and does not authorize other files there.

Windows accepts ordinary local drive paths and relative filenames. The reader
rejects UNC and device namespaces, drive-relative paths, reserved device names,
alternate streams, and components ending in a space or dot. It rebuilds the
target with the configured root's spelling, including on case-sensitive NTFS.

For local development, set `FINGERPRINT_REFERENCE_ROOT` and
`FINGERPRINT_PAYLOAD_PATH` in the trusted process environment before invoking
`python -m scripts.verify_model`. The verifier accepts no path argument.
Deployment wrappers must source these settings from operator-controlled
configuration and must not copy request, tenant, or other untrusted values into
either variable.
Keep the reference root dedicated to approved test payloads, not credentials.
The reader permits at most 2 MiB and exactly 200 transactions. The expected
fingerprint and its rounding/probability calculation are unchanged.

Linux walks directory descriptors with `O_NOFOLLOW`, including parent components,
and checks the opened regular file before a bounded read. Windows rejects reparse
points before opening and rechecks identity afterward; directory ACLs must prevent
hostile concurrent replacement. These checks do not turn a writable Windows root
into a secure sandbox. Keep both model and reference mounts read-only and owned
by the deployment administrator. Projected ConfigMap/Secret symlinks are rejected;
use a read-only regular-file/subPath mount or an approved materialization step.

## Artifact provenance and deserialization

Production still checks `approved_for_production=yes` on the exact pinned registry
version before artifact retrieval. Integration still permits the candidate, but
registry models cannot become ready without fingerprint verification.

The service no longer lets artifact metadata select MLflow's deserialization
format or dynamically extend Python's import path. It retrieves the pinned
artifact directory, safely parses its `MLmodel`, requires Skops and the fixed
`model.skops` member, rejects embedded code/custom loaders, and checks declared
and embedded custom types against the five-type allowlist in `model_security.py`.
The list matches the existing calibrated XGBoost artifact. It is never expanded
from the artifact itself. Inspection and deserialization consume the same bounded
bytes, preventing a second file-open race.

Metadata is limited to 1 MiB; serialized models to 32 MiB; archives to 10,000
members and 256 MiB declared uncompressed size. Encrypted archives, duplicate or
unsafe member names, and non-Skops serialization are rejected. MLflow's existing
deserialization kill switches remain honored; this code does not enable them.

Skops allowlisting is not a general-purpose execution sandbox or a proof of model
authenticity. Approved Python/XGBoost types and parsers must remain patched and
trusted. Registry/storage write permissions, TLS, production approvals, artifact
immutability, resource limits, and rollout authorization remain deployment
responsibilities. The behavioral fingerprint is not a signature. The shared
registry was not contacted and its ACLs/remote metadata were not inspected.

## Offline CI semantics

CI installs the hash-locked binary wheels and runs the complete test suite.
`scripts/smoke_container.py` then runs two credential-free containers with no
network, UID/GID 10001, read-only root filesystems, writable `/tmp`, all
capabilities dropped, and no new privileges:

| State | Setup | Health | Ready | Valid prediction |
|---|---|---|---|---|
| Temporary | Integration mode with unreachable loopback MLflow URI | 200 | 503 | 503 |
| Fatal | Production configuration missing required reference path | 503 | 503 | 503 |
| Verified | Local approved artifact and reference mounted read-only | 200 | 200 | 200 |

The verified container probe is available as `--probe verified` for local model
validation. CI does not download or embed the team's model; successful verified
readiness is also covered by the full startup tests. Every terminal initialization
failure, including a permanent local-development failure, is now unhealthy.
Trace headers are asserted in all smoke scenarios. Failure logs are shown and
started smoke containers are removed in `finally` blocks.

## Advisory review

On 2026-12-31, pip-audit 2.10.1 reported one known vulnerability across the
108-package universal development lock (including all Linux and Windows entries): Pillow 13.0.0,
[CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
The published advisory lists no patched version. The service exposes numeric
inference, not image upload/ImageMath processing; that reduces the identified
exposure but is not a claim that the dependency is vulnerability-free.
No advisory was ignored, no arbitrary version upgrade was made, and the audit
remains nonzero. Coordinate remediation or documented risk treatment with Sara
and Alaa. Recheck the advisory before release.

SonarCloud was not run. No Sonar rule was suppressed and no passing security
grade is claimed. A Python advisory audit also does not replace an OS/container
vulnerability scan or registry/deployment review.

## Verified local results

| Check | Result |
|---|---|
| Windows Python 3.12.10 full pytest suite | 189 passed; one existing OpenTelemetry deprecation warning |
| Linux Docker Python 3.12.16 full pytest suite | 189 passed; same warning |
| Dependency consistency | `pip check` passed on Windows and in the Linux image/test environment |
| Binary wheel availability | Linux x86-64 and Windows x86-64 Python 3.12 resolutions passed; Linux wheel installation also completed in Docker |
| Final Docker image | `fraud-ml-serving:mission4` built successfully with binary-only, hash-verified runtime dependencies |
| Offline temporary registry outage | Health 200, readiness 503, valid prediction 503 |
| Offline permanent configuration error | Health/readiness/valid prediction all 503 |
| Existing local model and approved 200-row reference | Original fingerprint matched; container health/readiness/valid prediction all 200 |
| Existing local model and separate synthetic mismatch fixture | Health/readiness/valid prediction all 503 |
| Container restrictions | UID/GID 10001, read-only root, writable `/tmp`, no network, all capabilities dropped, no new privileges verified |
| Linux path protection | Real file/parent symlinks, traversal and outside-root reads rejected |
| CI workflow syntax | YAML parsing, configured triggers/permissions and Bash syntax passed |
| Whitespace | `git diff --check` passed; extra conftest EOF blank line removed |
| Dependency advisory audit | Nonzero: one unfixed Pillow advisory; no ignored findings |
| Hosted GitHub Actions, SonarCloud, OS image scan, shared registry | Not executed or accessed |

No model or reference source files were modified. Model/reference validation used
read-only Docker mounts; the negative fixture was created separately in ignored
temporary tooling storage. All validation containers were removed. No Git history
or other repository was changed.
