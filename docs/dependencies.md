# Dependencies and versions

Every dependency of the worker is pinned: the Python packages in `pyproject.toml` and `uv.lock`, the base images by
digest and the Debian packages by version in the `Dockerfile`. This page holds the rule for choosing versions, the
pinned versions with the licence notes that matter, the approved exceptions, and the last security check.

## The update rule

A version is the newest release that is at least two weeks old on the day it is checked. The versions below were
checked on 2026-11-13, so each was released by 2026-10-30. `pyproject.toml` pins every direct dependency exactly, `uv.lock` (committed) holds
every transitive one, and `[tool.uv] exclude-newer` keeps them all on or before 2026-10-30.

To update: choose a new check date, move `exclude-newer` to two weeks before it, raise the pins in `pyproject.toml`
(and the image digests and Debian package versions in the `Dockerfile`), run `uv lock`, rerun the security check
below, and update the table. An exception to the two-week rule needs the owner's approval and is recorded under
[Security check](#security-check-of-the-pinned-versions-2026-11-13).

## Pinned versions

| What | Version | Where it is set |
|---|---|---|
| Python | 3.14.10 (`python:3.14.10-slim-trixie`, pinned by digest) | `pyproject.toml`, `Dockerfile` |
| uv | 0.13.6 (`ghcr.io/astral-sh/uv:0.13.6`, pinned by digest) | `Dockerfile` |
| Docling | 2.145.0 | `pyproject.toml` |
| torch, torchvision (CPU builds, from the PyTorch CPU index) | 2.15.0, 0.29.2 | `pyproject.toml` |
| langchain-core, langchain-openai, langchain-anthropic (the chat models; MIT) | 1.7.3, 1.7.3, 1.7.7 | `pyproject.toml` |
| langgraph (the agents' graphs; MIT) | 1.2.19 | `pyproject.toml` |
| openai, anthropic (the provider SDKs, whose errors `models/output.py` maps; the versions the LangChain packages above lock; both bring `httpx2`, and `opentelemetry-api` without an SDK comes with anthropic) | 3.41.0, 2.3.0 | `pyproject.toml` |
| httpx2 (the provider SDKs' HTTP client; the tests build its requests and responses) | 2.16.0 | `pyproject.toml` (development) |
| httpx | 0.28.1 | `pyproject.toml` |
| redis (redis-py, released 2026-07-30) | 8.1.0 | `pyproject.toml` |
| attrs (used by the generated client) | 26.1.0 | `pyproject.toml` |
| pikepdf (the clean stage; MPL-2.0, released 2026-10-11, qpdf 12.4.2 inside) | 10.17.0 | `pyproject.toml` |
| pypdfium2 (the triage stage; already installed by Docling, released 2026-10-04) | 5.14.0 | `pyproject.toml` |
| pi-heif (the images stage's HEIC decoder; released 2026-06-10). The binding is BSD-3-Clause; its wheel bundles libheif and libde265 (LGPL-3.0, decode only, no x265 encoder). Never pillow-heif, whose wheel bundles x265 (GPL) | 1.4.0 | `pyproject.toml` |
| qdrant-client (the index; Apache-2.0, released 2026-10-22; REST only, its gRPC and protobuf dependencies come along unused) | 1.20.0 | `pyproject.toml` |
| openapi-python-client (client generator) | 0.29.1 | `pyproject.toml` (development) |
| pytest, pytest-cov | 9.2.0, 7.1.0 | `pyproject.toml` (development) |
| ruff | 0.17.3 | `pyproject.toml` (development) |
| mypy | 2.4.1 | `pyproject.toml` (development) |
| Tesseract | 5.5.0 (Debian trixie `tesseract-ocr` and `libtesseract5` 5.5.0-1+b1), with `tesseract-ocr-por`, `tesseract-ocr-eng` and `tesseract-ocr-osd` (orientation detection, used to straighten pages) 1:4.1.0-2 | `Dockerfile` |

## Tesseract

**Tesseract differs from the architecture spine**, which names 5.5.4: only Debian unstable has
that version. The image uses trixie's 5.5.0, pinned by package version, so that every package comes
from the base image's own release. A Debian point release can replace these versions in the
archive, and the build then fails at `apt-get install`: look up the new versions with
`apt-cache policy tesseract-ocr libtesseract5 tesseract-ocr-por tesseract-ocr-eng tesseract-ocr-osd`
in the pinned Python image, update the pins in the `Dockerfile` and the table above, and rerun the
image check ([Development and testing](development.md#the-images)).

## Security check of the pinned versions (2026-11-13)

`uvx pip-audit` over `uv export --no-hashes` and Trivy 0.76.1 (the pipeline's image) over the
lockfile and the production image:

- **soupsieve 4.0.1** (transitive: Docling, then beautifulsoup4) is an exception to the two-week
  rule, approved by Dalton on 2026-11-13: 3.0.4 has CVE-2026-126190 (HIGH, a denial of service in
  the descendant combinator), fixed in 4.0, and 4.0.1 (released 2026-11-04) is the fixed release.
  `[tool.uv] exclude-newer-package` allows soupsieve up to 2026-11-05 only; remove that line once
  the global `exclude-newer` date passes 2026-11-04.
- **zlib1g**: the image installs trixie's current security update, unpinned because the security
  archive keeps only the newest version (on 2026-11-13, `1:1.3.dfsg+really1.3.1-1+deb13u1`, which
  fixes CVE-2026-76844 and CVE-2026-85091).
- **glibc** (`libc6`, `libc-bin`): the same way, since 2026-12-10 (`2.41-12+deb13u6`, which fixes
  CVE-2026-136270; the base image carries `2.41-12+deb13u4`).
- Every other high or critical finding in the image is a Debian package with no fix released
  (Trivy status `affected`, `will_not_fix` or `fix_deferred`), including Tesseract 5.5.0 and
  libxml2; the pipeline's image gate counts only fixable findings.
- pip-audit cannot check torch and torchvision (`+cpu` builds come from the PyTorch index, not
  PyPI); Trivy reported nothing for them.
