# The image Testament's runners run this repo's pytest suite in (`.testament.toml`, [image]).
# Same install as .github/workflows/tests.yml: numpy and pytest, nothing else.
# Pinned by digest so every runner tests on the same base; move the pin on purpose.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# git: tests/test_changelog_released.py reads release tags. tar: the runner unpacks with it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git tar \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy>=1.24" pytest
# A runner refuses an image that runs as root.
RUN useradd --create-home tester
USER tester
