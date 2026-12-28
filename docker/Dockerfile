# Local test image: Python 3.12 with the upstream Rust library, pearl_mining,
# built from source, and upstream's Python packages that the verifier and the
# tests use. None has a published wheel, and building them in a container
# keeps Rust off the host. No GPU is needed for anything in here.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl git \
 && rm -rf /var/lib/apt/lists/*

RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH=/root/.cargo/bin:$PATH

# Check out upstream at the pinned commit, so the tile format and the
# way tiles are recomputed can't move, and apply this repo's patches.
COPY patches /opt/pouw/patches
COPY scripts/fetch_upstream.sh /opt/pouw/scripts/fetch_upstream.sh
RUN bash /opt/pouw/scripts/fetch_upstream.sh /opt/upstream

RUN pip install --no-cache-dir uv maturin \
 && for crate in py-pearl-mining pearl-blake3; do \
      (cd /opt/upstream/$crate && maturin build --release -o /wheels) || exit 1; \
    done

WORKDIR /work
COPY pyproject.toml /work/pyproject.toml
# Upstream's packages require PyTorch, which here needs only its CPU build.
# --no-sources keeps uv from following upstream's workspace to its CUDA build
# and to the source trees of the two wheels built above.
RUN uv pip install --system --index-url https://download.pytorch.org/whl/cpu "torch==2.13.*" \
 && uv pip install --system --no-sources /wheels/*.whl \
      /opt/upstream/miner/miner-utils /opt/upstream/miner/pearl-gateway /opt/upstream/miner/miner-base \
      -r pyproject.toml --group dev
ENV PYTHONPATH=/work/src
