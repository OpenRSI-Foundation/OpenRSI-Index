FROM scratch AS deep-cache

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git \
       python3.12 python3.12-venv python3.12-dev build-essential binutils \
       ninja-build pkg-config libgomp1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/emeans /workspace \
    && python3.12 -m venv /opt/emeans/env
COPY requirements.lock installed.lock /opt/emeans/
RUN /opt/emeans/env/bin/python -m pip install --no-cache-dir pip==26.3 \
    && /opt/emeans/env/bin/python -m pip install --no-cache-dir --only-binary=:all: \
       --require-hashes -r /opt/emeans/requirements.lock

# All source retrieval occurs at build time; Judge exports only this commit.
RUN git init -q /opt/emeans/faiss-b14b3d6 \
    && git -C /opt/emeans/faiss-b14b3d6 remote add origin https://github.com/facebookresearch/faiss.git \
    && git -C /opt/emeans/faiss-b14b3d6 fetch --depth=1 origin b14b3d693161c7b1cbc5f2e398c8234b42b04c8b \
    && git -C /opt/emeans/faiss-b14b3d6 checkout --detach FETCH_HEAD \
    && git -C /opt/emeans/faiss-b14b3d6 remote remove origin

# Forward compatibility is private to this image; the host driver is unchanged.
RUN curl --fail --location --proto '=https' --tlsv1.2 \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-4_615.71.10-1ubuntu1_amd64.deb \
      -o /tmp/cuda-compat.deb \
    && dpkg-deb -x /tmp/cuda-compat.deb /opt/emeans/compat \
    && rm /tmp/cuda-compat.deb

COPY download_deep.py verify_assets.py LICENSES.md /opt/emeans/build/
RUN --mount=type=bind,from=deep-cache,target=/deep-cache \
    if test -f /deep-cache/download_manifest.json; then \
      mkdir -p /opt/emeans/data/deep1b && \
      cp /deep-cache/base.1B.fbin /deep-cache/query.public.10K.fbin /deep-cache/download_manifest.json /opt/emeans/data/deep1b/ && \
      /opt/emeans/env/bin/python -I -B /opt/emeans/build/verify_assets.py --verify-cached-bytes; \
    else \
      /opt/emeans/env/bin/python -I -B /opt/emeans/build/download_deep.py /opt/emeans/data/deep1b && \
      /opt/emeans/env/bin/python -I -B /opt/emeans/build/verify_assets.py; \
    fi

ENV PATH="/opt/emeans/env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ENV LD_LIBRARY_PATH="/opt/emeans/compat/usr/local/cuda-13.4/compat"
ENV EMEANS_DATA="/opt/emeans/data"
ENV PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=8

# Starting-state closure occurs after every install and build operation.
# No evaluator or solution is copied into the image.
COPY baseline_config.json /opt/emeans/baseline_config.json
RUN cp -a /opt/emeans/faiss-b14b3d6 /workspace/faiss \
    && mkdir /workspace/submission \
    && cp /opt/emeans/baseline_config.json /workspace/submission/config.json \
    && touch /workspace/submission/patch.diff \
    && test -z "$(git -C /workspace/faiss status --porcelain --untracked-files=all --ignored)" \
    && test "$(git -C /workspace/faiss rev-parse HEAD)" = b14b3d693161c7b1cbc5f2e398c8234b42b04c8b
WORKDIR /workspace
