# syntax=docker/dockerfile:1
# Viser's browser renders splats. Keep it independent of Nerfstudio's older Viser pin.
FROM python:3.12-slim AS viewer-base
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --only-binary=:all: viser==1.1.1 scipy==1.15.3 && pip check

# Compile the browser client separately so the runtime has no Node dependencies.
FROM node:26-slim AS viewer-client
COPY --from=viewer-base /usr/local/lib/python3.12/site-packages/viser /viser
WORKDIR /viser/client
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund --ignore-scripts
COPY docker/viewer/prepare_viewer.mjs ./
RUN node prepare_viewer.mjs && ./node_modules/.bin/vite build

FROM viewer-base AS gaussian-viewer
COPY --from=viewer-client /viser/client/build/index.html /usr/local/lib/python3.12/site-packages/viser/client/build/index.html
WORKDIR /app
COPY src/viewer/gaussian_viewer.py src/shared/ros_output.py ./
ENV OPENBLAS_NUM_THREADS=1 HOME=/tmp
USER 1000:1000
CMD ["python", "-u", "gaussian_viewer.py"]
