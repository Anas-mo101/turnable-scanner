# syntax=docker/dockerfile:1.7
# Turntable scanner in a container:  docker compose up -d --build   then  http://localhost:8080
# Development with hot reload:       docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
#
# Layers are ordered from rarely to often changed, and apt/pip downloads are cached between builds, so a
# code change rebuilds in seconds and a dependency change does not download Open3D again.

ARG PY=python:3.12-slim-bookworm

# ---------------------------------------------------------------- build: Python packages + libfreenect
FROM ${PY} AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/apt.conf.d/docker-clean
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates pkg-config libusb-1.0-0-dev

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY docker/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt \
    # Open3D without CUDA (100 MB instead of 450) and without its optional extras (dashboards, pandas, ...)
    && pip install --no-deps open3d-cpu==0.20.0 \
    # only needed to build the Kinect wrapper below
    && pip install cython==3.0.8 setuptools \
    # unused here: Open3D's TensorFlow/PyTorch op libraries and its GUI resources (~75 MB)
    && O3D=$(python -c "import importlib.util as u; print(u.find_spec('open3d').submodule_search_locations[0])") \
    && rm -rf "$O3D"/open3d_tf_ops.so "$O3D"/open3d_torch_ops.so "$O3D"/resources

# libfreenect 0.7.5 with the Python wrapper and two local patches for the Xbox 360 Kinect (see README)
RUN git clone --depth 1 --branch v0.7.5 https://github.com/OpenKinect/libfreenect.git /src/libfreenect
COPY docker/libfreenect-local.patch /src/
RUN cd /src/libfreenect && git apply /src/libfreenect-local.patch \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON3=ON -DBUILD_EXAMPLES=OFF \
        -DBUILD_FAKENECT=OFF -DBUILD_OPENNI2_DRIVER=OFF -DCMAKE_INSTALL_PREFIX=/opt/libfreenect \
        -DPython3_EXECUTABLE=/opt/venv/bin/python \
    && cmake --build build -j"$(nproc)" && cmake --install build \
    && pip uninstall -y cython setuptools \
    && find /opt/venv -name "__pycache__" -prune -exec rm -rf {} + \
    && rm -rf /opt/libfreenect/include /opt/libfreenect/share

# ---------------------------------------------------------------- runtime
FROM ${PY}
ARG DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/apt.conf.d/docker-clean
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 libgomp1 libx11-6 \
    # Open3D links libGL/libEGL even though nothing is drawn here: unpack only the small libglvnd loaders,
    # not the ~200 MB of Mesa drivers apt would add as dependencies.
    && cd /tmp && apt-get download libgl1 libglx0 libegl1 libglvnd0 \
    && for d in ./*.deb; do dpkg -x "$d" /; done && rm -f ./*.deb && ldconfig
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/libfreenect /opt/libfreenect
ENV PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/libfreenect/lib \
    PYTHONPATH=/opt/libfreenect/lib/python3.12/site-packages \
    LIBFREENECT_PREFIX=/opt/libfreenect \
    SCAN_PYTHON=/opt/venv/bin/python \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp
WORKDIR /app
# app code last: changing it only rebuilds these layers
COPY scan env.sh scanner.toml ./
COPY tools/ tools/
COPY host/ host/
COPY cad/refpart.stl cad/refpart_dims.toml cad/
COPY scanner/ scanner/
EXPOSE 8080
ENTRYPOINT ["/app/scan"]
CMD ["gui", "--host", "0.0.0.0", "--no-browser"]
