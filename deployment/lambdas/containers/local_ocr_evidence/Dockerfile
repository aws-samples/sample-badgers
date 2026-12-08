FROM python:3.12-slim

# Local OCR is a bounded Lambda sidecar. It is invoked only through Lambda's
# Runtime API; no network listener is exposed by this image.
#checkov:skip=CKV_DOCKER_2:Lambda invokes the Runtime API, not Docker HEALTHCHECK
#checkov:skip=CKV_DOCKER_3:Lambda provides the least-privileged execution user
ENV DEBIAN_FRONTEND=noninteractive \
    LAMBDA_TASK_ROOT=/var/task \
    TESSDATA_PREFIX=/opt/tessdata

# Immutable commit behind the upstream tessdata_fast 4.1.0 release tag.
ARG TESSDATA_FAST_COMMIT=65727574dfcd264acbb0c3e07860e4e9e9b22185

WORKDIR ${LAMBDA_TASK_ROOT}

# Keep the image's Debian TSV config beside the pinned trained-data files.
# tessdata_fast's `configs` entry is a symlink unsuitable for this image;
# without the real config, `tesseract ... tsv` silently writes plain text.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        curl \
        poppler-utils \
        tesseract-ocr \
    && mkdir --parents ${TESSDATA_PREFIX} \
    && curl --fail --location --retry 3 \
        https://github.com/tesseract-ocr/tessdata_fast/archive/${TESSDATA_FAST_COMMIT}.tar.gz \
        --output /tmp/tessdata_fast.tar.gz \
    && tar --extract --gzip --file /tmp/tessdata_fast.tar.gz \
        --exclude=configs \
        --strip-components=1 --directory ${TESSDATA_PREFIX} \
    && cp --archive /usr/share/tesseract-ocr/5/tessdata/configs ${TESSDATA_PREFIX}/configs \
    && rm --force /tmp/tessdata_fast.tar.gz \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir awslambdaric -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY ocr_engine.py page_complexity.py lambda_handler.py ${LAMBDA_TASK_ROOT}/

ENTRYPOINT ["/usr/local/bin/python", "-m", "awslambdaric"]
CMD ["lambda_handler.lambda_handler"]
