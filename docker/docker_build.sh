#!/usr/bin/env bash

set -ex

IMAGE_NAME='ogbench'

DOCKER_BUILDKIT=1 docker build --progress=plain \
    -t "${IMAGE_NAME}:1.1.5" -f $(pwd)/docker/Dockerfile  $(pwd)
