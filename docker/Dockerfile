FROM ubuntu:22.04

ARG USER_NAME=dev
ARG USER_UID=1000
ARG USER_GID=${USER_UID}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
		build-essential \
		cmake \
		ninja-build \
		gdb \
		git \
		clang-format \
		ca-certificates \
		sudo \
		libopencv-dev \
		libeigen3-dev \
		nlohmann-json3-dev \
		python3 \
		python3-numpy \
		python3-opencv \
		valgrind \
	&& rm -rf /var/lib/apt/lists/*

RUN groupadd --gid ${USER_GID} ${USER_NAME} \
	&& useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USER_NAME} \
	&& echo "${USER_NAME} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${USER_NAME} \
	&& chmod 0440 /etc/sudoers.d/${USER_NAME}

USER ${USER_NAME}
WORKDIR /workspace
