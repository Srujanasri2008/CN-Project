#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${PROJECT_ROOT}/third_party"
VENV_DIR="${PROJECT_ROOT}/.venv"

NS3_VERSION="${NS3_VERSION:-3.43}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
CUDA_TAG="${CUDA_TAG:-cu124}"

if ! command -v nvidia-smi &>/dev/null; then
    echo "[INFO] No NVIDIA GPU detected. Switching PyTorch/LibTorch to CPU mode."
    CUDA_TAG="cpu"
fi

echo "=== [1/7] Creating SG-MARL repository structure ==="
mkdir -p "${PROJECT_ROOT}"/{scenario,traces,pysim/tests,agent/configs,agent/checkpoints,experiments/configs,results/raw,results/figures,scripts}
mkdir -p "${PROJECT_ROOT}"/ns3/scratch/uav
mkdir -p "${PROJECT_ROOT}"/ns3/contrib/sgmarl/{model,helper,controller}
mkdir -p "${THIRD_PARTY_DIR}"

echo "=== [2/7] Installing Ubuntu build dependencies ==="
sudo apt-get update
sudo apt-get install -y \
    build-essential g++ cmake ninja-build git wget curl unzip pkg-config \
    python3 python3-dev python3-venv python3-pip \
    libboost-all-dev libprotobuf-dev protobuf-compiler \
    libyaml-cpp-dev libsqlite3-dev libgsl-dev

echo "=== [3/7] Setting up Python virtual environment ==="
if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel setuptools

if [ "${CUDA_TAG}" = "cpu" ]; then
    pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu
else
    pip install "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

pip install \
    torch-geometric \
    numpy pandas scipy matplotlib pyyaml tensorboard pytest gymnasium

echo "=== [4/7] Downloading LibTorch C++ (CXX11 ABI) ==="
LIBTORCH_DIR="${THIRD_PARTY_DIR}/libtorch"
if [ ! -d "${LIBTORCH_DIR}" ]; then
    LIBTORCH_ZIP="${THIRD_PARTY_DIR}/libtorch.zip"
    if [ "${CUDA_TAG}" = "cpu" ]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}%2Bcpu.zip"
    else
        LIBTORCH_URL="https://download.pytorch.org/libtorch/${CUDA_TAG}/libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}%2B${CUDA_TAG}.zip"
    fi
    wget -O "${LIBTORCH_ZIP}" "${LIBTORCH_URL}" || wget -O "${LIBTORCH_ZIP}" "${LIBTORCH_URL/cxx11-abi-/}"
    unzip -q "${LIBTORCH_ZIP}" -d "${THIRD_PARTY_DIR}"
    rm -f "${LIBTORCH_ZIP}"
else
    echo "[INFO] LibTorch already present at ${LIBTORCH_DIR}"
fi

echo "=== [5/7] Downloading NS-${NS3_VERSION} and ns3-ai ==="
NS3_DIR="${THIRD_PARTY_DIR}/ns-allinone-${NS3_VERSION}/ns-${NS3_VERSION}"
if [ ! -d "${NS3_DIR}" ]; then
    cd "${THIRD_PARTY_DIR}"
    wget -O "ns-allinone-${NS3_VERSION}.tar.bz2" \
        "https://www.nsnam.org/releases/ns-allinone-${NS3_VERSION}.tar.bz2"
    tar -xjf "ns-allinone-${NS3_VERSION}.tar.bz2"
    rm -f "ns-allinone-${NS3_VERSION}.tar.bz2"
else
    echo "[INFO] NS-${NS3_VERSION} already present at ${NS3_DIR}"
fi

NS3_AI_DIR="${NS3_DIR}/contrib/ns3-ai"
if [ ! -d "${NS3_AI_DIR}" ]; then
    git clone https://github.com/hust-diangroup/ns3-ai.git "${NS3_AI_DIR}"
fi

echo "=== [6/7] Linking project folders and configuring NS-3 ==="
ln -sfn "${PROJECT_ROOT}/ns3/scratch/uav" "${NS3_DIR}/scratch/uav"
if [ -f "${PROJECT_ROOT}/ns3/contrib/sgmarl/CMakeLists.txt" ]; then
    ln -sfn "${PROJECT_ROOT}/ns3/contrib/sgmarl" "${NS3_DIR}/contrib/sgmarl"
fi

cd "${NS3_DIR}"
cmake -S . -B cmake-cache -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DNS3_EXAMPLES=OFF \
    -DNS3_WARNINGS_AS_ERRORS=OFF \
    -DTorch_DIR="${LIBTORCH_DIR}/share/cmake/Torch"
cmake --build cmake-cache

if [ -d "${NS3_AI_DIR}/python_utils" ]; then
    pip install -e "${NS3_AI_DIR}/python_utils"
elif [ -d "${NS3_AI_DIR}/py_interface" ]; then
    pip install -e "${NS3_AI_DIR}/py_interface"
fi

echo "=== [7/7] Writing environment helper (scripts/env.sh) ==="
cat <<ENVEOF > "${PROJECT_ROOT}/scripts/env.sh"
export SG_MARL_ROOT="${PROJECT_ROOT}"
export NS3_DIR="${NS3_DIR}"
export LIBTORCH_DIR="${LIBTORCH_DIR}"
export CMAKE_PREFIX_PATH="${LIBTORCH_DIR}:\${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="${LIBTORCH_DIR}/lib:\${LD_LIBRARY_PATH:-}"
source "${VENV_DIR}/bin/activate"
ENVEOF

echo ""
echo "Setup complete! Run: source scripts/env.sh"
