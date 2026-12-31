variable "PQX_EXT_CUDA_VERSION" { default = "0.4.1" }
variable "PQX_EXT_CUDA_AMD64_SHA256" { default = "e3ec9b662234fdd4b147414ad53ac78ff5aa17cd9286762d8257b92418f5d4e9" }
variable "PQX_EXT_CUDA_AMD64_WHEEL_URL" { default = "" }
variable "PQX_EXT_CUDA_AMD64_WHEEL_FILE" { default = "" }
variable "PQX_EXT_CUDA_AMD64_WHEEL_SHA256" { default = "" }
variable "PQX_EXT_CUDA_ARM64_SHA256" { default = "3b14005dace6178e6481e7930bcbf38890889d87e53a4f9afe137c75c19fff63" }
variable "PQX_EXT_CUDA_ARM64_WHEEL_URL" { default = "" }
variable "PQX_EXT_CUDA_ARM64_WHEEL_FILE" { default = "" }
variable "PQX_EXT_CUDA_ARM64_WHEEL_SHA256" { default = "" }
variable "PQX_EXT_ROCM_VERSION" { default = "0.4.1" }
variable "PQX_EXT_ROCM_AMD64_SHA256" { default = "126f00ae5c014c4ec919e30ab08dd59a934f0686ffd16ee2eedcc71c1c83e6ee" }
variable "PQX_EXT_ROCM_AMD64_WHEEL_URL" { default = "" }
variable "PQX_EXT_ROCM_AMD64_WHEEL_FILE" { default = "" }
variable "PQX_EXT_ROCM_AMD64_WHEEL_SHA256" { default = "" }

group "default" {
  targets = ["worker-cuda-amd64", "worker-cuda-arm64", "worker-rocm-amd64", "relay-amd64", "relay-arm64"]
}
target "worker-cuda-amd64" {
  dockerfile = "docker/Dockerfile.pq-worker"
  platforms = ["linux/amd64"]
  args = {
    PQX_EXT_VERSION = PQX_EXT_CUDA_VERSION
    PQX_EXT_SHA256_AMD64 = PQX_EXT_CUDA_AMD64_SHA256
    PQX_EXT_WHEEL_URL = PQX_EXT_CUDA_AMD64_WHEEL_URL
    PQX_EXT_WHEEL_FILE = PQX_EXT_CUDA_AMD64_WHEEL_FILE
    PQX_EXT_WHEEL_SHA256 = PQX_EXT_CUDA_AMD64_WHEEL_SHA256
  }
}
target "worker-cuda-arm64" {
  dockerfile = "docker/Dockerfile.pq-worker"
  platforms = ["linux/arm64"]
  args = {
    PQX_EXT_VERSION = PQX_EXT_CUDA_VERSION
    PQX_EXT_SHA256_ARM64 = PQX_EXT_CUDA_ARM64_SHA256
    PQX_EXT_WHEEL_URL = PQX_EXT_CUDA_ARM64_WHEEL_URL
    PQX_EXT_WHEEL_FILE = PQX_EXT_CUDA_ARM64_WHEEL_FILE
    PQX_EXT_WHEEL_SHA256 = PQX_EXT_CUDA_ARM64_WHEEL_SHA256
  }
}
target "worker-rocm-amd64" {
  dockerfile = "docker/Dockerfile.pq-worker-rocm"
  platforms = ["linux/amd64"]
  args = {
    PQX_EXT_VERSION = PQX_EXT_ROCM_VERSION
    PQX_EXT_SHA256_ROCM_AMD64 = PQX_EXT_ROCM_AMD64_SHA256
    PQX_EXT_WHEEL_URL = PQX_EXT_ROCM_AMD64_WHEEL_URL
    PQX_EXT_WHEEL_FILE = PQX_EXT_ROCM_AMD64_WHEEL_FILE
    PQX_EXT_WHEEL_SHA256 = PQX_EXT_ROCM_AMD64_WHEEL_SHA256
  }
}
target "relay-amd64" {
  dockerfile = "docker/Dockerfile.pq-relay"
  platforms = ["linux/amd64"]
}
target "relay-arm64" {
  inherits = ["relay-amd64"]
  platforms = ["linux/arm64"]
}
