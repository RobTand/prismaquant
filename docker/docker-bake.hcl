group "default" {
  targets = ["worker-cuda-amd64", "worker-cuda-arm64", "worker-rocm-amd64", "relay-amd64", "relay-arm64"]
}
target "worker-cuda-amd64" {
  dockerfile = "docker/Dockerfile.pq-worker"
  platforms = ["linux/amd64"]
}
target "worker-cuda-arm64" {
  inherits = ["worker-cuda-amd64"]
  platforms = ["linux/arm64"]
}
target "worker-rocm-amd64" {
  dockerfile = "docker/Dockerfile.pq-worker-rocm"
  platforms = ["linux/amd64"]
}
target "relay-amd64" {
  dockerfile = "docker/Dockerfile.pq-relay"
  platforms = ["linux/amd64"]
}
target "relay-arm64" {
  inherits = ["relay-amd64"]
  platforms = ["linux/arm64"]
}
