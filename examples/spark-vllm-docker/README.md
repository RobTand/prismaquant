# Serve a checkpoint on DGX Spark

Use the [spark-vllm-docker launcher](https://github.com/eugr/spark-vllm-docker)
and the [vLLM Docker guide](https://docs.vllm.ai/en/latest/deployment/docker/).
This directory has no validated Spark recipe.

1. Check the model architecture and quantization format in `config.json`.
   Use an image that supports both on the Spark GPU.
2. Choose a recipe in the launcher checkout. Match the model revision and
   engine arguments to the checkpoint. Enable vision or speculative decoding
   only if the checkpoint and runtime support them.
3. For a local checkpoint, mount its directory with
   `-v "$CHECKPOINT:/checkpoint:ro"`. Set `defaults.model` to `/checkpoint`.
   For a Hub checkpoint, use the repository ID and specify the revision.
4. Run `./run-recipe.sh --help` in the launcher checkout.
   Use `--solo` for one Spark. Check the model name at `/v1/models` after startup.

## Private images and checkpoints

- Use `docker login` with the image registry before you pull a private image.
- For host downloads, run `hf auth login` or set `HF_TOKEN`.
- If vLLM downloads from the Hub inside the container, set `CONTAINER_HF_TOKEN`
  for the launcher. Keep tokens out of recipes and logs.
