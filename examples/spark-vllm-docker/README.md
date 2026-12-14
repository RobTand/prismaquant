# Qwen4-35B-A3B Tessera recipes for spark-vllm-docker

These recipes serve `rdtand/Qwen4-35B-A3B-PrismaQuant-Universal` (base `Qwen/Qwen4-35B-A3B`)
on one DGX Spark with [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker).
The directory has the same layout as that repository: `recipes/` and `mods/`.

No recipe in this directory has served a model. See [Limits](#limits) before you use them.

## Recipes

| Recipe | Container | Checkpoint |
|---|---|---|
| `qwen4-35b-a3b-tessera-image` | Reviewed image, pulled | Text only: the `main` revision |
| `qwen4-35b-a3b-tessera-image-vision` | Reviewed image, pulled | Text, vision and MTP: a local directory |
| `qwen4-35b-a3b-tessera-mod` | `vllm-node` plus one mod | Text only: the `main` revision |
| `qwen4-35b-a3b-tessera-mod-vision` | `vllm-node` plus one mod | Text, vision and MTP: a local directory |

The text-only checkpoint has no vision tower and no MTP head. Use it when GPU memory is small.

### Image mode

The image is `ghcr.io/robtand/tessera-vllm-qwen4@sha256:bb9a79c4…`. It has the digest of one of the
reviewed Qwen4 images in `AGENTS.md`. It contains Tessera and the patched vLLM, and the recipe has no mods.
The digest alone does not put this image in a reviewed cell. Each Qwen4 cell of the pinned Tessera runtime
contract names a full image reference in a private registry, and `cell_matches_runtime_image` in
`src/tessera/serving/contract.py` compares the full reference. The GHCR reference is a different reference.
Run the recipe by its path:

```sh
cd spark-vllm-docker
./run-recipe.sh /path/to/prismaquant/examples/spark-vllm-docker/recipes/qwen4-35b-a3b-tessera-image.yaml --solo --setup
```

### Mod mode

The recipe uses the `vllm-node` image that you build from spark-vllm-docker, and one mod:
[`mods/tessera-qwen4`](mods/tessera-qwen4/README.md) from this directory. It installs Tessera and
edits two vLLM source files.

The vLLM of the current `vllm-node` image (`prebuilt-vllm-current`) has native Qwen4 support.
Do not add `mods/qwen4` from spark-vllm-docker. A review on 2026-12-13 found that its patch does not
apply to that vLLM, so the runner stops before the next mod. `mods/tessera-qwen4` stops with an error when the vLLM does not
register `Qwen4MoeForConditionalGeneration` or has no `config/engram.py`.

The runner finds mods in its own checkout. Copy the files first:

```sh
cp recipes/*.yaml /path/to/spark-vllm-docker/recipes/
cp -r mods/tessera-qwen4 /path/to/spark-vllm-docker/mods/
cd /path/to/spark-vllm-docker
./run-recipe.sh qwen4-35b-a3b-tessera-mod --solo --setup
```

Omit `--setup` when the image and the checkpoint are on the machine.

## Vision and MTP checkpoint

The packager publishes no Hub revision that has an MTP head.
Make the checkpoint from the `catalog` revision, then mount it at `/checkpoint`:

```sh
python -m prismaquant.pact_checkpoint_catalog --hub rdtand/Qwen4-35B-A3B-PrismaQuant-Universal \
    select --card 128 --platform sm_121 --vision --mtp --acknowledge-engine-args --output "$HOME/qwen4-vl-mtp"
./run-recipe.sh qwen4-35b-a3b-tessera-mod-vision --solo -v "$HOME/qwen4-vl-mtp:/checkpoint"
```

The `select` command needs PrismaQuant and the pinned Tessera. It prints `serve_command`.
The arguments of that command must agree with the recipe.

To serve a different checkpoint, change `defaults.model` in a copy of the recipe:

- A vision revision without MTP. `select --vision` prints its `native_revision`.
  Set `defaults.model` to the repository ID, remove the `--speculative-config` line, and add
  `-- --revision NAME` to the `run-recipe.sh` command.
- A text-only revision that is not `main`. Add `-- --revision NAME` to the text recipe and remove
  the `model:` line. With that line, `--setup` downloads `main`.

## Arguments

All four commands have the same arguments. Only the last line is different.
A test compares each command with `serve_command` in `prismaquant/pact_checkpoint_catalog.py`.

| Argument or variable | Reason |
|---|---|
| `TESSERA_SERVE_MODE=resident` | The Tessera residency mode. The catalog prices resident bytes. |
| `VLLM_PLUGINS=tessera` | vLLM loads only the Tessera plugin. |
| `--dtype bfloat16`, `--tensor-parallel-size 1`, `--enforce-eager` | The Qwen4 runtime cells are eager cells with one rank. |
| `--tokenizer-mode hf` | The catalog requires it for Qwen4. With `auto`, vLLM selects the `qwen4` mode. |
| `--engram-config '{"disk_offload":true}'` | vLLM reads the n-gram tables from disk. On unified memory, a resident table uses GPU memory. |
| `--moe-backend triton`, `--load-format safetensors`, `--safetensors-load-strategy lazy` | The measured engine options in `configs/pact/qwen4-35b-a3b.json`. |
| `--language-model-only` | Text recipes only. The Qwen4 loader needs it for a checkpoint without a vision tower. |
| `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` | Vision recipes only. It starts the MTP draft head. |

The recipe file writes each JSON brace two times, because the runner applies `str.format` to the command.

The command has only the placeholders `{model}`, `{host}` and `{port}`. The runner options `--gpu-mem`,
`--max-model-len` and `--tp` have no effect. Put other vLLM arguments after `--`:

```sh
./run-recipe.sh qwen4-35b-a3b-tessera-mod --solo -- --gpu-memory-utilization 0.8 --max-model-len 32768
```

## Limits

- No GPU run and no container run was done for these files. The tests read the files only.
- On 2026-12-13, the Hub repository and the GHCR image refused a request without credentials
  (HTTP 401 and HTTP 403). Until they are public, give credentials in three places:
  - On the host, set `HF_TOKEN` or run `hf auth login`. `--setup` runs `hf-download.sh` (`uvx hf download`) on the host,
    and `pact_checkpoint_catalog select` reads the Hub on the host.
  - For the container, set `CONTAINER_HF_TOKEN`. vLLM in the container reads the Hub with it.
  - For the image, run `docker login ghcr.io`.
- That `main` is the text-only checkpoint comes from issue #6337. It was not read from the Hub.
  The `select` command prints the revision and the arguments of each checkpoint.
- Mod mode is outside the reviewed Qwen4 cells of the Tessera runtime contract. Those cells name
  exact images. In the pinned Tessera source, only the export admission, the census and the receipt
  tools compare the image name. No serve has shown that the plugin accepts `vllm-node`.
- `patch_vllm.py` was applied to vLLM `main` at `e1881041a3a6`. It was not applied to the vLLM of
  `prebuilt-vllm-current` (`465cfbe6c`). A later vLLM change can make the script refuse.
- The two modes use different Tessera commits. The image has `980c6d76b353`. The mod installs the
  pin in `prismaquant/tessera_runtime/tessera_serving_runtime_pin.json`.
- The recipes use no Qwen4 reasoning parser and no Qwen4 tool-call parser.
  vLLM has them, but they are not verified with `--tokenizer-mode hf`.
