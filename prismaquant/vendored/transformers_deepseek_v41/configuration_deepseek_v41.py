"""DeepSeek V4.1 checkpoint and staged text configurations."""
from transformers import PreTrainedConfig


class DeepseekV41TextConfig(PreTrainedConfig):
    model_type = "deepseek_v41_text"
    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    rope_theta: float = 10000
    compress_rope_theta: float = 160000
    max_position_embeddings: int = 1048576
    compress_ratios: tuple = ()
    kv_source_layer_ids: tuple = ()
    index_source_layer_ids: tuple = ()
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rms_norm_eps: float = 1e-20
    moe_intermediate_size: int = 2304
    swiglu_limit: float = 10.0
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    engram_layer_ids: tuple = ()
    engram_num_embeddings: tuple = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        scaling = kwargs.pop("rope_scaling", kwargs.pop("rope_parameters", None))
        super().__post_init__(**kwargs)
        self.rope_parameters = scaling
        if not self.compress_ratios:
            self.compress_ratios = (0,) * self.num_hidden_layers
        if self.scoring_func != "sqrtsoftplus" or self.topk_method != "noaux_tc" or self.n_shared_experts != 1:
            raise ValueError("expected sqrtsoftplus, noaux_tc and one shared expert")


class DeepseekV41Config(PreTrainedConfig):
    model_type = "deepseek_v41"
    sub_configs = {"text_config": DeepseekV41TextConfig}
    text_config: DeepseekV41TextConfig | dict | None = None
    vision_config: dict | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if not isinstance(self.text_config, DeepseekV41TextConfig):
            self.text_config = DeepseekV41TextConfig(**(self.text_config or {}))
        super().__post_init__(**kwargs)
