"""The forward convention of a profile-built MTP module, shared by Hessian capture and MTP distillation."""
from inspect import signature


def mtp_draft_hidden(mtp, body, model, embeds, body_hidden, position_ids):
    """Run one teacher-forced MTP step. A module that takes `position_embeddings` and `causal_mask` gets both.

    Only that form reads `body.rotary_emb` and `model.config`."""
    params = signature(mtp.forward).parameters
    if "position_embeddings" not in params or "causal_mask" not in params:
        return mtp(embeds, body_hidden, position_ids)
    from transformers.masking_utils import create_causal_mask

    bsz, seqlen = body_hidden.shape[:2]
    cache_key = "cache" if "cache" in signature(create_causal_mask).parameters else "past_key_values"
    return mtp(inputs_embeds=embeds, body_hidden_states=body_hidden,
               position_embeddings=body.rotary_emb(embeds, position_ids.view(1, bsz, seqlen).expand(3, bsz, seqlen)),
               causal_mask=create_causal_mask(config=model.config, inputs_embeds=embeds, attention_mask=None,
                                              position_ids=position_ids, **{cache_key: None}),
               position_ids=position_ids)
