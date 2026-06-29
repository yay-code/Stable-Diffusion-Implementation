import torch
from clip import clip
from encoder import vae_encoder
from decoder import vae_decoder
from diffusion import diffusion


def preload_models(ckpt_path=None, device="cpu"):
    state_dict = {}
    if ckpt_path is not None:
        if ckpt_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(ckpt_path, device=str(device))
        else:
            raw = torch.load(ckpt_path, map_location=device, weights_only=False)
            state_dict = raw.get("state_dict", raw)

    models = {}

    clip_model = clip()
    if state_dict:
        clip_state = _extract_subdict(state_dict, "cond_stage_model.transformer.text_model.")
        clip_state = _remap_clip_keys(clip_state)
        clip_model.load_state_dict(clip_state, strict=False)
    clip_model.to(device)
    models["clip"] = clip_model

    encoder_model = vae_encoder()
    if state_dict:
        enc_state = _extract_subdict(state_dict, "first_stage_model.encoder.")
        enc_state = _remap_vae_keys(enc_state, prefix="encoder")
        encoder_model.load_state_dict(enc_state, strict=False)
    encoder_model.to(device)
    models["encoder"] = encoder_model

    decoder_model = vae_decoder()
    if state_dict:
        dec_state = _extract_subdict(state_dict, "first_stage_model.decoder.")
        dec_state = _remap_vae_keys(dec_state, prefix="decoder")
        decoder_model.load_state_dict(dec_state, strict=False)
    decoder_model.to(device)
    models["decoder"] = decoder_model

    diffusion_model = diffusion()
    if state_dict:
        unet_state = _extract_subdict(state_dict, "model.diffusion_model.")
        unet_state = _remap_unet_keys(unet_state)
        diffusion_model.load_state_dict(unet_state, strict=False)
    diffusion_model.to(device)
    models["diffusion"] = diffusion_model

    return models


def _extract_subdict(state_dict, prefix):
    extracted = {}
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix):]
            extracted[new_key] = value
    return extracted


def _remap_clip_keys(state_dict):
    key_mapping = {
        "embeddings.token_embedding.weight": "embedding.token_embedding.weight",
        "embeddings.position_embedding.weight": "embedding.position_embedding",
        "final_layer_norm.weight": "layernorm.weight",
        "final_layer_norm.bias": "layernorm.bias",
    }
    remapped = {}
    for key, value in state_dict.items():
        mapped = False
        for old_prefix, new_prefix in key_mapping.items():
            if key == old_prefix:
                remapped[new_prefix] = value
                mapped = True
                break
        if not mapped:
            new_key = key
            new_key = new_key.replace("encoder.layers.", "layers.")
            new_key = new_key.replace("self_attn.", "attention.")
            new_key = new_key.replace("layer_norm1.", "layernorm_1.")
            new_key = new_key.replace("layer_norm2.", "layernorm_2.")
            new_key = new_key.replace("mlp.fc1.", "linear_1.")
            new_key = new_key.replace("mlp.fc2.", "linear_2.")
            new_key = new_key.replace("attention.in_proj_weight", "attention.in_proj.weight")
            new_key = new_key.replace("attention.in_proj_bias", "attention.in_proj.bias")
            new_key = new_key.replace("attention.out_proj.", "attention.out_proj.")
            remapped[new_key] = value
    return remapped


def _remap_vae_keys(state_dict, prefix="encoder"):
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        new_key = new_key.replace("norm_out.", "groupnorm.")
        new_key = new_key.replace("conv_out.", "conv.")
        new_key = new_key.replace("mid.attn_1.", "attention.")
        new_key = new_key.replace("group_norm.", "groupnorm.")
        remapped[new_key] = value
    return remapped


def _remap_unet_keys(state_dict):
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        new_key = new_key.replace("input_blocks.", "encoders.")
        new_key = new_key.replace("output_blocks.", "decoders.")
        new_key = new_key.replace("middle_block.", "bottleneck.")
        new_key = new_key.replace("time_embed.", "time_embedding.")
        remapped[new_key] = value
    return remapped
