from omegaconf import OmegaConf
import torch
import os
from indextts.gpt.model import UnifiedVoice
import torch.nn.functional as F
from torch.distributions import constraints, multivariate_normal


def init_resized_embeddings_weights_with_mean(old_embedding_weight: torch.Tensor, old_num_tokens, added_num_tokens):
    # follow transformers/modeling_utils.py: _init_added_embeddings_weights_with_mean
    otype = old_embedding_weight.dtype
    reserved_tokens = old_embedding_weight.shape[0] - old_num_tokens
    text_embed_dim = old_embedding_weight.shape[-1]
    assert reserved_tokens >= 0, "The number of old tokens must be greater than or equal to the number of new tokens."
    if reserved_tokens > 0:
        reserved_embedding_weight = old_embedding_weight[old_num_tokens:, :]
        old_embedding_weight = old_embedding_weight[:old_num_tokens, :]
        new_embedding_weight = torch.cat(
            [
                old_embedding_weight,
                torch.zeros((added_num_tokens, text_embed_dim), dtype=otype, device=old_embedding_weight.device),
                reserved_embedding_weight,
            ],
            dim=0,
        )
    else:
        new_embedding_weight = torch.zeros(
            (old_num_tokens + added_num_tokens, text_embed_dim), dtype=otype, device=old_embedding_weight.device
        )
        new_embedding_weight[:old_num_tokens, :] = old_embedding_weight
    old_embed_weight_f32 = old_embedding_weight.to(torch.float32)
    mean_embed = torch.mean(old_embed_weight_f32, axis=0)
    old_centered_embed = old_embed_weight_f32 - mean_embed
    covariance = old_centered_embed.T @ old_centered_embed / old_num_tokens

    epsilon = 1e-9
    is_covariance_psd = constraints.positive_definite.check(epsilon * covariance).all()
    if is_covariance_psd:
        distribution = multivariate_normal.MultivariateNormal(mean_embed, covariance_matrix=epsilon * covariance)
        new_embedding_weight[old_num_tokens : old_num_tokens + added_num_tokens, :] = distribution.sample(
            sample_shape=(added_num_tokens,)
        ).to(otype)
    else:
        new_embedding_weight[old_num_tokens : old_num_tokens + added_num_tokens, :] = (
            mean_embed[None, :].repeat(added_num_tokens, 1).to(otype)
        )
    return new_embedding_weight


def init_added_text_head_bias_with_mean(old_head_bias: torch.Tensor, old_num_tokens, added_num_tokens):
    # follow transformers/modeling_utils.py: _init_added_text_head_bias_with_mean
    old_head_bias = old_head_bias.to(dtype=torch.float32)
    if old_head_bias.shape[0] > old_num_tokens:
        # if the bias has reserved tokens, we need to remove them
        reserved_token_bias = old_head_bias[old_num_tokens:]
        old_head_bias = old_head_bias[:old_num_tokens]
        new_head_bias = torch.zeros(
            (old_num_tokens + added_num_tokens + reserved_token_bias.shape[0]),
            dtype=old_head_bias.dtype,
            device=old_head_bias.device,
        )
        new_head_bias[:old_num_tokens] = old_head_bias
        new_head_bias[old_num_tokens + added_num_tokens :] = reserved_token_bias
    else:
        new_head_bias = torch.zeros(
            (old_num_tokens + added_num_tokens),
            dtype=old_head_bias.dtype,
            device=old_head_bias.device,
        )
        new_head_bias[:old_num_tokens] = old_head_bias
    bias_mean = torch.mean(old_head_bias, axis=0)
    bias_std = torch.std(old_head_bias, axis=0)
    added_bias = torch.zeros(added_num_tokens, dtype=old_head_bias.dtype, device=old_head_bias.device)
    added_bias.normal_(mean=bias_mean, std=1e-9 * bias_std)
    new_head_bias[old_num_tokens : old_num_tokens + added_num_tokens] = added_bias
    return new_head_bias


def resize_text_embedding_weights(state_dict: dict, old_number_text_tokens, added_num_tokens):
    old_text_embedding_weight = state_dict["text_embedding.weight"]
    new_text_embedding_weight = init_resized_embeddings_weights_with_mean(
        old_text_embedding_weight, old_number_text_tokens, added_num_tokens
    )

    # Resize the text head to match the new number of text tokens
    old_text_head_weight = state_dict["text_head.weight"]
    new_text_head_weight = init_resized_embeddings_weights_with_mean(
        old_text_head_weight, old_number_text_tokens, added_num_tokens
    )
    old_text_head_bias = state_dict.get("text_head.bias", None)
    new_state_dict = state_dict.copy()  # shallow copy
    new_state_dict["text_embedding.weight"] = new_text_embedding_weight
    new_state_dict["text_head.weight"] = new_text_head_weight
    if old_text_head_bias is not None:
        new_state_dict["text_head.bias"] = init_added_text_head_bias_with_mean(
            old_text_head_bias, old_number_text_tokens, added_num_tokens
        )
    return new_state_dict






if __name__ == "__main__":
    print("Resize text embeddings and text head.")
    cfg_path = "checkpoints/config.yaml"
    
    
    
    config = OmegaConf.load(cfg_path)
    pre_trained_gpt_path = "checkpoints/gpt.pth"
    pre_trained_gpt = torch.load(pre_trained_gpt_path, map_location="cpu", weights_only=True)
    
    added_num_tokens = 379
    number_text_tokens = config.gpt.number_text_tokens
    new_gpt_config = config.gpt.copy()
    new_gpt_config.number_text_tokens = number_text_tokens + added_num_tokens

    resized_text_state_dict = resize_text_embedding_weights(
        pre_trained_gpt["model"] if "model" in pre_trained_gpt else pre_trained_gpt,
        config.gpt.number_text_tokens,
        added_num_tokens,
    )

    # Save the resized model
    finetune_model_dir = "checkpoints"
    if not os.path.exists(finetune_model_dir):
        os.makedirs(finetune_model_dir)
    resized_model_path = os.path.join(finetune_model_dir, "gpt_resized.pth")
    torch.save(resized_text_state_dict, resized_model_path)
    new_config = config.copy()
    new_config.gpt_checkpoint = os.path.basename(resized_model_path)
    new_config.gpt = new_gpt_config
    new_config.dataset.bpe_model = "bpe_seperate.model"
    new_config_path = os.path.join(finetune_model_dir, "config_new.yaml")
    OmegaConf.save(new_config, new_config_path)
    print(f"Resized model saved to: {resized_model_path}")
    print(f"New configuration saved to: {new_config_path}")


