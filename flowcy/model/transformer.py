import torch 
import torch.nn as nn
import torch.nn.functional as F

from embedding import rotary_position_embedding

# Overview
# - Bidrectional attention transformer than attends to binder 
#   sequence and, if specified, multiple receptor sequences
#
# Weight Matrix
# - Query: (d_k, d_model)
# - Key: (d_k, d_model)
# - Value: (d_v, d_model)
#

#nn.ModuleList, attention mask, dropout 

class multi_head_attention(nn.Module):
    """
    bidrectional multi head attention with rotary positional embedding
    """
    def __init__(self, num_head:int, d_model:int):
        super().__init__()
        self.num_head = num_head
        self.num_tokens = input.shape[0]
        self.d_model = d_model 

        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.rope = rotary_position_embedding(self.query, self.key)


    def forward(self, input:torch.tensor, attention_mask) -> torch.tensor:
        B, T, _ = input.shape
        layer_norm = nn.LayerNorm(self.d_model)
        input_norm = layer_norm(input)

        q = self.query(input_norm).view(B, T, self.num_head, self.d_head).transpose(1, 2)
        k = self.key(input_norm).view(B, T, self.num_head, self.d_head).transpose(1, 2)
        v = self.value(input_norm).view(B, T, self.num_head, self.d_head).transpose(1, 2)

        q, k = self.rope.forward(q, k)

        multi_context_input = F.scaled_dot_product_attention(q, k, v,attn_mask=attention_mask, is_causal=False)


        # multi_context_input = torch.empty((self.num_head, self.num_tokens, self.d_model))
        # mapped_rope = torch.vmap(torch.vmap(self.rope.rotate(), in_dims=1), in_dims=1)
        # rotated_query = mapped_rope(self.query)
        # rotated_key = mapped_rope(self.key)

        # for i in range(self.num_head):
        #     multi_context_input[i] = F.scaled_dot_product_attention(rotated_query[i], rotated_key[i], self.value[i])

        return multi_context_input



class feed_forward(nn.Module):
    def __init__(self, d_model:int):
        super().__init__()
        self.d_ffn = 4 * d_model
        self.nn = nn.Sequential(nn.LayerNorm(d_model), 
                                nn.Linear(d_model, self.d_ffn), nn.GELU(),
                                nn.Linear(self.d_ffn, d_model))

    def forward(self, input:torch.tensor) -> torch.tensor:
        return self.nn(input)



class transformer_block(nn.Module):
    def __init__(self, d_model:int, num_head:int):
        super().__init__()
        self.d_model = d_model
        self.num_head = num_head

        self.multi_head_attention = multi_head_attention(input, num_head, d_model)
        self.ffn = feed_forward(d_model)


    def forward(self, input:torch.tensor, rope, attention_mask) -> torch.tensor:
       attended_input = self.multi_head_attention(input, rope_fn=rope, attn_mask=attention_mask) + input
       output = self.ffn.forward(attended_input) + attended_input
       return output



class transformer_stack(nn.Module):
    """
    input: (num_seq_per_batch/B, max_seq_len, d_model)
    output: (num_seq_per_batch/B, max_seq_len, d_model)
    """

    def __init__(self, num_layer:int, d_model:int, num_head:int):
        super().__init__()
        self.num_layer = num_layer
        self.d_model = d_model
        self.num_head = num_head

        # self.transformer_block = nn.Sequential(*(transformer_block(d_model, num_head) 
        #                                      for _ in range(num_layer)))

        self.layers = nn.ModuleList([transformer_block(d_model, num_head) for _ in range(num_layer)])
        self.final_norm = nn.nn.LayerNorm(d_model)

    def forward(self, input:torch.tensor, rope, attention_mask) -> torch.tensor:
        for layer in self.num_layer:
            x = layer(x, rope_fn=rope, attn_mask=attention_mask)
        return self.final_norm(x)
        
