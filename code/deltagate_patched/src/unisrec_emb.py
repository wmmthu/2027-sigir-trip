# -*- coding: utf-8 -*-
"""UniSRec 风格物品编码器（评审要求的内容类基线；我方重实现，非官方代码，无跨领域预训练）。
参考 Hou et al. KDD'22：文本表示经参数化白化(PW: (x-b)W)后由 G 个专家的 MoE 适配器融合，
transductive 变体再加 ID embedding：e_j = sum_k g_k(x_j) * (x_j - b_k) W_k + u_j。
只在切分点 T 之前的数据上从头训练（官方预训练权重用了完整时间线，会泄漏）。
"""
import torch
import torch.nn as nn


class UniSRecItemEmbedding(nn.Module):
    def __init__(self, id_emb: nn.Embedding, text: torch.Tensor, n_exp: int = 8, dropout: float = 0.2):
        super().__init__()
        self.id = id_emb
        D = id_emb.weight.shape[1]; d_in = text.shape[1]
        self.register_buffer('text', text.float(), persistent=False)
        self.bias = nn.Parameter(torch.zeros(n_exp, d_in))
        self.W = nn.Parameter(torch.randn(n_exp, d_in, D) * 0.02)
        self.gate = nn.Linear(d_in, n_exp, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        self.drop = nn.Dropout(dropout)

    def table(self):
        x = self.drop(self.text)                                         # [V+1, d_in]
        g = torch.softmax(self.gate(x), dim=-1)                          # [V+1, G]
        e = torch.einsum('vgd,gdk->vgk', x.unsqueeze(1) - self.bias.unsqueeze(0), self.W)  # [V+1, G, D]
        out = (g.unsqueeze(-1) * e).sum(1) + self.id.weight
        if getattr(self, 'cold_align', False) and getattr(self, 'calib_cold', None) is not None:  # PATCHX4: 与混合表示相同的冷物品范数校准
            cold = self.calib_cold.clone(); cold[0] = False
            warm = ~cold; warm[0] = False
            n = out.norm(dim=1, keepdim=True).clamp_min(1e-8)
            nw = n[warm]
            target = (nw.median() if getattr(self, 'cold_target', 'mean') == 'median' else nw.mean()).detach() * getattr(self, 'cold_scale', 1.0)
            out = torch.where(cold.unsqueeze(1), out / n * target, out)
        return torch.cat([torch.zeros_like(out[:1]), out[1:]], 0)

    @property
    def weight(self):
        return self.table()

    def forward(self, ids):
        return self.table()[ids]
