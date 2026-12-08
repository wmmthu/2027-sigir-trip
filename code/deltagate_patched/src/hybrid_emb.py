# -*- coding: utf-8 -*-
"""ID + 文本 混合 item 表示（用户 2026-11-19 提议：给 T 后新物品泛化能力）。
e_j = mask_j * ID_j + W·text_j ；cold 物品(训练集中从未出现) 的 ID 部分恒为 0，只靠文本。
训练 backbone 时对 ID 部分做逐物品 dropout(p)，迫使文本通路单独有意义；插件阶段(参数冻结)不做 dropout。
接口与 nn.Embedding 一致：module(ids) 与 module.weight（无 dropout 的完整表）。
"""
import torch
import torch.nn as nn


class HybridItemEmbedding(nn.Module):
    def __init__(self, id_emb: nn.Embedding, text: torch.Tensor, cold: torch.Tensor, id_dropout: float = 0.0):
        super().__init__()
        self.id = id_emb
        D = id_emb.weight.shape[1]
        self.proj = nn.Linear(text.shape[1], D, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)
        self.register_buffer('text', text.float(), persistent=False)
        self.register_buffer('keep', (~cold).float().unsqueeze(1), persistent=False)  # [V+1,1]
        self.id_dropout = id_dropout
        self.cold_align = False  # 用户 2026-11-19: 新(冷)物品向量范数对齐到老物品平均范数
        self.cold_target = 'mean'  # 校准目标: 暖物品范数的 mean / median（评审要求的变体）
        self.cold_scale = 1.0      # 目标范数再乘的倍数（在 val 半边选，评审要求的变体）

    def _raw_table(self, dropout: bool = False):
        idw = self.id.weight * self.keep
        if dropout and self.id_dropout > 0:
            m = torch.bernoulli(torch.full((idw.shape[0], 1), 1 - self.id_dropout, device=idw.device))
            idw = idw * m
        return self._combine(idw)

    def _combine(self, idw):
        return idw + self.proj(self.text)

    def table(self, dropout: bool = False):
        out = self._raw_table(dropout)
        if self.cold_align:
            cold = self._calib_cold(); warm = ~cold; warm[0] = False
            n = out.norm(dim=1, keepdim=True).clamp_min(1e-8)
            nw = n[warm]
            target = (nw.median() if self.cold_target == 'median' else nw.mean()).detach() * self.cold_scale
            out = torch.where(cold.unsqueeze(1), out / n * target, out)
        return torch.cat([torch.zeros_like(out[:1]), out[1:]], 0)  # 第 0 行 padding

    def _calib_cold(self):  # PATCHX4: 未设置 calib_cold 时与原行为一致（cold = ID 掩码为 0）
        cc = getattr(self, 'calib_cold', None)
        cold = (cc.clone() if cc is not None else (self.keep[:, 0] == 0).clone())
        cold[0] = False
        return cold

    @torch.no_grad()
    def norm_stats(self):
        out = self._raw_table()
        cold = self._calib_cold(); warm = ~cold; warm[0] = False
        n = out.norm(dim=1)
        return n[warm].mean().item(), (n[cold].mean().item() if cold.any() else float('nan'))

    @property
    def weight(self):
        return self.table(dropout=False)

    def forward(self, ids):
        drop = self.training and self.proj.weight.requires_grad
        return self.table(dropout=drop)[ids]


class DropoutNetItemEmbedding(HybridItemEmbedding):
    """PATCHX2：DropoutNet 风格（Volkovs et al. NeurIPS'17）物品编码器，阶段 X-2。
    f(j) = W2·tanh(W1·[m_j ⊙ keep_j ⊙ drop_j ; t_j] + b1) + b2；训练时对 ID 输入逐物品 dropout（默认 0.5）。
    冷物品 ID 输入恒为 0；校准与混合表示相同。"""
    def __init__(self, id_emb, text, cold, id_dropout: float = 0.5, hidden: int = 256):
        super().__init__(id_emb, text, cold, id_dropout)
        D = id_emb.weight.shape[1]
        self.mlp = nn.Sequential(nn.Linear(D + text.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, D))

    def _combine(self, idw):
        return self.mlp(torch.cat([idw, self.text], 1))
