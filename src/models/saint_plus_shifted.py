from __future__ import annotations

import torch

from src.models.saint_plus import SAINTPlus


class SAINTPlusShifted(SAINTPlus):
    def forward(self, skill, correct, time_bin, key_padding_mask=None):
        B, L = skill.shape
        device = skill.device
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        enc_in = self.skill_emb(skill) + self.pos_emb(pos)
        resp_ids = torch.full((B, L), 2, dtype=torch.long, device=device)
        resp_ids[:, 1:] = correct[:, :-1]
        time_ids = torch.zeros((B, L), dtype=torch.long, device=device)
        time_ids[:, 1:] = time_bin[:, :-1]
        dec_in = self.resp_emb(resp_ids) + self.time_emb(time_ids) + self.pos_emb(pos)
        causal = self._causal_mask(L, device)
        memory = self.encoder(enc_in, mask=causal, src_key_padding_mask=key_padding_mask)
        dec = self.decoder(dec_in, memory, tgt_mask=causal, memory_mask=causal,
                           tgt_key_padding_mask=key_padding_mask,
                           memory_key_padding_mask=key_padding_mask)
        return self.out(dec).squeeze(-1)
