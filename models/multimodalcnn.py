# -*- coding: utf-8 -*-
"""
CAMS fusion (https://github.com/lisunshine1/CAMS) on embeddings from PRETRAINED models,
for comedy scene classification.

HOW TO READ THE TAGS IN THIS FILE
  [ADDED]        new code, not in the original CAMS repository
  [CHANGED]      exists in the original, but was modified
  [REMOVED]      was in the original, deleted here (explained where it used to be)
  [SAME AS CAMS] copied from the original without changes

SUMMARY OF CHANGES COMPARED WITH THE ORIGINAL models/multimodalcnn.py
  [REMOVED] CAMS feature extraction:
      * video: EfficientFace image backbone (class EfficientFaceTemporal, forward_features)
               + the visual 1D-conv stages (main and auxiliary)
      * audio: MFCC 1D-conv stages + BiLSTM (class AudioCNNPool, main and auxiliary)
    Reason: our audio (HuBERT) and video embeddings are already produced by pretrained
    models, one 768-d vector per scene.
  [ADDED] TokenProjection: turns each 768-d embedding into 8 tokens of 128 numbers, the
    input size the CAMS fusion layers expect.
  [SAME AS CAMS] all fusion modules (intermediate attention av1/va1, Transformer blocks
    av/va shared by the main and auxiliary branches, co-attention co_av, classifier),
    used in the same order as forward_own() in the original.
  [REMOVED] modules that the original created but never used (aa, vv, aa1, vv1, co_aa,
    co_vv) and about 3,000 lines of commented-out older code.

Tokens
  * one vector per scene, shape (B, 1, D) or (B, D): n_tokens > 0 projects it to
    n_tokens learned 128-d tokens. Attention then works across these tokens.
    (With a single token every softmax would be 1 and the attention would do nothing.)
  * a sequence (B, T, D), e.g. per-frame / per-time-step embeddings: n_tokens = 0
    projects every step to one 128-d token, as CAMS does with its time steps.
"""

import torch
import torch.nn as nn
# [SAME AS CAMS] the attention building blocks come unchanged from the original repository
from models.transformer_timm import AttentionBlock, Attention
from models.co_attention import CoAttention
# [REMOVED] from models.modulator import Modulator
# [REMOVED] from models.efficientface import LocalFeatureExtractor, InvertedResidual
#           (only needed by the EfficientFace image backbone, which is removed)


# [REMOVED] conv1d_block, conv1d_block_audio, class EfficientFaceTemporal, class AudioCNNPool,
#           init_feature_extractor, get_model.
#           These were the CAMS feature extractors (1D convs, BiLSTM, EfficientFace) and the
#           function that loaded the EfficientFace weights. Their job is now done by the
#           pretrained models that made our embeddings, plus TokenProjection below.


class TokenProjection(nn.Module):
    """[ADDED] Replaces CAMS feature extraction: pretrained embedding -> 128-d tokens (B, N, out_dim).

    Closest part of the paper: the 'fully connected layer' at the start of the
    auxiliary networks (Fig. 1, Sec. 3.4). Here it also feeds the main branch.
    """

    def __init__(self, in_dim, out_dim=128, n_tokens=8):
        super(TokenProjection, self).__init__()
        self.in_dim, self.out_dim, self.n_tokens = in_dim, out_dim, n_tokens
        if n_tokens > 0:   # one vector -> n_tokens tokens (our case: 768 -> 8 x 128)
            self.proj = nn.Linear(in_dim, n_tokens * out_dim)
        else:              # sequence -> one token per step (not used for one vector per scene)
            self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)    # keeps every token on a similar scale
        self.act = nn.ReLU(inplace=True)     # non-linearity, like the ReLU after each CAMS conv layer

    def forward(self, x):
        if x.dim() == 2:                       # (B, D) -> (B, 1, D)
            x = x.unsqueeze(1)
        assert x.shape[-1] == self.in_dim, 'expected embedding size {}, got {}'.format(self.in_dim, x.shape[-1])
        if self.n_tokens > 0:
            assert x.shape[1] == 1, ('n_tokens > 0 expects ONE vector per scene, got {} steps; '
                                     'use --n_tokens 0 for sequences'.format(x.shape[1]))
            # (B, 768) -> Linear -> (B, 1024) -> cut into 8 tokens -> (B, 8, 128)
            x = self.proj(x[:, 0]).view(x.shape[0], self.n_tokens, self.out_dim)
        else:
            x = self.proj(x)
        return self.act(self.norm(x))       # (B, N, out_dim)


class MultiModalCNN(nn.Module):
    # [CHANGED] constructor arguments:
    #   removed: pretr_ef (path of the EfficientFace weights; there is no image backbone any more)
    #   added:   in_dim_audio, in_dim_video (size of the pretrained embeddings, 768 for ours),
    #            n_tokens (tokens per embedding), e_dim (token size, 128 as in CAMS)
    #   default num_classes 8 -> 2 (comedy / non-comedy), num_heads 1 -> 4 (the paper uses 4)
    def __init__(self, num_classes=2, fusion='ia', seq_length=15, num_heads=4,
                 in_dim_audio=768, in_dim_video=768, n_tokens=8, e_dim=128):
        super(MultiModalCNN, self).__init__()
        assert fusion in ['ia', 'it', 'lt'], 'Unsupported fusion method: {}'.format(fusion)
        # [SAME AS CAMS] kept for compatibility; the original forward() also always used forward_own()
        self.fusion = fusion

        # [CHANGED] original: self.audio_model = AudioCNNPool(...)
        #                     self.visual_model = EfficientFaceTemporal(...)
        #                     init_feature_extractor(self.visual_model, pretr_ef)
        # [ADDED]   four projections instead. Separate main and auxiliary projections, because the
        #           original also had separate main and auxiliary feature extractors
        #           (conv1d_* and conv1d_*_aux layers).
        self.proj_audio = TokenProjection(in_dim_audio, e_dim, n_tokens)
        self.proj_visual = TokenProjection(in_dim_video, e_dim, n_tokens)
        self.proj_audio_aux = TokenProjection(in_dim_audio, e_dim, n_tokens)
        self.proj_visual_aux = TokenProjection(in_dim_video, e_dim, n_tokens)

        # ---- CAMS fusion modules
        # [SAME AS CAMS] Transformer blocks (paper: 'shared Transformer'). The same av / va are used
        #   twice: cross-modal in the main branch and self-attention in the auxiliary branches.
        self.av = AttentionBlock(in_dim_k=e_dim, in_dim_q=e_dim, out_dim=e_dim, num_heads=num_heads)
        self.va = AttentionBlock(in_dim_k=e_dim, in_dim_q=e_dim, out_dim=e_dim, num_heads=num_heads)
        # [CHANGED] intermediate attention (paper: 'multi-head attention'). The video side is now 128-d.
        #   In the original it was 64-d (input_dim_video // 2) only because the removed visual conv
        #   stage output 64 channels.
        self.av1 = Attention(in_dim_k=e_dim, in_dim_q=e_dim, out_dim=e_dim, num_heads=num_heads)
        self.va1 = Attention(in_dim_k=e_dim, in_dim_q=e_dim, out_dim=e_dim, num_heads=num_heads)
        # [SAME AS CAMS] co-attention (paper: 'cross-attention'), same sizes as the original
        self.co_av = CoAttention(input_dim=e_dim, hidden_dim=64)
        # [SAME AS CAMS] classifier on [audio_aux | co-attention | visual_aux] = 3 x 128 = 384 inputs
        self.classifier_1 = nn.Sequential(nn.Linear(e_dim * 3, num_classes))

        # [REMOVED] self.aa, self.vv, self.aa1, self.vv1, self.co_aa, self.co_vv:
        #   created in the original but never used in forward_own(), so they had no effect.

    def forward(self, x_audio, x_visual):
        """x_audio: (B, Da) / (B, 1, Da) / (B, T, Da); x_visual: (B, Dv) / (B, 1, Dv) / (B, F, Dv)."""
        # [CHANGED] the original forward() called forward_own(); its steps are now written here
        #   directly. [REMOVED] forward_feature_2, forward_feature_3, forward_transformer and the
        #   commented-out versions: they were not used.

        # ---- projection (replaces CAMS feature extraction)
        # [CHANGED] original: audio_model.forward_stage1 / visual_model.forward_features +
        #           forward_stage1 (+ the *_aux versions). Now: TokenProjection.
        a = self.proj_audio(x_audio)            # (B, Na, 128)
        v = self.proj_visual(x_visual)          # (B, Nv, 128)
        a_aux = self.proj_audio_aux(x_audio)    # (B, Na, 128)
        v_aux = self.proj_visual_aux(x_visual)  # (B, Nv, 128)

        # ---- 1. auxiliary branches: self-attention transformer + mean
        # [SAME AS CAMS] self.av / self.va applied to each modality on its own, then averaged over
        #   tokens. [REMOVED] the original first ran forward_stage2_*_aux (more convs + LSTM) here.
        audio_aux_pooled = self.av(a_aux, a_aux).mean(1)    # (B, 128)
        visual_aux_pooled = self.va(v_aux, v_aux).mean(1)   # (B, 128)

        # ---- 2. intermediate attention: attention maps used as token weights
        # [SAME AS CAMS] same computation as the original: only the attention map is used, averaged
        #   over heads and summed over queries, giving one weight per token of the other modality.
        _, h_av = self.av1(v, a)   # keys = video, queries = audio -> (B, heads, Na, Nv)
        _, h_va = self.va1(a, v)   # keys = audio, queries = video -> (B, heads, Nv, Na)
        h_av = h_av.mean(1).sum(-2)              # average heads, sum over queries -> (B, Nv)
        h_va = h_va.mean(1).sum(-2)              # (B, Na)
        # [CHANGED] layout only: the original multiplied (B, 1, T) weights with (B, C, T) features;
        #   our tokens are (B, N, C), so the weights become (B, N, 1). Same result.
        a = a * h_va.unsqueeze(-1)               # re-weight audio tokens
        v = v * h_av.unsqueeze(-1)               # re-weight video tokens

        # [REMOVED] audio_model.forward_stage2 / visual_model.forward_stage2 (LSTM + more convs)
        #   that the original ran between step 2 and step 3: part of CAMS feature extraction.

        # ---- 3. cross-modal transformer blocks
        # [SAME AS CAMS] same calls as the original
        h_av = self.av(v, a)       # audio queries attend to video -> (B, Na, 128)
        h_va = self.va(a, v)       # video queries attend to audio -> (B, Nv, 128)

        # ---- 4. co-attention + mean
        # [SAME AS CAMS]
        h_co_pool = self.co_av(h_va, h_av).mean(1)          # (B, 128)

        # ---- 5. fusion + classification
        # [SAME AS CAMS] same concatenation order and classifier as the original
        x = torch.cat((audio_aux_pooled, h_co_pool, visual_aux_pooled), dim=-1)   # (B, 384)
        return self.classifier_1(x)
