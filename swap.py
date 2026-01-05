import math
import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange

try:
    from timm.models.layers import DropPath
except ImportError:
    # Fallback if timm is not installed; drop_path kept as identity
    class DropPath(nn.Identity):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()

from MambaIC.models.VSS_module import SS2D

from .base import BB as basemodel
from src.layers import PConvRB, conv2x2_down, deconv2x2_up, DWConvRB, conv1x1, conv4x4_down, deconv4x4_up

class SSMBlock2D(nn.Module):
    """
    Lightweight 2D SSM residual block using MambaIC's SS2D.
    Keeps BHWC LayerNorm to match SS2D expectations and returns BCHW.
    """
    def __init__(self, dim, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, post_norm=True):
        super().__init__()
        self.post_norm = post_norm
        self.norm = nn.LayerNorm(dim)
        self.op = SS2D(
            d_model=dim,
            d_state=d_state,
            ssm_ratio=ssm_ratio,
            dt_rank="auto",
            act_layer=nn.SiLU,
            d_conv=d_conv,
            conv_bias=True,
            dropout=0.0,
            initialize="v0",
            forward_type="v2",
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        # x: B,C,H,W -> SS2D expects BHWC
        y = x.permute(0, 2, 3, 1)
        if self.post_norm:
            y = y + self.drop_path(self.norm(self.op(y)))
        else:
            y = y + self.drop_path(self.op(self.norm(y)))
        return y.permute(0, 3, 1, 2)

class BidirectionalProgressiveSSM(nn.Module):
    """
    Bidirectional Progressive SSM - mamba06の核心
    
    理論:
    - Forward SSM: h_t^(f) = Ā·h_{t-1}^(f) + B̄·x_t  (t: 0→T)
    - Backward SSM: h_t^(b) = Ā·h_{t+1}^(b) + B̄·x_t  (t: T→0)
    - Adaptive Fusion: out = α(x)·h^(f) + (1-α(x))·h^(b)
    
    期待性能: BD-rate -30~-35%
    """
    def __init__(self, dim, d_state=16, d_conv=3, drop_path=0.0):
        super().__init__()
        # Forward direction SSM
        self.forward_ssm = SSMBlock2D(dim=dim, d_state=d_state, ssm_ratio=1.5, d_conv=d_conv, drop_path=drop_path)
        
        # Backward direction SSM (with separate parameters)
        self.backward_ssm = SSMBlock2D(dim=dim, d_state=d_state, ssm_ratio=1.5, d_conv=d_conv, drop_path=drop_path)
        
        # Adaptive fusion weights based on content
        self.fusion_net = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, 2, kernel_size=1),
            nn.Softmax(dim=1)  # Normalize to sum=1
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Forward SSM processing (standard left-to-right, top-to-bottom)
        forward_out = self.forward_ssm(x)  # (B, C, H, W)
        
        # Backward SSM processing (reverse spatial order)
        # Flip both H and W dimensions for true backward scan
        x_reversed = torch.flip(x, dims=[2, 3])  # Reverse H and W
        backward_out = self.backward_ssm(x_reversed)
        backward_out = torch.flip(backward_out, dims=[2, 3])  # Restore order
        
        # Content-adaptive fusion
        fusion_input = torch.cat([forward_out, backward_out], dim=1)  # (B, 2C, H, W)
        fusion_weights = self.fusion_net(fusion_input)  # (B, 2, H, W)
        
        # Weighted combination: w_f * forward + w_b * backward
        w_f = fusion_weights[:, 0:1, :, :]  # (B, 1, H, W)
        w_b = fusion_weights[:, 1:2, :, :]  # (B, 1, H, W)
        
        bidirectional_out = w_f * forward_out + w_b * backward_out
        
        return bidirectional_out


class BidirectionalFusionCell(nn.Module):
    """
    双方向プログレッシブ融合セル
    現在のコンテキスト x_t と前のコンテキスト h_prev を双方向SSMで融合
    """
    def __init__(self, input_dim, hidden_dim, d_state=8, d_conv=3, drop_path=0.0, use_progressive=True):
        super().__init__()
        self.use_progressive = use_progressive
        
        # Input projection
        self.conv_in = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size=1)
        
        # Bidirectional SSM core
        self.bidirectional_ssm = BidirectionalProgressiveSSM(
            dim=hidden_dim, 
            d_state=d_state, 
            d_conv=d_conv, 
            drop_path=drop_path
        )
        
        # Output projection
        self.conv_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
        # Progressive context integration (from lower scales)
        if self.use_progressive:
            self.progressive_gate = nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                nn.Sigmoid()
            )

    def forward(self, x_t, h_prev, context_from_lower=None):
        # Concatenate current and previous context
        fused = torch.cat((x_t, h_prev), dim=1)
        fused = self.conv_in(fused)
        
        # Apply bidirectional SSM
        bidirectional_out = self.bidirectional_ssm(fused)
        out = self.conv_out(bidirectional_out)
        
        # Progressive fusion with lower scale context
        if self.use_progressive and context_from_lower is not None:
            gate = self.progressive_gate(torch.cat([out, context_from_lower], dim=1))
            out = out * gate + context_from_lower * (1 - gate)
        
        # Residual connection
        return h_prev + out


# Keep original SSMFusionCell for compatibility
class SSMFusionCell(nn.Module):
    """
    Enhanced SSM-based fusion cell with adaptive gating mechanism.
    Fuses current context x_t and previous context h_prev via:
    1x1 proj -> SS2D -> 1x1 proj -> Gated residual fusion
    """
    def __init__(self, input_dim, hidden_dim, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, use_gate=True):
        super().__init__()
        self.use_gate = use_gate
        
        self.conv_in = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size=1)
        self.ssm = SSMBlock2D(dim=hidden_dim, d_state=d_state, ssm_ratio=ssm_ratio, d_conv=d_conv, drop_path=drop_path, post_norm=True)
        self.conv_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
        # Adaptive gating mechanism for dynamic fusion
        if self.use_gate:
            self.gate = nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
                nn.Sigmoid()
            )

    def forward(self, x_t, h_prev):
        fused = torch.cat((x_t, h_prev), dim=1)
        fused = self.conv_in(fused)
        fused = self.ssm(fused)
        out = self.conv_out(fused)
        
        if self.use_gate:
            # Adaptive gating: dynamically weight SSM output vs. residual
            gate_weight = self.gate(torch.cat([out, h_prev], dim=1))
            return out * gate_weight + h_prev * (1 - gate_weight)
        else:
            return h_prev + out

class g_a(nn.Module):
    def __init__(self):
        super().__init__()
        
        mlp_ratio = 4
        partial_ratio = 4
        
        self.branch = nn.Sequential(
            conv4x4_down(3,96),
            PConvRB(96, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(96, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            conv2x2_down(96,192),
            PConvRB(192, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(192, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            conv2x2_down(192,384),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            conv2x2_down(384,320),
        )

    def forward(self, x):
        return self.branch(x)

class g_s(nn.Module):
    def __init__(self):
        super().__init__()
        
        mlp_ratio = 4
        partial_ratio = 4

        self.branch = nn.Sequential(
            deconv2x2_up(320,384),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(384, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            deconv2x2_up(384,192),
            PConvRB(192, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(192, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            deconv2x2_up(192,96),
            PConvRB(96, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(96, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            deconv4x4_up(96,3),
        )

    def forward(self, x):
        out = self.branch(x)
        return out

class h_a(nn.Module):
    def __init__(self):
        super().__init__()
        
        mlp_ratio = 4
        partial_ratio = 4

        self.branch = nn.Sequential(
            PConvRB(320, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            conv2x2_down(320,256),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            conv2x2_down(256,256),
        )

    def forward(self, x):
        out = self.branch(x)
        return out

class h_s(nn.Module):
    def __init__(self):
        super().__init__()
        
        mlp_ratio = 4
        partial_ratio = 4

        self.branch = nn.Sequential(
            deconv2x2_up(256,256),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            PConvRB(256, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
            deconv2x2_up(256,320*2),
            PConvRB(320*2, mlp_ratio = mlp_ratio, partial_ratio = partial_ratio),
        )

    def forward(self, x):
        out = self.branch(x)
        return out

class y_spatial_prior_s1_s2(nn.Module):
    def __init__(self, M):
        super().__init__()
        
        self.branch_1 = nn.Sequential(
            DWConvRB(M*3),
            DWConvRB(M*3),
        )
        self.ssm = SSMBlock2D(dim=M*3, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, post_norm=True)
        self.branch_2 = nn.Sequential(
            DWConvRB(M*3),
            conv1x1(3*M,2*M),
        )

    def forward(self, x, quant_step):
        trunk = self.branch_1(x)
        trunk = self.ssm(trunk)
        return self.branch_2(trunk*quant_step)

class y_spatial_prior_s3(nn.Module):
    def __init__(self, M):
        super().__init__()
        
        self.branch_1 = nn.Sequential(
            DWConvRB(M*3),
            DWConvRB(M*3),
            DWConvRB(M*3),
        )
        # Two-layer SSM for enhanced long-range modeling at high resolution
        self.ssm1 = SSMBlock2D(dim=M*3, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, post_norm=True)
        self.ssm2 = SSMBlock2D(dim=M*3, d_state=6, ssm_ratio=1.2, d_conv=3, drop_path=0.0, post_norm=True)
        self.branch_2 = nn.Sequential(
            DWConvRB(M*3),
            DWConvRB(M*3),
            conv1x1(3*M,2*M),
        )

    def forward(self, x, quant_step):
        trunk = self.branch_1(x)
        trunk = self.ssm1(trunk)  # First SSM layer
        trunk = self.ssm2(trunk)  # Second SSM layer for deeper context
        return self.branch_2(trunk*quant_step)
    
class CrossAttentionCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, window_size, kernel_size, num_heads=32):
        super(CrossAttentionCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        assert hidden_dim % num_heads == 0
        self.head_dim = hidden_dim // num_heads
        self.conv_q = nn.Conv2d(input_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_k = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)

        self.window_size = window_size

    def forward(self, x_t, h_prev):
        x_t_init = x_t
        x_t = rearrange(x_t, 'b c (w1 p1) (w2 p2)  -> (b w1 w2) c p1 p2', p1=self.window_size, p2=self.window_size)
        h_prev = rearrange(h_prev, 'b c (w1 p1) (w2 p2)  -> (b w1 w2) c p1 p2', p1=self.window_size, p2=self.window_size)
        batch_size, C, H, W = x_t.size()
        q = self.conv_q(x_t)
        k = self.conv_k(h_prev)
        v = self.conv_v(h_prev)

        q = q.view(batch_size, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)
        k = k.view(batch_size, self.num_heads, self.head_dim, H * W)
        v = v.view(batch_size, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)

        attn_scores = torch.matmul(q, k) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.permute(0, 1, 3, 2).contiguous().view(batch_size, self.hidden_dim, H, W)
        attn_output = rearrange(attn_output, '(b w1 w2) c p1 p2  -> b c (w1 p1) (w2 p2)', w1=x_t_init.shape[2]//self.window_size, w2=x_t_init.shape[3]//self.window_size)

        h_t = attn_output + self.conv_out(x_t_init)

        return h_t

class HPCM(basemodel):
    def __init__(self, M=320, N=256):
        super().__init__(N)
        
        self.g_a = g_a()
        self.g_s = g_s()

        self.h_a = h_a()
        self.h_s = h_s()

        self.y_spatial_prior_adaptor_list_s1 = nn.ModuleList(conv1x1(3*M,3*M) for _ in range(1))
        self.y_spatial_prior_adaptor_list_s2 = nn.ModuleList(conv1x1(3*M,3*M) for _ in range(3))
        self.y_spatial_prior_adaptor_list_s3 = nn.ModuleList(conv1x1(3*M,3*M) for _ in range(6))
        self.y_spatial_prior_s1_s2 = y_spatial_prior_s1_s2(M)
        self.y_spatial_prior_s3 = y_spatial_prior_s3(M)

        self.adaptive_params_list = [
            torch.nn.Parameter(torch.ones((1, M*3, 1, 1), device='cuda'), requires_grad=True) for _ in range(10)
        ]

        # mamba06: Bidirectional Progressive SSM-based fusion
        # s1: Low resolution (H/4 × W/4) - bidirectional global context with large state space
        self.attn_s1 = BidirectionalFusionCell(320*2, 320*2, d_state=16, d_conv=5, drop_path=0.1, use_progressive=False)
        # s2: Medium resolution (H/2 × W/2) - bidirectional with progressive context from s1
        self.attn_s2 = BidirectionalFusionCell(320*2, 320*2, d_state=12, d_conv=3, drop_path=0.05, use_progressive=True)
        # s3: High resolution (H × W) - bidirectional with progressive context from s1+s2
        self.attn_s3 = BidirectionalFusionCell(320*2, 320*2, d_state=8, d_conv=3, drop_path=0.0, use_progressive=True)
        
        self.context_net = nn.ModuleList(conv1x1(2*M,2*M) for _ in range(2))
    
    def forward(self, x, training=None):
        if training is None:
            training=self.training 
        
        y = self.g_a(x)
        z = self.h_a(y)
        
        if training:
            z_res = z - self.means_hyper
            z_hat = self.ste_round(z_res) + self.means_hyper
            z_likelihoods = self.entropy_estimation(self.add_noise(z_res), self.scales_hyper)
        else:
            z_res_hat = torch.round(z - self.means_hyper)
            z_hat = z_res_hat + self.means_hyper
            z_likelihoods = self.entropy_estimation(z_res_hat, self.scales_hyper)   

        params = self.h_s(z_hat)
        y_res, y_q, y_hat, scales_y = self.forward_hpcm(y, params, 
                                        self.y_spatial_prior_adaptor_list_s1, self.y_spatial_prior_s1_s2, 
                                        self.y_spatial_prior_adaptor_list_s2, self.y_spatial_prior_s1_s2, 
                                        self.y_spatial_prior_adaptor_list_s3, self.y_spatial_prior_s3, 
                                        self.adaptive_params_list, self.context_net, 
                                        )

        x_hat = self.g_s(y_hat)
        
        if training:
            y_likelihoods = self.entropy_estimation(self.add_noise(y_res), scales_y)
        else:
            y_res_hat = torch.round(y_res)
            y_likelihoods = self.entropy_estimation(y_res_hat, scales_y) 
        
        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }
    
    def forward_hpcm(self, y, common_params, 
                              y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1, 
                              y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2, 
                              y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3, 
                              adaptive_params_list, context_net, write=False):
        B, C, H, W = y.size()
        dtype = common_params.dtype
        device = common_params.device

        ############### 2-step scale-1 (s1) (4× downsample) coding
        # get y_s2 first
        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        y_s2 = self.get_s1_s2_with_mask(y, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        # get y_s1 from y_s2
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
        y_s1 = self.get_s1_s2_with_mask(y_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)

        # get scales_s1 and means_s1, same as getting s1 and s2
        scales_all, means_all = common_params.chunk(2,1)
        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        common_params_s1 = torch.cat((scales_s1, means_s1), dim=1)
        context_next = common_params_s1
        # mamba06: Store s1 context for progressive fusion
        s1_context = None

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        y_res_list_s1 = []
        y_q_list_s1 = []
        y_hat_list_s1 = []
        scale_list_s1 = []

        for i in range(2):
            if i == 0:
                y_res_0, y_q_0, y_hat_0, s_hat_0 = self.process_with_mask(y_s1, scales_s1, means_s1, mask_list[i])
                y_res_list_s1.append(y_res_0)
                y_q_list_s1.append(y_q_0)
                y_hat_list_s1.append(y_hat_0)
                scale_list_s1.append(s_hat_0)
            else:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list_s1), dim=0)
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s1(y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
                # mamba06: Bidirectional Progressive SSM without lower context (s1 is the lowest)
                context_next = self.attn_s1(context, context_next, context_from_lower=None)
                s1_context = context_next  # Store for s2
                scales, means = context.chunk(2, 1)
                y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(y_s1, scales, means, mask_list[i])
                y_res_list_s1.append(y_res_1)
                y_q_list_s1.append(y_q_1)
                y_hat_list_s1.append(y_hat_1)
                scale_list_s1.append(s_hat_1)
        
        y_res = torch.sum(torch.stack(y_res_list_s1), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s1), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s1), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s1), dim=0)

        if write:
            y_q_write_list_s1 = [self.combine_for_writing_s1(y_q_list_s1[i]) for i in range(len(y_q_list_s1))]
            scales_hat_write_list_s1 = [self.combine_for_writing_s1(scale_list_s1[i]) for i in range(len(scale_list_s1))]
        
        # up-scaling to s2
        y_res = self.recon_for_s2_s3(y_res, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)
        
        # mamba06: Upsample s1_context for s2 progressive fusion
        if s1_context is not None:
            s1_context_scales, s1_context_means = s1_context.chunk(2, 1)
            s1_context_scales = self.recon_for_s2_s3(s1_context_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
            s1_context_means = self.recon_for_s2_s3(s1_context_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
            s1_context_upsampled = torch.cat((s1_context_scales, s1_context_means), dim=1)
        else:
            s1_context_upsampled = None

        ############### 4-step scale-2 (s2) (2× downsample) coding

        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        common_params_s2 = torch.cat((scales_s2, means_s2), dim=1)
        context += common_params_s2
        context_next = context_net[0](context)
        
        # mamba06: Store s2 context for progressive fusion  
        s2_context = None
        
        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]
        y_res_list_s2 = [y_res]
        y_q_list_s2   = [y_q]
        y_hat_list_s2 = [y_hat]
        scale_list_s2 = [scales_hat]

        for i in range(3):
            y_hat_so_far = torch.sum(torch.stack(y_hat_list_s2), dim=0)
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params), adaptive_params_list[i + 1])
            # mamba06: Bidirectional Progressive SSM with s1 context
            context_next = self.attn_s2(context, context_next, context_from_lower=s1_context_upsampled)
            s2_context = context_next  # Store for s3
            scales, means = context.chunk(2, 1)
            y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(y_s2, scales, means, mask_list[i])
            y_res_list_s2.append(y_res_1)
            y_q_list_s2.append(y_q_1)
            y_hat_list_s2.append(y_hat_1)
            scale_list_s2.append(s_hat_1)
        
        y_res = torch.sum(torch.stack(y_res_list_s2), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s2), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s2), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s2), dim=0)

        if write:
            y_q_write_list_s2 = [self.combine_for_writing_s2(y_q_list_s2[i]) for i in range(1, len(y_q_list_s2))]
            scales_hat_write_list_s2 = [self.combine_for_writing_s2(scale_list_s2[i]) for i in range(1, len(scale_list_s2))]
       
        # up-scaling to s3
        y_res = self.recon_for_s2_s3(y_res, mask_list_s2, B, C, H, W, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_s2, B, C, H, W, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_s2, B, C, H, W, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_s2, B, C, H, W, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_s2, B, C, H, W, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_s2, B, C, H, W, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)
        
        # mamba06: Combine s1 + s2 contexts for s3 progressive fusion
        combined_lower_context = None
        if s1_context_upsampled is not None or s2_context is not None:
            # Upsample s2_context to s3 resolution
            if s2_context is not None:
                s2_context_scales, s2_context_means = s2_context.chunk(2, 1)
                s2_context_scales = self.recon_for_s2_s3(s2_context_scales, mask_list_s2, B, C, H, W, dtype, device)
                s2_context_means = self.recon_for_s2_s3(s2_context_means, mask_list_s2, B, C, H, W, dtype, device)
                s2_context_upsampled = torch.cat((s2_context_scales, s2_context_means), dim=1)
            else:
                s2_context_upsampled = None
            
            # Upsample s1_context to s3 resolution
            if s1_context_upsampled is not None:
                s1_context_scales, s1_context_means = s1_context_upsampled.chunk(2, 1)
                s1_context_scales = self.recon_for_s2_s3(s1_context_scales, mask_list_s2, B, C, H, W, dtype, device)
                s1_context_means = self.recon_for_s2_s3(s1_context_means, mask_list_s2, B, C, H, W, dtype, device)
                s1_to_s3 = torch.cat((s1_context_scales, s1_context_means), dim=1)
            else:
                s1_to_s3 = None
            
            # Combine lower scale contexts
            if s1_to_s3 is not None and s2_context_upsampled is not None:
                combined_lower_context = (s1_to_s3 + s2_context_upsampled) / 2.0
            elif s2_context_upsampled is not None:
                combined_lower_context = s2_context_upsampled
            elif s1_to_s3 is not None:
                combined_lower_context = s1_to_s3

        ############### 8-step scale-3 (s3) coding

        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        common_params_s3 = torch.cat((scales_s3, means_s3), dim=1)
        context += common_params_s3
        context_next = context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]
        y_res_list_s3 = [y_res]
        y_q_list_s3   = [y_q]
        y_hat_list_s3 = [y_hat]
        scale_list_s3 = [scales_hat]

        for i in range(6):
            y_hat_so_far = torch.sum(torch.stack(y_hat_list_s3), dim=0)
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params), adaptive_params_list[i + 4])
            # mamba06: Bidirectional Progressive SSM with combined s1+s2 context
            context_next = self.attn_s3(context, context_next, context_from_lower=combined_lower_context)
            scales, means = context.chunk(2, 1)
            y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(y, scales, means, mask_list[i])
            y_res_list_s3.append(y_res_1)
            y_q_list_s3.append(y_q_1)
            y_hat_list_s3.append(y_hat_1)
            scale_list_s3.append(s_hat_1)

        y_res = torch.sum(torch.stack(y_res_list_s3), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s3), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s3), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s3), dim=0)

        if write:
            y_q_write_list_s3 = [self.combine_for_writing_s3(y_q_list_s3[i]) for i in range(1, len(y_q_list_s3))]
            scales_hat_write_list_s3 = [self.combine_for_writing_s3(scale_list_s3[i]) for i in range(1, len(scale_list_s3))]

            return y_q_write_list_s1 + y_q_write_list_s2 + y_q_write_list_s3, scales_hat_write_list_s1 + scales_hat_write_list_s2 + scales_hat_write_list_s3

        return y_res, y_q, y_hat, scales_hat
    
    def compress(self, x):
        from src.entropy_models import ubransEncoder
        y = self.g_a(x)
        z = self.h_a(y)
        z_res_hat = torch.round(z - self.means_hyper)
        indexes_z = self.build_indexes_z(z_res_hat.size())
        
        encoder_z = ubransEncoder()
        self.compress_symbols(z_res_hat, indexes_z, self.quantized_cdf_z.cpu().numpy(), self.cdf_length_z.cpu().numpy(), self.offset_z.cpu().numpy(), encoder_z)
        z_string = encoder_z.flush()
        
        z_hat = z_res_hat + self.means_hyper

        params = self.h_s(z_hat)
        y_q_write_list, scales_hat_write_list = self.compress_hpcm(y, params, 
                                                self.y_spatial_prior_adaptor_list_s1, self.y_spatial_prior_s1_s2, 
                                                self.y_spatial_prior_adaptor_list_s2, self.y_spatial_prior_s1_s2, 
                                                self.y_spatial_prior_adaptor_list_s3, self.y_spatial_prior_s3, 
                                                self.adaptive_params_list, self.context_net
                                                )

        encoder_y = ubransEncoder()
        for i in range(len(y_q_write_list)):
            indexes_w = self.build_indexes_conditional(scales_hat_write_list[i])
            self.compress_symbols(y_q_write_list[i], indexes_w, self.quantized_cdf_y.cpu().numpy(), self.cdf_length_y.cpu().numpy(), self.offset_y.cpu().numpy(), encoder_y)
        y_string = encoder_y.flush()
        
        return {"strings": [y_string, z_string], "shape": z_res_hat.size()[2:]}
        
    def decompress(self, strings, shape):
        from src.entropy_models import ubransDecoder
        device = self.quantized_cdf_z.device
        output_size = (1, self.scales_hyper.size(1), *shape)
        indexes_z = self.build_indexes_z(output_size).to(device)
        
        decoder_z = ubransDecoder()
        decoder_z.set_stream(strings[1])
        z_res_hat = self.decompress_symbols(indexes_z, self.quantized_cdf_z.cpu().numpy(), self.cdf_length_z.cpu().numpy(), self.offset_z.cpu().numpy(), decoder_z)
        z_hat = z_res_hat+self.means_hyper
        
        params = self.h_s(z_hat)
        decoder_y = ubransDecoder()
        decoder_y.set_stream(strings[0])
        y_hat = self.decompress_hpcm(params, 
                                            self.y_spatial_prior_adaptor_list_s1, self.y_spatial_prior_s1_s2, 
                                            self.y_spatial_prior_adaptor_list_s2, self.y_spatial_prior_s1_s2, 
                                            self.y_spatial_prior_adaptor_list_s3, self.y_spatial_prior_s3, 
                                            self.adaptive_params_list, self.context_net, decoder_y
                                            )
    
        x_hat = self.g_s(y_hat).clamp_(0,1)
        
        return {"x_hat": x_hat}
    
    def compress_hpcm(self, y, common_params, 
                              y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1, 
                              y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2, 
                              y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3, 
                              adaptive_params_list, context_net
                              ):
        return self.forward_hpcm(y, common_params, 
                              y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1, 
                              y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2, 
                              y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3, 
                              adaptive_params_list, context_net, write=True
                              )

    def decompress_hpcm(self, common_params, 
                                y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1, 
                                y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2, 
                                y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3, 
                                adaptive_params_list, context_net, decoder_y
                                ):
        scales, means = common_params.chunk(2,1)
        dtype = means.dtype
        device = means.device
        B, C, H, W = means.size()

        ############### 2-step resolution-1 (s1) (4× downsample) coding
        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)

        # get scales_s1 and means_s1
        scales_all, means_all = common_params.chunk(2,1)
        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        common_params_s1 = torch.cat((scales_s1, means_s1), dim=1)
        context_next = common_params_s1

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        s1_context = None  # Store s1 context for s2 progressive fusion

        for i in range(2):
            if i == 0:
                scales_r = self.combine_for_writing_s1(scales_s1 * mask_list[i])
                indexes_r = self.build_indexes_conditional(scales_r)
                y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(), self.cdf_length_y.cpu().numpy(), self.offset_y.cpu().numpy(), decoder_y)
                y_hat_curr_step = (torch.cat([y_q_r for _ in range(2)], dim=1) + means_s1) * mask_list[i]
                y_hat_so_far = y_hat_curr_step
            else:
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s1(y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
                context_next = self.attn_s1(context, context_next, context_from_lower=None)
                s1_context = context_next  # Store for s2
                scales, means = context.chunk(2, 1)
                scales_r = self.combine_for_writing_s1(scales * mask_list[i])
                indexes_r = self.build_indexes_conditional(scales_r)
                y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(), self.cdf_length_y.cpu().numpy(), self.offset_y.cpu().numpy(), decoder_y)
                y_hat_curr_step = (torch.cat([y_q_r for _ in range(2)], dim=1) + means) * mask_list[i]
                y_hat_so_far = y_hat_so_far + y_hat_curr_step
        
        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)
        
        # mamba06: Upsample s1_context for s2 progressive fusion
        if s1_context is not None:
            s1_context_scales, s1_context_means = s1_context.chunk(2, 1)
            s1_context_scales = self.recon_for_s2_s3(s1_context_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
            s1_context_means = self.recon_for_s2_s3(s1_context_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
            s1_context_upsampled = torch.cat((s1_context_scales, s1_context_means), dim=1)
        else:
            s1_context_upsampled = None

        ############### 4-step resolution-2 (s2) (2× downsample) coding
        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        common_params_s2 = torch.cat((scales_s2, means_s2), dim=1)
        context += common_params_s2
        context_next = context_net[0](context)
        s2_context = None  # Store s2 context for s3 progressive fusion

        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]

        for i in range(3):
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params), adaptive_params_list[i + 1])
            # mamba06: Use upsampled s1_context from previous stage
            context_next = self.attn_s2(context, context_next, context_from_lower=s1_context_upsampled)
            s2_context = context_next  # Store for s3
            scales, means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s2(scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(), self.cdf_length_y.cpu().numpy(), self.offset_y.cpu().numpy(), decoder_y)
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(4)], dim=1) + means) * mask_list[i]
            y_hat_so_far = y_hat_so_far + y_hat_curr_step

        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_s2, B, C, H, W, dtype, device)

        context_next_scales, context_next_means = context_next.chunk(2, 1)
        context_next_scales = self.recon_for_s2_s3(context_next_scales, mask_list_s2, B, C, H, W, dtype, device)
        context_next_means = self.recon_for_s2_s3(context_next_means, mask_list_s2, B, C, H, W, dtype, device)
        context = torch.cat((context_next_scales, context_next_means), dim=1)
        
        # mamba06: Combine s1 + s2 contexts for s3 progressive fusion
        combined_lower_context = None
        if s1_context_upsampled is not None or s2_context is not None:
            # Upsample s2_context to s3 resolution
            if s2_context is not None:
                s2_context_scales, s2_context_means = s2_context.chunk(2, 1)
                s2_context_scales = self.recon_for_s2_s3(s2_context_scales, mask_list_s2, B, C, H, W, dtype, device)
                s2_context_means = self.recon_for_s2_s3(s2_context_means, mask_list_s2, B, C, H, W, dtype, device)
                s2_context_upsampled = torch.cat((s2_context_scales, s2_context_means), dim=1)
            else:
                s2_context_upsampled = None
            
            # Upsample s1_context to s3 resolution
            if s1_context_upsampled is not None:
                s1_context_scales, s1_context_means = s1_context_upsampled.chunk(2, 1)
                s1_context_scales = self.recon_for_s2_s3(s1_context_scales, mask_list_s2, B, C, H, W, dtype, device)
                s1_context_means = self.recon_for_s2_s3(s1_context_means, mask_list_s2, B, C, H, W, dtype, device)
                s1_to_s3 = torch.cat((s1_context_scales, s1_context_means), dim=1)
            else:
                s1_to_s3 = None
            
            # Combine lower scale contexts
            if s1_to_s3 is not None and s2_context_upsampled is not None:
                combined_lower_context = (s1_to_s3 + s2_context_upsampled) / 2.0
            elif s2_context_upsampled is not None:
                combined_lower_context = s2_context_upsampled
            elif s1_to_s3 is not None:
                combined_lower_context = s1_to_s3

        ############### 8-step resolution-3 (s3) coding
        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        common_params_s3 = torch.cat((scales_s3, means_s3), dim=1)
        context += common_params_s3
        context_next = context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]

        for i in range(6):
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params), adaptive_params_list[i + 4])
            # mamba06: Use combined lower context from s1+s2
            context_next = self.attn_s3(context, context_next, context_from_lower=combined_lower_context)
            scales, means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s3(scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, self.quantized_cdf_y.cpu().numpy(), self.cdf_length_y.cpu().numpy(), self.offset_y.cpu().numpy(), decoder_y)
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(8)], dim=1) + means) * mask_list[i]
            y_hat_so_far = y_hat_so_far + y_hat_curr_step
        
        y_hat = y_hat_so_far

        return y_hat
