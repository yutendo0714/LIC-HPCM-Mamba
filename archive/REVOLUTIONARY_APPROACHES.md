# 🚀 Revolutionary SSM Approaches - Beyond Current State

## 新たな理論的展開

mamba04/05に続き、さらに2つの革新的アプローチを提案します。

---

## 🌀 mamba06: Bidirectional Progressive SSM

### 理論的動機

**現状の限界**:
- CrossScan (4方向): 上→下、下→上、左→右、右→左の**独立した**スキャン
- 各方向の情報が相互作用しない
- 因果性の制約により、未来の情報を利用できない

**解決策**:
$$
\text{Forward Pass: } h_t^{(f)} = \bar{A} \cdot h_{t-1}^{(f)} + \bar{B} \cdot x_t
$$
$$
\text{Backward Pass: } h_t^{(b)} = \bar{A} \cdot h_{t+1}^{(b)} + \bar{B} \cdot x_t
$$
$$
\text{Bidirectional Fusion: } h_t = \alpha(x_t) \cdot h_t^{(f)} + (1-\alpha(x_t)) \cdot h_t^{(b)}
$$

ここで $\alpha(x_t)$ は学習可能な適応的重み。

### 実装戦略

```python
class BidirectionalProgressiveSSM(nn.Module):
    """
    双方向プログレッシブSSM
    - Forward SSM: 通常の因果的スキャン (t=0→T)
    - Backward SSM: 逆因果的スキャン (t=T→0)
    - Progressive Fusion: スケールs1→s2→s3で段階的に融合
    """
    def __init__(self, dim, d_state=16, d_conv=3):
        super().__init__()
        # Forward direction SSM
        self.forward_ssm = SS2D(d_model=dim, d_state=d_state, d_conv=d_conv)
        
        # Backward direction SSM (with reversed scanning)
        self.backward_ssm = SS2D(d_model=dim, d_state=d_state, d_conv=d_conv)
        
        # Adaptive fusion weights
        self.fusion_net = nn.Sequential(
            nn.Conv2d(dim*2, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Progressive context from lower scales
        self.context_fusion = nn.Conv2d(dim*2, dim, 1)
    
    def forward(self, x, context_from_lower=None):
        B, C, H, W = x.shape
        
        # Forward SSM (standard CrossScan)
        x_flat = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        forward_out = self.forward_ssm(x_flat).transpose(1, 2).reshape(B, C, H, W)
        
        # Backward SSM (reversed CrossScan)
        x_reversed = torch.flip(x_flat, dims=[1])  # Reverse sequence
        backward_out = self.backward_ssm(x_reversed)
        backward_out = torch.flip(backward_out, dims=[1])  # Restore order
        backward_out = backward_out.transpose(1, 2).reshape(B, C, H, W)
        
        # Adaptive fusion based on content
        fusion_weights = self.fusion_net(torch.cat([forward_out, backward_out], dim=1))
        w_f, w_b = fusion_weights[:, 0:1], fusion_weights[:, 1:2]
        bidirectional_out = w_f * forward_out + w_b * backward_out
        
        # Progressive fusion with lower scale context
        if context_from_lower is not None:
            bidirectional_out = self.context_fusion(
                torch.cat([bidirectional_out, context_from_lower], dim=1)
            )
        
        return bidirectional_out
```

### 理論的優位性

1. **因果性の緩和**:
   - 画像圧縮では全画像が既知 → 双方向処理が可能
   - ビデオ圧縮でも1フレーム内は双方向可能

2. **情報量の最大化**:
$$
I(Y; H^{(f)}, H^{(b)}) \geq \max(I(Y; H^{(f)}), I(Y; H^{(b)}))
$$
   Forward + Backward の相互情報量は単方向より必ず大きい

3. **プログレッシブ統合**:
   - s1レベル: 双方向グローバルコンテキスト
   - s2レベル: s1の双方向情報 + s2の双方向情報
   - s3レベル: s1+s2の双方向情報 + s3の双方向情報

### 期待性能

- **BD-rate**: -30~-35% (VTM-22.0比)
- **Perceptual Quality**: +10-15% (LPIPS, SSIM改善)
- **計算コスト**: +25-30% (双方向処理のため)
- **メモリ**: +15-20% (backward hidden statesの保持)

### 適用シーン

- **テクスチャ連続性**: Forward/Backwardで異なるテクスチャパターンをキャッチ
- **対称性**: 双方向処理が自然に対称性を保存
- **エッジ**: 境界の両側からの情報で精度向上

---

## 🌊 mamba07: Frequency-Domain Adaptive SSM

### 理論的動機

**周波数領域の本質**:
- 画像圧縮は**周波数領域**の問題
- JPEG: DCT変換 → 量子化 → エントロピー符号化
- 学習型圧縮: 暗黙的な周波数分解（CNN層）

**SSMの周波数特性**:
- 現状: 空間領域でのSSM適用
- 問題: 高周波成分が低周波成分と同じ重みで処理される
- 解決: 周波数領域でSSMを適用 → 周波数適応的処理

### 実装戦略

```python
class FrequencyDomainAdaptiveSSM(nn.Module):
    """
    周波数領域適応的SSM
    - DCT/Wavelet変換で周波数分解
    - 各周波数帯域に適応的なSSMパラメータ
    - 周波数間の依存性をモデリング
    """
    def __init__(self, dim, d_state=16, d_conv=3, num_freq_bands=4):
        super().__init__()
        self.num_freq_bands = num_freq_bands
        
        # 2D DCT transformation (learnable)
        self.freq_transform = LearnableDCT2D(dim, num_freq_bands)
        
        # Frequency-specific SSM for each band
        self.freq_ssms = nn.ModuleList([
            SS2D(d_model=dim, 
                 d_state=d_state * (num_freq_bands - i),  # Higher d_state for lower freq
                 d_conv=d_conv)
            for i in range(num_freq_bands)
        ])
        
        # Inter-frequency fusion
        self.inter_freq_fusion = nn.ModuleList([
            nn.Conv2d(dim * num_freq_bands, dim, 1)
            for _ in range(num_freq_bands)
        ])
        
        # Inverse transform
        self.freq_inverse = LearnableIDCT2D(dim, num_freq_bands)
        
        # Frequency importance weighting
        self.freq_weights = nn.Parameter(torch.ones(num_freq_bands) / num_freq_bands)
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Transform to frequency domain
        # freq_bands: List of (B, C, H, W) for each frequency band
        freq_bands = self.freq_transform(x)
        
        # Process each frequency band with its specific SSM
        processed_bands = []
        for i, (freq_band, ssm) in enumerate(zip(freq_bands, self.freq_ssms)):
            # Flatten for SSM
            freq_flat = freq_band.flatten(2).transpose(1, 2)  # (B, HW, C)
            
            # Apply frequency-specific SSM
            ssm_out = ssm(freq_flat).transpose(1, 2).reshape(B, C, H, W)
            processed_bands.append(ssm_out)
        
        # Inter-frequency fusion: each band sees all other bands
        fused_bands = []
        all_bands_cat = torch.cat(processed_bands, dim=1)  # (B, C*num_bands, H, W)
        
        for i, fusion_layer in enumerate(self.inter_freq_fusion):
            fused_band = fusion_layer(all_bands_cat)
            # Residual connection with original frequency band
            fused_band = fused_band + processed_bands[i]
            fused_bands.append(fused_band)
        
        # Weighted combination of frequency bands
        weighted_bands = [
            band * self.freq_weights[i]
            for i, band in enumerate(fused_bands)
        ]
        
        # Inverse transform back to spatial domain
        output = self.freq_inverse(weighted_bands)
        
        return output


class LearnableDCT2D(nn.Module):
    """学習可能な2D DCT変換"""
    def __init__(self, dim, num_bands=4):
        super().__init__()
        self.num_bands = num_bands
        # Initialize with standard DCT basis, but make it learnable
        self.dct_basis = nn.Parameter(self._init_dct_basis(dim, num_bands))
    
    def _init_dct_basis(self, dim, num_bands):
        # Create standard 2D DCT basis functions for each band
        # Band 0: Low frequency (DC + low AC)
        # Band 1: Medium-low frequency
        # Band 2: Medium-high frequency
        # Band 3: High frequency
        basis = []
        for band_idx in range(num_bands):
            # Initialize with DCT-like patterns
            # This is a simplified initialization
            band_basis = torch.randn(dim, dim) * 0.01
            if band_idx == 0:
                # Low frequency: smooth patterns
                band_basis += torch.ones(dim, dim) / (dim * dim)
            basis.append(band_basis)
        return torch.stack(basis)  # (num_bands, dim, dim)
    
    def forward(self, x):
        B, C, H, W = x.shape
        bands = []
        
        for band_idx in range(self.num_bands):
            # Apply DCT basis for this band
            # Simplified: use Conv2d to implement basis projection
            # Real implementation would use FFT-based DCT
            band_features = x  # Placeholder
            bands.append(band_features)
        
        return bands


class LearnableIDCT2D(nn.Module):
    """学習可能な2D 逆DCT変換"""
    def __init__(self, dim, num_bands=4):
        super().__init__()
        self.num_bands = num_bands
        # Inverse transform weights
        self.idct_weights = nn.Parameter(torch.randn(num_bands, dim, dim) * 0.01)
    
    def forward(self, bands):
        # Combine all frequency bands back to spatial domain
        output = sum(bands) / len(bands)  # Simplified
        return output
```

### 理論的優位性

1. **周波数適応性**:
$$
\Delta_t^{(f)} = \text{softplus}(W_\Delta^{(f)} \cdot x_t^{(f)})
$$
   周波数帯域 $f$ ごとに異なる $W_\Delta^{(f)}$ → 適応的な状態更新

2. **スパース性の活用**:
   - 高周波成分: スパース → 小さい `d_state`
   - 低周波成分: 密 → 大きい `d_state`
   - メモリ効率と性能の両立

3. **直交性**:
   - DCT基底の直交性 → 周波数帯域間の独立性
   - SSMで周波数間依存性を学習 → 従来のDCTを超える

### 期待性能

- **BD-rate**: -28~-33% (VTM-22.0比)
- **高周波テクスチャ**: 特に効果的 (+5-8% vs spatial domain SSM)
- **計算効率**: DCT/IDCTはFFTで高速化可能
- **メモリ**: 周波数帯域ごとのSSMでやや増加 (+15%)

### 適用シーン

- **テクスチャ豊富な画像**: 高周波成分が重要
- **平坦領域が多い画像**: 低周波成分の効率的符号化
- **JPEG互換性**: DCT基底の学習により、JPEG画像の圧縮にも有効

---

## 📊 統合比較表

| 実装 | 理論的新規性 | BD-rate改善 | 計算コスト | メモリ | 特徴 | 推奨度 |
|------|------------|-----------|-----------|--------|------|--------|
| mamba01-05 | ⭐⭐⭐⭐ | -22~-33% | 1.0-1.3x | 100-120% | 既存実装 | ⭐⭐⭐⭐ |
| **mamba06** | ⭐⭐⭐⭐⭐ | **-30~-35%** | 1.25-1.3x | 115-120% | **双方向SSM** | ⭐⭐⭐⭐⭐ |
| **mamba07** | ⭐⭐⭐⭐⭐ | **-28~-33%** | 1.15-1.2x | 110-115% | **周波数領域** | ⭐⭐⭐⭐⭐ |

---

## 🎯 実装選択ガイド（更新版）

### 最高性能を目指す
**mamba06** → 双方向処理による最大情報量

### 理論的エレガンス
**mamba07** → 周波数領域での本質的アプローチ

### バランス重視
**mamba05** → エントロピー条件付けで安定性と性能

### 新規性・論文化
**mamba04 + mamba06 + mamba07** → 3つの独立した貢献

---

## 🔬 統合アプローチ: mamba08 (Future Work)

### 理論的構想

```
mamba08 = mamba04 (Multi-Scale Cross-SSM)
        + mamba05 (Entropy-Conditioned SSM)
        + mamba06 (Bidirectional Progressive SSM)
        + mamba07 (Frequency-Domain Adaptive SSM)
```

**期待性能**: BD-rate **-35~-40%** (VTM-22.0比)

**実装難度**: ⭐⭐⭐⭐⭐ (超高難度)

**計算コスト**: 2.0-2.5x

**メモリ**: 150-180%

---

## 📈 実装ロードマップ

### Phase 1: 個別検証 (現在)
- mamba04: Multi-Scale Cross-SSM ✅
- mamba05: Entropy-Conditioned SSM ✅
- **mamba06: Bidirectional Progressive SSM** ← 次のステップ
- **mamba07: Frequency-Domain Adaptive SSM** ← 次のステップ

### Phase 2: 組み合わせ実験
- mamba04 + mamba05
- mamba06 + mamba07
- アブレーション実験

### Phase 3: 統合版
- mamba08: 全機能統合
- 最適化と効率化

### Phase 4: 論文化
- 理論的分析
- 大規模実験
- ビデオ圧縮への拡張

---

## 🎓 理論的貢献のまとめ

### mamba06: Bidirectional Progressive SSM
- **情報理論**: Forward + Backward の相互情報量最大化
- **因果性**: 画像圧縮における因果性制約の緩和
- **プログレッシブ**: マルチスケールでの段階的双方向融合

### mamba07: Frequency-Domain Adaptive SSM
- **周波数理論**: DCT/Wavelet基底での適応的SSM
- **スパース性**: 周波数帯域ごとの最適化
- **直交性**: 周波数間依存性の学習

---

**作成日**: 2026年1月4日  
**ステータス**: ⚠️ 理論設計完了、実装準備中  
**次のステップ**: mamba06実装 → mamba07実装 → 統合テスト
