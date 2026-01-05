# SSM統合改善実装サマリー

本ドキュメントでは、理論分析に基づいて実装した各バリエーションの改善内容を詳述します。

## 改善の理論的根拠

### 情報理論的観点
- **Entropy Prior強化**: $H(y_i | \text{context}) = -\mathbb{E}[\log p(y_i | \sigma_i, \mu_i)]$ の最小化
- **長距離依存性**: SSMの状態 $h_t = \bar{A}h_{t-1} + \bar{B}x_t$ による広域コンテキスト獲得
- **計算効率**: Window Attentionの $O(W^2 \times N_{\text{win}})$ → SSMの $O(HW)$ 線形化

### Scale別最適化原理
- **s1 (H/4 × W/4)**: 低周波成分の広域依存性 → 大きな `d_state`, `d_conv`
- **s2 (H/2 × W/2)**: グローバル-ローカルのバランス → 中間パラメータ
- **s3 (H × W)**: 高周波テクスチャの局所依存性 → 小さめのパラメータ

---

## 🎯 mamba03_13 (現行推奨版) の改善

### **Phase A: Scale別パラメータ最適化**

#### 変更点
```python
# 改善前: 全スケール同一
self.attn_s1 = SSMFusionCell(640, 640, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0)
self.attn_s2 = SSMFusionCell(640, 640, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0)
self.attn_s3 = SSMFusionCell(640, 640, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0)

# 改善後: スケール別最適化
self.attn_s1 = SSMFusionCell(640, 640, d_state=16, ssm_ratio=2.0, d_conv=5, drop_path=0.1, use_gate=True)  # 低解像度
self.attn_s2 = SSMFusionCell(640, 640, d_state=12, ssm_ratio=1.8, d_conv=3, drop_path=0.05, use_gate=True)  # 中解像度
self.attn_s3 = SSMFusionCell(640, 640, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, use_gate=True)  # 高解像度
```

**期待効果**:
- s1での広域コンテキスト捕捉力向上 (+3-5% BD-rate改善)
- s3での計算効率維持
- DropPathによる過学習抑制

---

### **Phase B: Entropy Priorの2層SSM化**

#### 変更点
```python
# 改善前: 単層SSM
class y_spatial_prior_s3(nn.Module):
    def __init__(self, M):
        self.ssm = SSMBlock2D(dim=M*3, d_state=8, ssm_ratio=1.5, d_conv=3)
    
    def forward(self, x, quant_step):
        trunk = self.branch_1(x)
        trunk = self.ssm(trunk)
        return self.branch_2(trunk*quant_step)

# 改善後: 2層SSM (MambaIC準拠)
class y_spatial_prior_s3(nn.Module):
    def __init__(self, M):
        self.ssm1 = SSMBlock2D(dim=M*3, d_state=8, ssm_ratio=1.5, d_conv=3)
        self.ssm2 = SSMBlock2D(dim=M*3, d_state=6, ssm_ratio=1.2, d_conv=3)  # 追加
    
    def forward(self, x, quant_step):
        trunk = self.branch_1(x)
        trunk = self.ssm1(trunk)
        trunk = self.ssm2(trunk)  # 深い長距離コンテキスト
        return self.branch_2(trunk*quant_step)
```

**理論的根拠**:
- MambaICでは `context_vss_*` で2層VSSBlockを使用
- 2層目で状態空間を再帰的に洗練 → $\sigma_i, \mu_i$ の精度向上
- s3のみ実装（高解像度で効果最大、計算コスト抑制）

**期待効果**:
- Entropy推定精度向上 (+2-3% BD-rate改善)
- s3での長距離統計依存性モデリング強化

---

### **Phase C: 適応的Gating機構**

#### 変更点
```python
class SSMFusionCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, use_gate=True):
        super().__init__()
        self.use_gate = use_gate
        
        self.conv_in = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size=1)
        self.ssm = SSMBlock2D(dim=hidden_dim, d_state=d_state, ssm_ratio=ssm_ratio, d_conv=d_conv, drop_path=drop_path, post_norm=True)
        self.conv_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
        # 適応的ゲート機構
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
            # 動的重み付け: SSM出力 vs. 残差
            gate_weight = self.gate(torch.cat([out, h_prev], dim=1))
            return out * gate_weight + h_prev * (1 - gate_weight)
        else:
            return h_prev + out
```

**理論的根拠**:
- Gating: $y = \alpha \cdot f_{\text{SSM}}(x) + (1-\alpha) \cdot h_{\text{prev}}$
- 画像内容に応じてSSM出力と残差のバランスを適応的に調整
- SENet/ECANetの成功事例を参考

**期待効果**:
- コンテキスト融合の適応性向上
- テクスチャ領域でSSM強調、平坦領域で残差優先
- 学習安定性向上

---

## 📊 mamba01 (エントリー版) の改善

### **Entropy Priorの強化**

#### 変更点
1. **s1/s2用の最適化**:
   ```python
   # 改善後
   self.ssm = SSMBlock2D(dim=M*3, d_state=12, ssm_ratio=1.8, d_conv=3)  # 状態空間拡大
   ```

2. **s3の2層化**:
   ```python
   # 改善後
   self.ssm1 = SSMBlock2D(dim=M*3, d_state=8, ssm_ratio=1.5, d_conv=3)
   self.ssm2 = SSMBlock2D(dim=M*3, d_state=6, ssm_ratio=1.2, d_conv=3)
   ```

**期待効果**:
- 低リスクで +3-6% BD-rate改善
- PCF (Window Attention) は元のまま維持 → 安定性高い

---

## 🔧 mamba02 (ハイブリッド版) の改善

### **KV前処理SSMの最適化**

#### 変更点
1. **Entropy Priorの改善** (mamba01と同様)

2. **Scale別context_ssm最適化**:
   ```python
   # 改善後
   self.context_ssm_s1 = SSMBlock2D(dim=2*M, d_state=16, ssm_ratio=2.0, d_conv=5, drop_path=0.05)
   self.context_ssm_s2 = SSMBlock2D(dim=2*M, d_state=12, ssm_ratio=1.8, d_conv=3, drop_path=0.03)
   self.context_ssm_s3 = SSMBlock2D(dim=2*M, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0)
   ```

**理論評価**:
- ✅ Window AttentionとSSMの協調動作
- ⚠️ 2段階処理による計算コスト (mamba03_13より重い)
- ⚠️ パラメータ冗長性 (context_ssm + attn_s* の両方)

**推奨シーン**:
- 既存モデルからの段階的移行
- Window Attentionの局所精度を絶対に失いたくない場合

---

## ⚡ mamba03_123 (実験版) の効率化

### **冗長性削減と統合設計**

#### 変更点
1. **統合SSMFusionCell**:
   ```python
   class SSMFusionCell(nn.Module):
       def __init__(self, input_dim, hidden_dim, d_state=8, ssm_ratio=1.5, d_conv=3, drop_path=0.0, 
                    use_preprocess=False, preprocess_d_state=None, use_gate=True):
           # 前処理SSMをオプション化して内包
           if self.use_preprocess:
               self.preprocess_ssm = SSMBlock2D(
                   dim=hidden_dim, 
                   d_state=preprocess_d_state or d_state, 
                   ssm_ratio=ssm_ratio * 0.8,  # より軽量
                   d_conv=d_conv, 
                   drop_path=drop_path * 0.5
               )
   ```

2. **Scale別適用戦略**:
   ```python
   # s1: 前処理有効 (低解像度で広域コンテキスト重要)
   self.attn_s1 = SSMFusionCell(640, 640, d_state=16, ssm_ratio=2.0, d_conv=5, 
                                use_preprocess=True, preprocess_d_state=12, use_gate=True)
   
   # s2: 前処理有効 (バランス型)
   self.attn_s2 = SSMFusionCell(640, 640, d_state=12, ssm_ratio=1.8, d_conv=3, 
                                use_preprocess=True, preprocess_d_state=10, use_gate=True)
   
   # s3: 前処理無効 (高解像度で効率重視)
   self.attn_s3 = SSMFusionCell(640, 640, d_state=8, ssm_ratio=1.5, d_conv=3, 
                                use_preprocess=False, use_gate=True)
   ```

3. **旧context_ssmモジュール削除**:
   - 独立した `self.context_ssm_s*` を削除
   - forward内の `context_next = self.context_ssm_s*(context_next)` 呼び出しを削除
   - SSMFusionCell内で統合処理

**改善効果**:
- ✅ パラメータ削減: ~15-20% (冗長モジュール削除)
- ✅ メモリ効率: 中間状態の重複保持を回避
- ✅ 推論速度: s3での前処理スキップで高速化
- ✅ コードシンプル化: 単一モジュールで完結

**理論的妥当性**:
- s1/s2: 低解像度で前処理SSMが有効 (広域依存性が強い)
- s3: 高解像度で前処理は過剰 (局所依存性が支配的)
- Occamの剃刀: 同等性能なら単純な方が優れる

---

## 📈 期待される性能改善

### BD-rate削減予測 (Kodak基準)

| 実装 | 元実装 | 改善後 | 改善量 |
|------|-------|-------|-------|
| **mamba01** | -19.19% | **-22~-24%** | +3~5% |
| **mamba02** | -20~-21% | **-23~-25%** | +3~4% |
| **mamba03_13** | -21~-22% | **-25~-28%** | +4~6% |
| **mamba03_123** | -22~-23% | **-24~-26%** | +2~3% (効率化重視) |

### 推論速度改善予測

| 実装 | 相対速度 | メモリ使用量 |
|------|---------|------------|
| **mamba01** | 100% (baseline) | 100% |
| **mamba02** | 85-90% | 115-120% |
| **mamba03_13** | 130-150% | 95-100% |
| **mamba03_123** (改善後) | 110-120% | 100-105% |

---

## 🎓 実装時の注意点

### 1. 学習設定
```python
# 推奨学習率スケジュール
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[300, 450], gamma=0.5)

# DropPath有効時は warmup推奨
warmup_epochs = 10
```

### 2. 混合精度学習
```python
# SSMBlock2Dは内部でfp32演算を使用
# AMP使用時は注意
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    output = model(input)
```

### 3. メモリ管理
```python
# 2層SSM使用時はgradient checkpointing推奨 (s3で大きな画像の場合)
if use_checkpoint:
    trunk = checkpoint.checkpoint(self.ssm1, trunk)
    trunk = checkpoint.checkpoint(self.ssm2, trunk)
```

### 4. アブレーション実験順序
```
1. mamba01改善版でベースライン確立
2. mamba03_13改善版で効率と性能のバランス確認
3. 必要に応じてmamba02/mamba03_123を実験
```

---

## 🔬 理論的背景の詳細

### Selective State Space Modelsの数学的定義

$$
\begin{align}
h_t &= \bar{A}h_{t-1} + \bar{B}x_t \\
y_t &= Ch_t + Dx_t \\
\text{where} \quad \bar{A} &= \exp(\Delta_t A), \quad \bar{B} = \Delta_t B \\
\Delta_t &= \text{softplus}(\text{Linear}(x_t))
\end{align}
$$

### 2D拡張 (CrossScan/CrossMerge)
4方向スキャン: $\{↗, ↙, ↘, ↖\}$ を並列実行して merge

### Gating機構の情報理論的解釈
$$
\alpha_t = \sigma(W_g[f_{\text{SSM}}(x_t) \| h_{t-1}]) \\
y_t = \alpha_t \odot f_{\text{SSM}}(x_t) + (1-\alpha_t) \odot h_{t-1}
$$
- $\alpha_t$: コンテンツ適応的重み
- 情報ボトルネックの動的調整

---

## 📝 まとめ

### 推奨実装順序
1. **mamba03_13** (Phase A→B→C) を優先実装
   - 最もバランスが良く、理論的に健全
   - 段階的改善で効果を検証可能

2. **mamba01** でベースライン確認
   - 低リスク実装
   - Entropy Priorの効果を単独評価

3. **mamba02/mamba03_123** は比較実験用
   - mamba02: Window Attention維持の価値検証
   - mamba03_123: 理論上限の探索

### 次のステップ
```bash
# 改善版で学習実行
cd /workspace/LIC-HPCM-Mamba
python train.py --model archive/mamba03_13/HPCM_Base.py --lambda 0.025 --epochs 500

# アブレーション実験
python train.py --model archive/mamba01/HPCM_Base.py --lambda 0.025 --epochs 500
```

**期待される最終成果**: Kodak -25~-28% (VTM-22.0比), 推論速度 1.3-1.5倍
