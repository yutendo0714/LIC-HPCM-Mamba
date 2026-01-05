# mamba05: Entropy-Conditioned Adaptive SSM

## 概要
局所エントロピー分布に基づいてSSMの動作を適応的に制御する理論的に最適なアプローチ。

## 主な特徴
- **Entropy-Guided Selective Scan**: エントロピーマップでSSMを条件付け
- **Adaptive Bit Allocation**: 高/低エントロピー領域で異なる処理
- **Rate-Distortion直接最適化**: エントロピーを陽的にフィードバック

## 理論的根拠
```
エントロピー推定:
H_local(x,y) = -Σ p_ij log p_ij

適応的SSM:
Δ_t = softplus(W[x_t ∥ H_t])
B̄ = Δ_t · B · σ(W_E H_t)

高エントロピー → SSM強化 (複雑なモデリング)
低エントロピー → 残差優先 (単純なパススルー)
```

## 期待効果
- BD-rate: -29~-33% (VTM-22.0比)
- Perceptual quality: +8-12% (MSE-SSIM比)
- Rate control精度: ±2%
- 特に効果的: エントロピー分布が不均一な自然画像

## 使用方法
```bash
python train.py --model archive/mamba05/HPCM_Base.py --lambda 0.025 --epochs 500
```

## 実装日
2026年1月4日
