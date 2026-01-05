# mamba04: Multi-Scale Cross-SSM Fusion

## 概要
異なる解像度スケール間の相互依存性を直接モデリングする革新的アプローチ。

## 主な特徴
- **Cross-Scale SSM Attention**: s1, s2, s3の特徴を同時に融合
- **Learnable Wavelet基底**: 学習可能なマルチスケール分解
- **相互情報量最大化**: スケール間の情報伝達を最適化

## 理論的根拠
```
従来: s1 → s2 → s3 (単方向)
mamba04: s1 ⇄ s2 ⇄ s3 (双方向)

エントロピー削減:
H_total = H(s1) + H(s2|s1) + H(s3|s1,s2) → 最小化
相互情報量: I(si; sj) → 最大化
```

## 期待効果
- BD-rate: -28~-32% (VTM-22.0比)
- 特に効果的: テクスチャ連続性が重要な画像
- 計算コスト: +10-15%

## 使用方法
```bash
python train.py --model archive/mamba04/HPCM_Base.py --lambda 0.025 --epochs 500
```

## 実装日
2026年1月4日
