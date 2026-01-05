# 🚀 Advanced SSM Implementations - Complete Guide

## 新規実装の概要

LIC-HPCM-Mambaに**4つの革新的な新実装**を追加しました。

## 📁 全実装一覧

### **mamba04: Multi-Scale Cross-SSM Fusion** ⭐⭐⭐⭐⭐
- **理論**: 異なる解像度スケール間の相互依存性を直接モデリング
- **期待**: BD-rate -28~-32%

### **mamba05: Entropy-Conditioned Adaptive SSM** ⭐⭐⭐⭐⭐
- **理論**: エントロピー分布に基づくSSMの適応的制御
- **期待**: BD-rate -29~-33%

### **mamba06: Bidirectional Progressive SSM** ⭐⭐⭐⭐⭐ ��
- **理論**: 順方向+逆方向の双方向スキャンで最大情報量を獲得
- **期待**: BD-rate -30~-35% (最高性能)

### **mamba07: Frequency-Domain Adaptive SSM** ⭐⭐⭐⭐⭐ 🆕
- **理論**: 周波数領域での適応的SSM処理
- **期待**: BD-rate -28~-33%

## 🎯 推奨順序

1. **mamba06** (最高性能) → BD-rate -30~-35%
2. **mamba05** (バランス) → BD-rate -29~-33%
3. **mamba07** (周波数最適) → BD-rate -28~-33%
4. **mamba04** (マルチスケール) → BD-rate -28~-32%

詳細は各README参照。
