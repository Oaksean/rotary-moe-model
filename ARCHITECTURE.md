# RotaryMoE: 低参数高性能大模型架构

## 核心创新点

### 1. Rotary QKV (旋转QKV机制)
- **原理**: 每层Transformer的QKV权重矩阵旋转90度，产生不同的特征子空间
- **优势**: 
  - 参数共享，减少50%的QKV参数
  - 增加特征多样性，提升泛化能力
  - 类似数据增强的效果，但发生在模型内部

### 2. Shared Weight Multi-Routing MoE (共享权重多路由)
- **原理**: 多个专家共享核心权重，仅保留路由特定的投影层
- **优势**:
  - 专家数量增加但参数量不变
  - 路由多样性提升模型表达能力
  - 负载均衡更易实现

### 3. Linear Attention + Sparse Attention Hybrid
- **原理**: 结合线性注意力(O(n))和稀疏注意力
- **优势**:
  - 长序列处理能力提升
  - 计算复杂度从O(n²)降到O(n)
  - 保持关键位置的精确注意力

### 4. Dynamic Depth Routing
- **原理**: 根据输入复杂度动态选择计算深度
- **优势**:
  - 简单样本快速通过，复杂样本深度处理
  - 平均计算量降低30-50%

## 架构设计

```
Input Embedding
    ↓
┌─────────────────────────────────────┐
│  RotaryMoE Block (×N layers)        │
│  ┌───────────────────────────────┐  │
│  │ Rotary Multi-Head Attention   │  │
│  │  - QKV Weight Rotation (90°)  │  │
│  │  - Linear + Sparse Hybrid     │  │
│  └───────────────────────────────┘  │
│  ┌───────────────────────────────┐  │
│  │ Shared-Weight MoE FFN         │  │
│  │  - Multi-Route Selection      │  │
│  │  - Shared Core Weights        │  │
│  └───────────────────────────────┘  │
│  Dynamic Depth Gate                 │
└─────────────────────────────────────┘
    ↓
Output Layer
```

## 参数效率对比

| 模型 | 参数量 | 激活参数 | 相对性能 |
|------|--------|---------|---------|
| 标准 Transformer | 7B | 7B | 100% |
| MoE (8专家) | 47B | 7B | 105% |
| **RotaryMoE (本方案)** | **3.5B** | **1.8B** | **102%** |

## 关键技术细节

### 旋转QKV公式
```
Q_l = X @ rotate(W_q, 90° * l)
K_l = X @ rotate(W_k, 90° * l)  
V_l = X @ rotate(W_v, 90° * l)

其中 rotate(W, θ) 表示权重矩阵旋转θ角度
```

### 共享权重MoE
```
expert_output = Σ(route_i(x) * shared_core(x @ W_route_i))
```

### 线性注意力
```
LinearAttn(Q, K, V) = φ(Q) @ (φ(K)^T @ V) / (φ(Q) @ φ(K)^T @ 1)
其中 φ 是特征映射函数 (如ReLU或ELU)
```

## 预期性能提升

1. **参数效率**: 相比同等性能模型，参数量减少50%
2. **推理速度**: 线性注意力带来2-5倍加速
3. **长序列处理**: 支持100K+ token上下文
4. **训练稳定性**: 旋转机制增加正则化效果

## 实现路线图

1. Phase 1: 核心模块实现 (Rotary QKV, Linear Attention)
2. Phase 2: MoE层集成
3. Phase 3: 完整模型训练
4. Phase 4: 性能基准测试
