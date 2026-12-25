# 撮影申請の経路

```mermaid
flowchart LR
    A[撮影申請] --> B[審査]
    B -->|承認時のみ| C[許可]
    B -->|要修正| D[差戻し] --> A
    B -->|再審査| D
    E[審査]
```

# 別の窓口

```mermaid
graph TD
    A[撮影申請] --> C[許可]
```
