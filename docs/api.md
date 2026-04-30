# API 参考

Base URL:`http://<host>:<port>`

---

## 鉴权

除 `/api/health` 和 `/api/login` 外，所有接口需在请求头携带：

```
Authorization: Bearer <key>
```

两种角色：

| 角色 | 权限 |
|------|------|
| admin | 全部接口 |
| user | `GET /api/predict/ready`、`GET /api/symptoms`、`POST /api/predict` |

认证失败返回 `401`。

---

## `GET /api/health`

服务存活检查。

**Response `200`**

```json
{"status": "ok"}
```

---

## `GET /api/pipeline/status`

管道当前状态。

**Response `200`**

```json
{"status": "idle" | "running" | "done" | "error"}
```

---

## `GET /api/dataset/analysis`

数据集概览统计——总样本数、类别数、类别分布、Top-10 高频症状。

**Response `200`**

```json
{
  "total_samples": 44748,
  "num_classes": 37,
  "class_distribution": {"acne": 410, "anxiety": 440, ...},
  "top_symptoms": [["fever", 20341], ["cough", 15678], ...]
}
```

---

## `POST /api/pipeline/start`

启动训练管道（异步后台任务）。

| 状态码 | 说明                       |
| ------ | -------------------------- |
| 200    | `{"status": "running"}`    |
| 409    | 管道已在运行中             |

---

## `GET /api/symptoms`

数据集中的所有症状令牌，按字母序排列。

**Response `200`**

```json
{
  "symptoms": [
    "abdominal distention",
    "abnormal appearing skin",
    ...
  ]
}
```

---

## `POST /api/login`

验证密钥是否有效。

**Request Body**

```json
{"auth_key": "sk-admin-dev"}
```

**Response `200`**

```json
{"valid": true}
```

---

## `GET /api/predict/ready`

检查预测服务是否就绪（所有产物已加载）。

**Response `200`**

```json
{"ready": true | false}
```

---

## `POST /api/predict`

根据输入症状预测疾病。

**Request Body**

```json
{
  "symptoms": "fever, cough, sore throat",
  "top_n": 5
}
```

| 字段       | 类型   | 必填 | 默认 | 说明                          |
| ---------- | ------ | ---- | ---- | ----------------------------- |
| `symptoms` | string | 是   | —    | 症状描述，逗号分隔            |
| `top_n`    | int    | 否   | 5    | 返回候选项数量（1–37）        |

**Response `200`**

```json
{
  "predicted": "strep throat",
  "confidence": 0.3265,
  "top_n": [
    {"disease": "strep throat", "probability": 0.3265},
    {"disease": "pneumonia", "probability": 0.2631},
    {"disease": "nose disorder", "probability": 0.1733},
    {"disease": "acute bronchitis", "probability": 0.1570},
    {"disease": "esophagitis", "probability": 0.0373}
  ],
  "probabilities": [0.3265, 0.2631, 0.1733, 0.1570, 0.0373, ...]
}
```

| 字段            | 类型     | 说明                                   |
| --------------- | -------- | -------------------------------------- |
| `predicted`     | string   | 最佳预测疾病名                         |
| `confidence`    | float    | `predicted` 的概率                     |
| `top_n`         | array    | Top-N 候选项，每项含 `disease` 和 `probability` |
| `probabilities` | array    | 全部分类概率数组（类别顺序由 LabelEncoder 决定） |

**Error `400`**：`symptoms` 为空。

**Error `503`**：模型产物未加载（未训练或产物丢失）。

---

## `WS /ws/pipeline`

WebSocket 端点，实时推送管道事件。

**协议**

1. 连接后立即发送所有已持久化的历史事件。
2. 终端状态（`idle` / `done` / `error`）→ 发送 `{"type": "DONE"}` → 关闭。
3. `running` 状态下持续推送实时事件，直到收到 `done` 或 `error`。

**事件类型**

```json
{"type": "stage", "stage_name": "数据准备", "data": {...}}
{"type": "stage", "stage_name": "划分优化", "data": {...}}
{"type": "stage", "stage_name": "模型训练", "data": {...}}
{"type": "stage", "stage_name": "对比", "data": {...}}
{"type": "stage", "stage_name": "验证", "data": {...}}
{"type": "done", "best_model": "逻辑回归", "metrics": {...}}
{"type": "error", "message": "...", "stage": "pipeline", "details": "..."}
{"type": "DONE"}
```
