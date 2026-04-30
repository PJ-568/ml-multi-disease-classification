# 多疾病分类实验工程

基于症状文本的多疾病分类机器学习系统，提供 OpenAPI REST 接口和 WebSocket 实时进度推送。

## 技术栈

- **框架**: Python 3.14, FastAPI, Uvicorn
- **ML**: scikit-learn, XGBoost, imbalanced-learn
- **数据**: pandas, joblib

## 架构

分层模块化设计，按职责划分为 API、Events、Pipeline、Storage、Models 五层：

```
src/
├── api/              # FastAPI REST + WebSocket
├── events/           # 事件总线（实时推送）
├── pipeline/         # 数据处理 + 训练流程
├── storage/          # 持久化（模型 + 缓存）
├── models/           # Pydantic schema
├── config.py         # 配置常量
└── app.py            # FastAPI 入口
```

## 快速开始

```bash
# 安装依赖
uv pip install -r requirements.txt

# 启动虚拟环境
source .venv/bin/activate

# 启动服务
uvicorn src.app:create_app --factory --host 127.0.0.1 --port 8000 --reload

# 运行测试
PYTHONPATH=. pytest test/
```

## API 端点

| 方法   | 路径                     | 说明               |
| ------ | ------------------------ | ------------------ |
| GET    | `/api/health`              | 服务状态           |
| GET    | `/api/dataset/analysis`    | 数据集特征分析     |
| POST   | `/api/pipeline/start`      | 触发训练流程       |
| GET    | `/api/pipeline/status`     | 当前流程状态       |
| WS     | `/ws/pipeline`             | 实时进度推送       |
