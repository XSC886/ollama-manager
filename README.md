# 🦙 Ollama Model Manager

一个简洁的 Ollama 模型本地管理器，纯 Python 单文件，网页 UI。

## ✨ 功能

- **📋 模型列表** — 查看所有已安装模型，显示大小、家族、参数量、量化级别
- **⬇️ 下载模型** — 输入模型名一键拉取，实时进度条 + 日志输出
- **🔧 创建模型** — 基于已有模型派生新模型，支持自定义参数：
  - 上下文窗口 (`num_ctx`)，如强制 64K
  - 温度、Top-P 等采样参数
  - 系统提示词
  - 任意自定义 PARAMETER
- **📋 模型详情** — 查看 Modelfile、所有参数配置
- **🗑️ 删除模型** — 二次确认后删除
- **⏻ 一键关闭** — 网页上直接关闭管理器进程

## 🚀 使用

```bash
# 安装依赖
pip install fastapi uvicorn requests

# 启动
python server.py
```

浏览器会自动打开 `http://127.0.0.1:8989`。

> 需要本地运行 [Ollama](https://ollama.com) 服务（默认 `http://127.0.0.1:11434`）。

## 📸 界面

**模型列表**

![模型列表](screenshots/main.png)

**创建自定义模型**

![创建模型](screenshots/create.png)

**模型详情**

![模型详情](screenshots/detail.png)

**删除确认**

![删除确认](screenshots/confirm.png)

## 📁 文件

```
ollama-manager/
├── server.py      # 单文件，前后端一体
└── README.md
```

## 许可

MIT
