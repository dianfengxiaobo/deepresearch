# Deep Research

一个基于 Python 和 LangGraph 的多智能体研究报告工具。输入一个研究问题后，系统检索网页和 PubMed 文献，整理证据，生成研究大纲，再按章节撰写和复核。可以先运行大纲模式，查看检索结果是否覆盖了关心的问题。

## 安装

需要 Python 3.11 或更高版本。在仓库根目录打开 PowerShell，创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m app.main --help
```

在 Linux 或 macOS 上，把命令中的 `.\.venv\Scripts\python` 换成 `./.venv/bin/python`。

## 配置模型和检索服务

在仓库根目录创建本地 `.env` 文件。下面以 DeepSeek 和 Tavily 为例，将占位符替换为自己的密钥。运行研究任务会调用外部服务，可能产生费用。

```dotenv
DEFAULT_PROVIDER=deepseek
DEEPSEEK_API_KEY=<你的模型服务密钥>
TAVILY_API_KEY=<你的检索服务密钥>
```

| 用途 | 配置 |
| --- | --- |
| 模型服务 | `DEFAULT_PROVIDER` 支持 `deepseek`、`openrouter`、`volcengine`、`aliyun`，对应密钥为 `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`ARK_API_KEY`、`DASHSCOPE_API_KEY`。可用 `DEFAULT_MODEL` 指定所选服务支持的模型。 |
| 网页检索 | 配置 `TAVILY_API_KEY` 时使用 Tavily，否则使用 Jina，可通过 `JINA_API_KEY` 配置其密钥。 |
| 文献检索 | PubMed 使用 NCBI 接口，可通过 `NCBI_API_KEY` 和 `NCBI_EMAIL` 配置访问。 |

## 从大纲到报告

先用紧凑大纲检查研究范围。运行目录中的 `outline.md` 便于阅读，`evidence_registry.json` 保存检索到的证据记录。

```powershell
.\.venv\Scripts\python -m app.main "城市绿地与夏季地表温度的关系有哪些研究证据？" --outline-only --compact-outline --language zh --output-dir artifacts/outline --verbose
```

要生成完整报告，可用同一个问题启动完整流程，并指定单独的输出目录。

```powershell
.\.venv\Scripts\python -m app.main "城市绿地与夏季地表温度的关系有哪些研究证据？" --language zh --output-dir artifacts/report --verbose
```

运行中断后，可用 `--resume-from` 指向已保存的 `checkpoint_state.json`，并传入原研究问题。语言选项支持 `zh`、`en` 和默认的 `auto`。运行产物可能包含原始问题、检索内容和本机路径，请在分享前检查。

## 工作流程与代码位置

1. **背景研究与规划**。背景研究节点整理问题范围，规划节点生成大纲，并决定下一步需要补充哪部分证据。
2. **检索与分析**。检索节点收集来源，分析节点复核大纲和章节证据。规划节点根据审查结果安排补充检索。
3. **撰写与复核**。写作节点生成章节草稿，分析节点复核。流程可回到规划节点补证或重写，最后由后处理节点整理输出。

工作流的节点与路由位于 `app/graph/`，模型适配器位于 `app/llm/providers/`，检索、引用和渲染工具位于 `app/tools/`。中英文提示词位于 `app/prompts/`，命令行入口为 `app/main.py`。
