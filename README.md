# Desk Harness

面向日常桌面的 **通用 SO-101 Robot Use Agent**：换自然语言即可驱动任务，不因「白碗 / 带盖碗」改业务代码。

- 设计：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)（总体框架 / 时序 / 换模·换臂兼容 / 主流程）
- 验收：[`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md)
- 日常任务协议：[`docs/DAILY_TASKS.md`](docs/DAILY_TASKS.md)

## 视觉模型（推荐）

Harness **支持大模型读 front/wrist 图**。模型应看图后用 `locate/pick/place` 的 `query` + 可选 `pixel_hint=[u,v]` 指明物体，避免自动识别失败。

| Provider | 环境变量 | 读图 |
|----------|----------|------|
| `glm` | `GLM_API_KEY` | 是 |
| `qwen` | `DASHSCOPE_API_KEY` | 是 |
| `openai` | `OPENAI_API_KEY` | 是 |
| `deepseek` | `DEEPSEEK_API_KEY` | 否（仅工具测量） |
| `deepseek_vision` | 同上 | 是（Flash，视账号） |
| `rule` | 无 | 否（本地 smoke） |

```bash
export DESK_HARNESS_PROVIDER=glm   # 或 qwen / openai
export GLM_API_KEY=...
pixi run eval -- --mode harness --episodes 1
```

## 业务控制台

左栏发自然语言指令，右栏看任务状态与 front/wrist 相机帧；中间流式展示模型回复 / tool calling / 工具结果（不做嵌套 3D，机械臂连续运动仍看仿真窗口）。

```bash
pixi run console
# 浏览器打开 http://127.0.0.1:8765
```

## 快速开始

```bash
cd /Users/nixon/work/dev/desk-harness
pixi install
pixi run test
pixi run smoke
pixi run console
pixi run daily -- --provider rule
pixi run p0-measure
```

## 架构要点

- 开放指代：`perception/grounding`（hybrid；HSV 仅 legacy）
- 测量与控制分离：Grounder → xyz → IK Skills
- 换模 / 换本体只改 `config/`
- `skill_library/` 版本化技能文档
- `so101_real`：真机接口 + 安全限幅 + 标定模板（驱动待接入）

so101-benchmark 色块场景仅作仿真沙盒回归，**不驱动**感知设计。
