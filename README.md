# Desk Harness

面向日常桌面的 **通用 SO-101 Robot Use Agent**：换自然语言即可驱动任务，不因「白碗 / 带盖碗」改业务代码。

- 设计：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)（总体框架 / 工具层与能力层 / 时序 / 换模·换臂兼容 / 主流程）
- 验收：[`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md)
- 真机待办：[`项目的待办/`](项目的待办/README.md)（现在连不上真机，接通后再做）

## 视觉模型（推荐）

Harness **支持大模型读 front 图**。模型看图后给出简短视觉 `query`；找框、中心点和尺寸由 Roboflow YOLO-World 完成，不让通用大模型点像素。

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
export ROBOFLOW_API_KEY=...        # YOLO-World 开放词汇检测；也可写在本机 .env（已忽略，不入库）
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
```

## 架构要点

- 定位：`locate(query)` 调用 YOLO-World 得到框和中心。腕部相机也看到同一物体时，用双相机射线得到三维中心；否则退回桌面反投影。
- 尺寸：`measure_size(query)` 用检测框测桌面占地；轮廓高度未知。双相机都看到时，额外给出物体中心高度。
- 抓取：`pick` 使用三维中心和尺寸接近物体，合爪后用接触线索判断是否抓住，并把逆解失败、通讯失败和其他故障分成不同提示。接触线索不是任务成功。
- 调用记录：每次工具调用记下次数、开始时间和耗时；`observe_desk` 把汇总交给模型。
- 测量与控制分离：Grounder → xyz → IK Skills
- 换模 / 换本体只改 `config/`
- `skill_library/` 版本化技能文档
- `so101_real`：真机接口 + 安全限幅 + 标定模板
