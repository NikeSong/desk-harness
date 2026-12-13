# Desk Harness 总体架构：通用 SO-101 机器人使用智能体

> 目标：日常桌面可用，而非刷榜。对齐 [ACCEPTANCE.md](ACCEPTANCE.md) · [DAILY_TASKS.md](DAILY_TASKS.md)。  
> 「通用」= 软件与技能接口在机械臂可达工作空间/负载内通用；超包络任务拒识。

---

## 1. 目标与边界

| 做 | 不做 |
|----|------|
| 自然语言换任务，不改业务代码 | 官方 WAM / 大视频世界模型 |
| 开放词汇接地 → 测量 → 技能 → 验收 | 模型主路径直接出关节角 |
| 仿真/真机同一套契约 | 为色块榜特化感知主干 |
| 配置化换模 / 换本体 | 宣称工业臂全场景万能 |
| 视觉模型读图并用像素提示指物体 | 把仿真真值位姿喂给模型 |

---

## 2. 总体框架图

系统四层：**决策（大模型）→ 纪律（Harness）→ 感知/技能 → 本体执行**。  
**多 LLM / 多本体的兼容方式就体现在此图**：换模型只改决策层配置与适配器；换机械臂只改本体层；中间 Harness 闭环不变。

```mermaid
flowchart TB
  subgraph userLayer [用户层]
    UserNL["用户自然语言指令"]
  end

  subgraph decisionLayer [决策层_模型适配器]
    CfgM["配置 providers.yaml"]
    FacM["build_model 工厂"]
    GLM["智谱 GLM-4.6v"]
    Qwen["通义千问 VL"]
    GPT["OpenAI GPT-4o"]
    DStext["DeepSeek 纯文本"]
    DSvis["DeepSeek 视觉"]
    Rule["Rule 本地冒烟"]
    CfgM --> FacM
    FacM --> GLM
    FacM --> Qwen
    FacM --> GPT
    FacM --> DStext
    FacM --> DSvis
    FacM --> Rule
  end

  subgraph harnessCore [Harness核心_不变]
    Loop["智能体循环 Loop"]
    Gate["工具闸 contracts"]
    Log["会话日志 SessionLog"]
    Skills["技能运行时 SkillRuntime"]
    Lib["技能库 skill_library"]
    Loop --> Gate
    Gate --> Skills
    Skills --> Lib
    Loop --> Log
    Gate --> Log
    Skills --> Log
  end

  subgraph perceptionLayer [感知层]
    Ground["开放指代 Grounder"]
    Measure["几何测量 Measure"]
    Verify["成功谓词 Verify"]
    Ground --> Measure
  end

  subgraph bodyLayer [本体适配层]
    CfgR["配置 robots/*.yaml"]
    FacE["build_embodiment 工厂"]
    Mujoco["SO-101 仿真 Mujoco"]
    Real["SO-101 真机"]
    Mock["Mock 单测"]
    CfgR --> FacE
    FacE --> Mujoco
    FacE --> Real
    FacE --> Mock
  end

  UserNL --> Loop
  GLM --> Loop
  Qwen --> Loop
  GPT --> Loop
  DStext --> Loop
  DSvis --> Loop
  Rule --> Loop
  Skills --> Ground
  Measure --> Skills
  Skills --> Verify
  Verify --> Loop
  Skills --> FacE
  Mujoco --> Skills
  Real --> Skills
  Mock --> Skills
```

**不变式：** `模型工具调用 → 工具闸 → 技能 → 接地/测量 → IK/执行 → 验收 → 日志 → 下一轮模型`

**怎么换（业务代码零改）：**

| 要换什么 | 改哪里 | 能力差异如何消化 |
|----------|--------|------------------|
| 大模型 | `DESK_HARNESS_PROVIDER` + `providers.yaml`（glm/qwen/openai/deepseek…） | `supports_vision` / `supports_tools`；有视觉才附相机图 |
| 机械臂 | `run.yaml` 的 `robot` + `robots/*.yaml` + 实现 `Embodiment` 接口 | 技能只调 `get_obs` / `camera_*` / `solve_ik` / `step` |

当前默认视觉+工具模型用 **`glm-4.6v`**（`glm-4v-plus` 能看图但不稳返回 tool_calls）。真机适配器 `so101_real` 接口已就绪，电机驱动显式接入。

---

## 3. 主工作流程

```mermaid
flowchart LR
  A["自然语言指令"] --> B["模型看相机图"]
  B --> C["locate 查询+可选像素提示"]
  C --> D["Grounder 得到像素区域"]
  D --> E["反投影到桌面 xyz"]
  E --> F["pick：IK 路点抓取"]
  F --> G["place：IK 路点放置"]
  G --> H["verify_task 验收"]
  H --> I{是否成功}
  I -->|是| J["done 结束"]
  I -->|否| K["look 换视角再试"]
  K --> C
```

1. 模型只决策语义工具，不输出关节角。  
2. 视觉模型可看 front/wrist，并用 `pixel_hint` 消歧；纯文本模型仍可靠 `locate(query)`。  
3. 技能层把 xyz → IK 路点 → 逐步 `step`。  
4. 验收用相机再估；记分可用环境判定，但不把真值位姿回灌给模型。

---

## 4. 时序图（单次 Episode）

```mermaid
sequenceDiagram
  participant U as 用户
  participant L as 智能体循环
  participant M as 模型适配器
  participant G as 工具闸
  participant S as 技能运行时
  participant P as 接地与测量
  participant E as 本体
  participant V as 验收
  participant Log as 会话日志

  U->>L: 自然语言指令
  L->>E: 重置场景
  E-->>L: 关节角与相机图
  loop 每一决策轮
    L->>Log: 记录 model.request
    alt 支持视觉
      L->>M: 消息加相机图加工具表
    else 纯文本
      L->>M: 消息加工具表
    end
    M-->>L: 工具调用
    L->>Log: 记录 model.response
    L->>G: 白名单检查
    alt 非法工具
      G-->>L: 拒绝
      L->>Log: 记录 tool.gated
    else 合法
      G->>S: 分发工具名与参数
      alt locate或pick或place
        S->>E: 取图像与相机标定
        S->>P: 按查询与像素提示接地
        P-->>S: 测量得到 xyz
        S->>E: IK 并分步执行
        E-->>S: 新观测
      else look或gesture
        S->>E: 运动一步
      else verify_task
        S->>V: 相机成功谓词
        V-->>S: 是否成功
      end
      S-->>L: 工具结果
      L->>Log: 记录 tool.result
      L->>M: 把工具结果写入对话
    end
  end
  L->>E: 记分用成功判定
  L->>Log: episode.end
  L-->>U: 成功率与日志路径
```

---

## 5. 结合真实日志：一次任务如何执行

摘自 **GLM-4.6v 视觉 Harness**（红方块入盘；`runs/20261213_132606/`）。只保留关键字段。

### 5.1 第 1 轮发给模型

```text
[system] … MUST use tool calling … Never output joint angles … pixel_hint=[u,v] …
[user]   instruction: Pick up the red cube and place it in the plate.
         Camera frames (front/wrist) are attached …
         Camera resolutions: front=640x480, …
(+ front/wrist JPEG，vision_attached=true；无仿真 GT 位姿)
```

### 5.2 模型返回 → 下层 `locate`

```text
tool_calls: locate({query:"red cube", camera:"front", pixel_hint:[287,227]})
→ 工具闸放行 → Grounder（hint 若非法则丢弃）→ 桌面反投影
tool.result: ok, xyz≈[0.130,-0.108,0.0125], source=measure+legacy_hsv_from_query_text
```

### 5.3 抓取 / 放置

```text
pick({query:"red cube", pixel_hint:[184,111]})
  → 再测 xyz → 上方/下落/合爪/抬起 → IK+step
  → holding="red cube"

locate({query:"plate", …}) → xyz≈[0.141,0.127,0.02]
place({query:"plate", pixel_hint:[480,122]}) → IK 放置路点 → ok
```

### 5.4 验收与结束

```text
verify_task → 相机谓词；失败则 look / 再试
episode.end: success=true, steps=449, turns=10
```

串起来：`指令 → 模型看图调工具 → 测量 xyz → IK 执行 → verify → 日志可回放`。

---

## 6. 感知与指代

```mermaid
flowchart LR
  Q["自然语言 query"] --> H{有合法像素提示?}
  H -->|有且与外观一致| Hint["采用模型 pixel_hint"]
  H -->|无或非法| Text["按查询文本接地"]
  Hint --> Hit["接地命中"]
  Text --> Hit
  Hit --> Unproj["桌面平面反投影"]
  Unproj --> Meas["Measurement xyz"]
```

技能不维护物体名表，只收开放 `query`。

---

## 7. 配置与代码落点

| 关注点 | 路径 |
|--------|------|
| 换模 | `config/providers.yaml` |
| 换臂 | `config/robots/*.yaml` |
| 感知 | `config/perception.yaml` |
| 运行 | `config/run.yaml` |
| 技能文档 | `skill_library/*.yaml` |
| 循环 / 模型 / 本体 / 接地 / 技能 | `src/desk_harness/{loop,adapters,perception,skills}/` |

---

## 8. 阶段门禁与成功判据

| 阶段 | 内容 |
|------|------|
| P0 | Grounder、回放、换模、开环对比、验收、标定误差 |
| P1 | 日常 T1–T5、主动感知、真机同构 |
| P2 | 技能外环修订、消融、可选短策略 |

产品判据：「把桌上那个带盖的碗拿到左手边」→ 不改 Python；只调通用工具；配置可换模换臂；日志可回放。

---

## 9. 修订记录

| 日期 | 变更 |
|------|------|
| 2026-12-13 | 初版；中文图；真实日志走读 |
| 2026-12-13 | 去掉单独「多模型/多本体」章，并入总体框架 |
