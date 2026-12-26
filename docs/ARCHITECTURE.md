# Desk Harness 总体架构：通用 SO-101 机器人使用智能体

> 目标：日常桌面可用。对齐 [ACCEPTANCE.md](ACCEPTANCE.md)。  
> 「通用」= 软件与技能接口在机械臂可达工作空间/负载内通用；超包络任务拒识。

---

## 1. 目标与边界

| 做 | 不做 |
|----|------|
| 自然语言换任务，不改业务代码 | 官方 WAM / 大视频世界模型 |
| 开放词汇接地 → 测量 → 技能 → 验收 | 模型主路径直接出关节角 |
| 仿真/真机同一套契约 | 为色块榜特化感知主干 |
| 配置化换模 / 换本体 | 宣称工业臂全场景万能 |
| 视觉模型读图并给出短视觉 query | 把仿真真值位姿喂给模型 |
| YOLO-World 找框、中心和尺寸 | 让通用大模型点像素或手动画框 |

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
    DemonRoute["DemonRoute"]
    Rule["Rule 本地冒烟"]
    CfgM --> FacM
    FacM --> GLM
    FacM --> Qwen
    FacM --> GPT
    FacM --> DStext
    FacM --> DSvis
    FacM --> DemonRoute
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
    Ground["YOLO-World 开放词汇检测"]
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
  DemonRoute --> Loop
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

### 2.1 工具层与能力层

模型看见的动作统称 **tool**。tool 下面是 harness 基本能力，不直接暴露给模型。找框由 YOLO-World 完成；物体中心优先用主相机和腕部相机的对应点做三维定点，尺寸用检测框占地，合爪后用接触线索判断是否抓住，运动失败再分成通讯、逆解和其他故障。每次工具调用的次数和时间记在调用账本里，由 `observe_desk` 交给模型。

```mermaid
flowchart TB
  subgraph toolLayer [工具层 tool]
    observe_desk["observe_desk 观察桌面"]
    locate["locate 定位物体"]
    measure_size["measure_size 量尺寸"]
    look["look 换观察方向"]
    pick["pick 抓取"]
    set_grasp_offset["set_grasp_offset 记录抓取偏置"]
    place["place 放到目标上"]
    place_at["place_at 放到桌面坐标"]
    push["push 推动"]
    gesture["gesture 开合爪与回位"]
    plan["plan 记录计划"]
    verify_task["verify_task 提醒看图验收"]
    done["done 结束"]
  end

  subgraph capLayer [能力层]
    joints["关节位置"]
    fk["正运动学"]
    ik["逆运动学"]
    tcp["夹爪末端位姿"]
    frontCam["主相机位姿"]
    wristCam["腕部相机位姿"]
    ray["像素射线"]
    plane["单相机桌面定点"]
    stereo["双相机三维定点"]
    detect["开放词汇检测"]
    extent["尺寸"]
    diag["运动诊断"]
    contact["接触线索"]
    usage["工具调用次数与时间"]
  end

  subgraph bodyLayer2 [本体]
    realArm["真机或仿真：关节、相机、步进"]
  end

  observe_desk --> joints
  observe_desk --> tcp
  observe_desk --> usage
  locate --> detect
  locate --> stereo
  locate --> extent
  measure_size --> detect
  measure_size --> extent
  measure_size --> stereo
  look --> joints
  look --> diag
  pick --> detect
  pick --> stereo
  pick --> extent
  pick --> ik
  pick --> tcp
  pick --> contact
  pick --> diag
  set_grasp_offset --> plane
  place --> stereo
  place --> ik
  place --> diag
  place_at --> ik
  place_at --> diag
  push --> stereo
  push --> extent
  push --> ik
  push --> contact
  push --> diag
  gesture --> joints
  gesture --> contact
  gesture --> diag
  verify_task --> frontCam
  verify_task --> tcp
  done --> joints
  done --> usage

  detect --> plane
  plane --> ray
  stereo --> ray
  extent --> detect
  ray --> frontCam
  ray --> wristCam
  wristCam --> tcp
  tcp --> fk
  fk --> joints
  ik --> fk
  diag --> joints
  diag --> ik
  contact --> diag
  contact --> joints

  joints --> realArm
  frontCam --> realArm
  ik --> realArm
```

| 层 | 当前成员 |
|----|----------|
| tool | `observe_desk` `locate` `measure_size` `look` `pick` `set_grasp_offset` `place` `place_at` `push` `gesture` `plan` `verify_task` `done` |
| 执行 | `config/tools.yaml` 标明每个工具能否串行、能否并行。同一轮调用全部允许并行时一起执行；其中任一工具不允许并行时，整轮按调用顺序串行 |
| 能力 | 开放词汇检测、关节位置、正运动学、逆运动学、夹爪末端位姿、主相机位姿、腕部相机位姿、像素射线、单相机桌面定点、双相机三维定点、尺寸、运动诊断、接触线索、工具调用次数与时间 |

能力代码在 `src/desk_harness/capabilities/`。真机接通后要做的测量记在 [`项目的待办/`](../项目的待办/README.md)。

**怎么换（业务代码零改）：**

| 要换什么 | 改哪里 | 能力差异如何消化 |
|----------|--------|------------------|
| 大模型 | `DESK_HARNESS_PROVIDER` + `providers.yaml`（glm/qwen/openai/deepseek/demonroute…） | `supports_vision` / `supports_tools`；有视觉才附相机图 |
| 机械臂 | `run.yaml` 的 `robot` + `robots/*.yaml` + 实现 `Embodiment` 接口 | 技能只调 `get_obs` / `camera_*` / `solve_ik` / `step` |

当前默认视觉+工具模型用 **`glm-4.6v`**（`glm-4v-plus` 能看图但不稳返回 tool_calls）。真机适配器 `so101_real` 接口已就绪，电机驱动显式接入。

---

## 3. 主工作流程

```mermaid
flowchart LR
  A["自然语言指令"] --> B["模型看相机图"]
  B --> C["locate 短视觉 query"]
  C --> D["YOLO-World 得到框和中心"]
  D --> E{"腕部也看到?"}
  E -->|是| F["双相机三维中心与尺寸"]
  E -->|否| P["桌面反投影 xyz"]
  F --> G["pick：接近中跟框修正，到位即停，合爪后看接触"]
  P --> G
  G --> H["失败则区分通讯、逆解或其他原因"]
  H --> I["place：IK 路点放置"]
  I --> J["verify_task 看图验收"]
  J --> K{是否成功}
  K -->|是| L["done 结束"]
  K -->|否| M["look 换视角再试"]
  M --> C
```

1. 模型只决策语义工具，不输出关节角。每次调用记录次数、开始时间和耗时。  
2. 视觉模型可看 front，并用短视觉 query 调用 `locate` / `measure_size`；框由 YOLO-World 给出，双相机都看到时中心是三维点。  
3. 技能层把 xyz → IK 路点 → 逐步 `step`。抓取接近时持续用同一 query 的检测框修正抓取点，到位即停。主相机和腕部相机的检测并行。抓取后的接触线索只判断是否夹住，任务是否完成仍看相机。  
4. 运动失败返回 `comm_fault`、`ik_unsolved`、`grasp_empty` 等不同原因。验收用相机再估；记分可用环境判定，但不把真值位姿回灌给模型。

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
    Note over L: 本轮调用全部允许并行时一起执行；否则按顺序串行
    L->>G: 白名单检查
    alt 非法工具
      G-->>L: 拒绝
      L->>Log: 记录 tool.gated
    else 合法
      G->>S: 分发工具名与参数
      alt locate或pick或place
        S->>E: 取图像与相机标定
        S->>P: 按短视觉 query 检测
        P-->>S: 双相机三维中心，或桌面 xyz，以及尺寸
        S->>E: IK 并分步执行
        E-->>S: 新观测、接触线索或运动诊断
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

摘自一次视觉 Harness 运行日志。只保留关键字段。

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
  Q["短视觉 query"] --> Det["YOLO-World 开放词汇检测"]
  Det --> Hit["框 + 中心像素"]
  Hit --> Unproj["桌面平面反投影"]
  Unproj --> Meas["Measurement xyz + 平面尺寸"]
```

技能不维护物体名表，只收开放 `query`。

---

## 7. 配置与代码落点

| 关注点 | 路径 |
|--------|------|
| 换模 | `config/providers.yaml` |
| 换臂 | `config/robots/*.yaml` |
| 感知 | `config/perception.yaml`（Roboflow YOLO-World，`ROBOFLOW_API_KEY`） |
| 运行 | `config/run.yaml` |
| 技能文档 | `skill_library/*.yaml` |
| 循环 / 提示词 / 失败闸 | `src/desk_harness/{loop,prompts,failure_gate}.py` |
| 工具协议 | `src/desk_harness/tools.py` |
| 模型 / 本体 | `src/desk_harness/adapters/` |
| 检测与测量 | `src/desk_harness/perception/` |
| 能力 | `src/desk_harness/capabilities/` |
| 技能入口 / 定位 / 动作 / 运动 | `src/desk_harness/skills/{runtime,locate_ops,actions,motion}.py` |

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
| 2026-12-19 | 补上工具层与能力层图；真机待办单独建目录 |
| 2026-12-19 | 找点、中心和尺寸改由 YOLO-World 闭环完成，不再让大模型点像素 |
| 2026-12-19 | 工具记录调用次数与时间；抓取改用双相机中心、尺寸、接触判断，并区分通讯与逆解失败 |
| 2026-12-19 | 技能运行时按定位、动作、运动拆开；循环里的提示词和失败闸单独成文件 |
