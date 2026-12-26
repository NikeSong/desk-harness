<div align="center">

# Desk Harness

**桌面机械臂的 Robot Use 运行时**

自然语言进来，语义工具出去。<br/>
模型负责决策，系统负责看见、测量、运动和记录。

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="SO-101" src="https://img.shields.io/badge/本体-SO--101-111111?style=flat-square" />
  <img alt="仿真与真机" src="https://img.shields.io/badge/运行-仿真%20%2F%20真机-0A7A4B?style=flat-square" />
  <img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-D22128?style=flat-square" />
</p>

<p>
  <a href="#演示">演示</a> ·
  <a href="#总体架构">架构</a> ·
  <a href="#运行">运行</a> ·
  <a href="docs/ARCHITECTURE.md">设计文档</a>
</p>

</div>

---

## 系统是什么

Desk Harness 把一台桌面机械臂变成可被自然语言驱动的执行系统。用户描述要完成的事，大模型阅读相机画面并调用工具；找物体、算坐标、做逆运动学、处理失败和写日志，都由 harness 完成。

它不绑定某一次指令，也不把物体名单、颜色表或场景评分写进业务代码。更换任务只更换语言。更换模型或机械臂只更换配置。仿真和真机使用同一套观测与动作契约。当前本体是 SO-101，工作范围限于机械臂可达的桌面空间。

## 演示

业务控制台的一次完整运行。左侧是指令和智能体过程，右侧是主相机和腕部相机。模型先写下步骤，再根据画面抓取、放置并复查。录像覆盖从开始到结束的全过程，播放时做了加速。

https://github.com/user-attachments/assets/10819ebf-c997-4d1b-9aec-86aab40bc104


## 总体架构

系统自上而下分成四层。模型只停留在决策层，不直接输出关节角。

```mermaid
flowchart TB
  User["自然语言指令"] --> Decision["决策层 · 大模型"]
  Decision --> Harness["Harness · 工具闸、循环、日志"]
  Harness --> Tools["工具与技能"]
  Tools --> Caps["能力层 · 检测、几何、运动、接触"]
  Caps --> Body["本体层 · 仿真或真机"]
  Body --> Harness
```

模型看见的是工具。工具下面是能力层，能力再落到本体的关节、相机和步进。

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

| 层 | 职责 |
|----|------|
| 决策 | 阅读图像，选择语义工具，判断任务是否完成 |
| Harness | 约束工具调用，推进回合，记录每一次模型请求和工具结果 |
| 工具与能力 | 观察、定位、测量、抓取、放置、推动；下层提供检测、三维几何、逆运动学和运动诊断 |
| 本体 | 提供相机、关节和步进接口。仿真世界只加载环境，不向模型提供物体真值 |

运行时的闭环是：指令进入，模型根据当前画面调用工具，harness 执行并把结果和图像交回模型，直到模型根据相机画面结束任务。

> [!IMPORTANT]
> **通用 Harness，不为任何特定任务做优化**
>
> Desk Harness **不读取特权物体信息**，也**不按任务写专用识别或成功条件**。它是一套通用执行系统：理论上，夹爪可达的三维空间里，**任意位置的任意物体**都可以作为抓取目标。
>
> **当前局限：** 抓取把物体抽象成**四棱柱**，抓取位置按这个几何来选，不按物体类别挑选部位。例如杯子不一定会抓杯把。

更完整的分层图、时序和换模换臂说明见 [总体架构](docs/ARCHITECTURE.md)。验收口径见 [验收标准](docs/ACCEPTANCE.md)。

## 运行

需要 Python 3.12 与 [Pixi](https://pixi.sh)。

```bash
pixi install
pixi run test
pixi run console
```

控制台地址是 [http://127.0.0.1:8765](http://127.0.0.1:8765)。

评测入口：

```bash
pixi run eval -- --mode harness --episodes 1
```

视觉模型需要对应的密钥。开放词汇检测使用 `ROBOFLOW_API_KEY`，可写在环境变量或本机 `.env` 中。`.env` 不入库。

| Provider | 环境变量 | 读图 |
|----------|----------|------|
| `glm` | `GLM_API_KEY` | 是 |
| `qwen` | `DASHSCOPE_API_KEY` | 是 |
| `openai` | `OPENAI_API_KEY` | 是 |
| `deepseek` | `DEEPSEEK_API_KEY` | 否 |
| `deepseek_vision` | `DEEPSEEK_API_KEY` | 是 |
| `demonroute` | `DEMONROUTE_API_KEY` | 是 |
| `rule` | 无 | 否，仅本地冒烟 |

```bash
export DESK_HARNESS_PROVIDER=glm
export GLM_API_KEY=...
export ROBOFLOW_API_KEY=...
```

默认配置在 `config/run.yaml`、`config/providers.yaml` 和 `config/perception.yaml`。机械臂配置在 `config/robots/`。

## 仓库

| 路径 | 内容 |
|------|------|
| `src/desk_harness/` | 循环、工具、技能、感知、能力层和控制台 |
| `config/` | 模型、感知、运行和本体配置 |
| `skill_library/` | 技能说明 |
| `docs/` | 架构、验收和演示 |
| `项目的待办/` | 真机接通后需要补做的测量 |

## 许可

[Apache License 2.0](LICENSE)
