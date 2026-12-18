# 配置键说明（base.toml · g1.toml · s1.toml）

> toml 只存配置，键级说明与定案依据统一在本文件。改键前先读对应小节；
> 定案依据（哪天、几连跑、什么判死）是回滚和「为什么是这个数」的唯一记录。
> 改完 toml 须同步脚本内 BUILTIN（同源义务）：g1 → `scripts/g1/inference/g1_config.py`、
> s1 → `scripts/s1/inference/s1_config.py`。

单位约定：角度 rad｜时长 s｜速度 rad/s（夹爪 m/s）｜力 N｜百分比 %｜频率 Hz
优先级：**CLI 显式 > 机型文件 > base.toml > 脚本内置默认（BUILTIN）**
（机型文件经 `include = "base.toml"` 继承 base，递归解析、按节深合并：
机型同名键覆盖，未写的键从 base 补齐。`--exec` 真实运动永不进配置。）

---

## base.toml（公共基座，机型无关）

被 g1.toml / s1.toml 继承。只放跨机型红线与语义默认；机型覆盖在本机文件写同名键。
⚠ 红线类键（cache_frames/tier）改值须同步 g1_config.py BUILTIN 并在机型文件写
本机覆盖更安全（base 是共用的）。

### [loop]

- `cache_frames = 1` — K/V 时序复用周期：1=每帧全量（默认，恒定）。**2 已判死**
  （9/30 闭环 A/B+结构判读）：state 进 prompt → 每轮 set_prompt 重置前缀计数，
  永远全量跑=纯空转；且绕过重置=模型拿陈旧本体状态规划，比陈旧视觉更糟。勿再试
- `chunk_mode = "track"` — chunk 消费模式语义默认：track（追踪式）/ settle（停走
  旧行为）/ traj（PVT，已封存慎用）
- `traj_dt = 0.1` — traj 模式轨迹点周期，s/点（0.033=采集原速 30fps）

### [replay]

- `chunk_mode = "track"` / `traj_dt = 0.1` — 同 [loop] 语义

### [gripper]

- `enabled = true` — 日常默认开；显式关：命令行 `--no-grip` 或机型文件改 false

### [inference]

- `tier = "bf16"` — 量化档红线：bf16 / int8_enc / int8_full。2026-09-23 实证
  （tf_matrix 三档 teacher-forced）：INT8 两档均毁动作质量（块均 cos 0.15/0.27
  vs bf16 0.98，夹爪输出 8~21% 垃圾值），动作质量必须 bf16，延迟代价 ~+90ms
- `ctrl_hz = 30.0` — 控制频率，Hz（=数据集 fps；chunk 窗口=horizon÷30，50 步=1667 ms）

---

## g1.toml（G1 echo 机）

run_g1_execute / run_g1_loop / run_g1_inference / g1_pose_warmup + run_g1_loop_traj
（[lerobot] 档）共享。改完保存即生效；脚本启动会打印实际覆盖了哪些键。

### include

- `include = "base.toml"` — 继承公共基座。以下键已上收 base（值与上收前一致，
  行为不变）：[loop].cache_frames/chunk_mode/traj_dt、[replay].chunk_mode/traj_dt、
  [gripper].enabled、[inference].tier/ctrl_hz。需本机覆盖时在 g1.toml 写同名键
  （深合并机型优先）。

### [run]

- `ckpt` — 部署目录（g1_ckpt_prep 产物；norm_stats/manifest 从这里读，warmup 等
  脚本直接读 `<ckpt>/norm_stats.json`）。⚠ 各机产物目录名不同：
  - 本机（第三台）= `pi05_g1_onlypick_deploy`（pi05_g1_place/040000 的包装，
    2026-09-29 norm_align_check 全绿）
  - echo 机 = `pi05_g1_ft`（2026-09-23/24 全部真机验证用它）
  - 另一设备 = `pi05_g1_deploy`——各机以本文件为准
  - 当前=pick 任务·在役 only_pick（2026-10-15 晚切回：B 单任务 place 测试通过，
    回 pickplace 双任务 A/B）。pick 闭环必带 `--grip-state-cmd`（10-05/10-08
    两次应验）
- **place·B 三键存档**（2026-10-15 单任务测试通过销案；A/B 全流程走 ab_test 编排器，
  B 侧不依赖本文件）：ckpt=`pi05_g1_sft1012_dropout20_deploy` + 下存 place 句 +
  place pose（33% 持物起始）；必用 ab_test B loop 且带 `--no-head-crop`——sft_1012
  分任务图像处理（10-15 同事确认：pick 训练=头裁剪、place 训练=原样 letterbox），
  13:18 全流程 place 相 R 爪 25 轮不放已破案=place 相错吃裁剪图（--no-head-crop
  后单任务 place 即通过）；place 闭环不带 `--grip-state-cmd`（33% 持物起步，喂
  指令值与训练分布相反——10-12 判读）
- **可切回存档**：
  - place 任务（10-12 复验线）：ckpt=`pi05_g1_place_deploy` + place 句 +
    `pi05_g1_place_deploy/episode_start_task0.json`（33% 持物起始语义）。
    ⚠ 持物物理 place 复验挂着（全天空爪排练的空爪疑云未销案）。⚠ place 闭环不带
    `--grip-state-cmd`（33% 持物起步，滞后窗内回读恰好是对的，喂指令值反而与
    训练分布相反——10-12 判读）
  - pick 注：该 ckpt action stats 为绝对角量级（前两代=delta 量级）——已判明系
    训练框架把 stats 取样挪到 relative 转换之前，targets 仍 delta（10-08 只读探针：
    首步臂维全部毫弧度级增量），部署链路 BASE_ARM+delta 语义不变。
    （换装注：用户重训 0930_pick_place_all_sft_pi05_relative，QUANTILES，
    norm_align_check 全绿 往返 6.2e-06；起始位姿/包络沿用 pick 工位件。）
  - 旧 pick 权重（pi05_g1_040000）：ckpt=`pi05_g1_pick_deploy`，句/位姿同 pick 存档
- `prompt` — 必须是训练 tasks.parquet 里的原句：
  - pick：`"Left arm pick up A. Right arm pick up A."`
  - place 任务句（place·B 存档，2026-10-15 单任务 place 真机验证可用）：
    `"Left arm places A in the top-left corner. Right arm places A in the top-left corner."`
  - ⚠ B（sft_1012）两串训练原句待与同事核对（挂账降级：pick 句 13:18 抓取成功 +
    place 句 10-15 单任务放爪成功，真机行为均已背书现用句）

### [warmup]

- `speed = 0.15` — 臂/头关节速度，rad/s（腿固定 0.2 rad/s 不在此调）
- `skip_zero = true` — 2026-10-12 起默认跳过段①零位（move_whole_body_joint_zero
  走规划器+碰撞检查，大偏移姿态常内部 TIMEOUT 臂停中途，9-23 实录；段② 关节直控
  不经规划器）。折叠/收拢等大偏移姿态需零位时命令行 `--no-skip-zero` 显式开回
- `skip_leg = false` — true=跳过段②b 躯干/腿对齐
- `pose_file` — 目标位姿文件（g1_pose_extract.py 从数据集起始帧生成的 23 维中位；
  优先级 `--pose-file` > 这里 > 部署目录 episode_start_task0.json 零配置发现）。
  手调初始位姿：直接改 json 的 start_pose，或生成变体文件换这一行指向。
  - pick 任务起始（0% 闭爪，2026-10-15 切回）
  - place 任务存档（33% 持物语义；物理位姿，各权重通用）：
    `/home/galbot/holy/models/pi05_g1_place_deploy/episode_start_task0.json`

### [execute]（run_g1_execute 3 步 smoke）

- `steps = 3` — 执行 chunk 前 K 步，步（≤10）
- `delta_max = 0.05` — 每步相对当前读数限幅，rad/步
- `speed = 0.15` — 关节速度上限，rad/s

### [loop]（run_g1_loop.py 闭环唯一入口；=2026-10-07 工作点 v3，前置=--nav-suspend；
legacy/run_g1_loop_stale.py（原 A 脚本，存档）兼容同配置但不识 --nav-suspend。
命名对照见 docs/lerobot-alignment.md）

- `rounds = 200` — 推理→执行循环轮数。双臂 place 预算：spc=20 时代实测 52-60 轮
  （9/30 判别跑）；v3 实测落盒 ~27 轮（t+10.0s，空爪纪录）→观察跑 60，200 留余量。
  q 停纪律：R 落盒才停，L 落盒勿停（双臂严格串行）
- `n_action_steps = 25` — 每轮执行 chunk 前 K 步（lerobot 术语，旧名
  steps_per_round）。速度律：臂速÷原速=n÷(30×pace×div) → 25/0.35/1.5 ≈ 1.59×
  原速（工作点 v3，10-07）；v2=25/0.38/1.65 ≈ 1.33×（10-04 定案，落盒 14.0-14.5s
  纪录）。25 把 50 步 chunk 整除成 2 轮/块（20 会留 10 步尾巴轮）；反例 10-07：
  15/(30×0.35×1.5)=0.95×，落盒拖到 78 轮 27.8s+——本参数是速度律分子，
  往下调=交回结构杠杆
- `steps_per_command = 25` — 合步：一条 SDK 指令跨 K 个 chunk 步（=n_action_steps，
  整轮一条平滑轮廓；合步不跨 chunk）
- `delta_max = 0.3` — 每步限幅，rad/步（工作点典型步距 3-10 mrad，0.3 只兜快相位削顶）
- `speed = 1.0` — 关节速度上限，rad/s（0.25 会削工作点快相位，9/30 实测 1.0）
- `pace = 0.35` — 配速窗口，s。v3：nav-suspend 下水位≈0.34-0.35（推理 329+取图
  +开销），0.35 实测轮耗时 p50 356ms、hold 窗=0（两跑 38+38 轮）。0.34 以下勿入=
  贴水崖边，偶发抖动即回流 hold 窗（10-04 的「0.35-0.43 墙钟相同」死区会换水位
  重演）。旧 0.38（v2）与水位 ~0.42 时代结论见 git 历史
- `pace_div = 1.5` — 配速系数。v2 时代 div 饱和三档零差是「轮时间钉在水位」下的
  结论；v3 pace 活了 div 才开始有意义。1.5 实测：落盒 t+10.0s 纪录，代价=导程
  残差 p50 79/max 283 mrad、8/37 段≥100（v2 1.33× 时 p50 30-40）——臂持续吃
  滞后，持物复验前保留观察。div 兼覆盖率 1/div 与滞后滤波
- `near_div = 1.85` — 近距阻尼：导程<near_gap 时配速系数改用此值——单调几何收敛
  （永不过冲）+滤模型放置位犹豫摆幅。2026-10-12 用户真机定案 1.85：0=关闭实测
  抓取飘逸（阻尼的过冲防护是真需求）；旧 2 有效但偏滞。1.85 每窗走导程 54%
  （2=50%），近区臂速 +8%。9/30 L 释放段真机验证：干净衰减进释放、无振荡
- `near_gap = 0.06` — 近距阻尼触发导程，rad（60 mrad）
- `near_bypass = 15` — 抓取事件（任一爪开→合穿越）后近阻尼旁路轮数：L 抓住后的
  返回/后撤段强制全速（ep0 后撤窗 ~4s≈11 轮@v3，15 留余量），到期自动交还常规
  判定；place 持物接近放置段的阻尼不受影响（2026-10-12，用户需求「抓住后快点
  推出阻尼」；0=关闭）
- `near_n = 0` — 近窄轮（0=只动配速不动步宽）：近阻尼触发时本轮配额/指令宽度
  收缩为 N 步（spc 联动=min(spc,N)，与 near_div 同窗生效，每轮轮首重置、退出
  近态自动回全宽）——每轮吃最新观测重规划的短导程，目标链贴臂无滞后税，代价=
  时间线变慢 ~n/N。⚠ spc15 工作点近态占大头（10-10 实测 118/131 轮），开它
  ≈全程慢放；更适合 v3 型快巡航做末段精刹（10-13 新增）
- `near_exit = 0` — 近态滞回退出阈值 rad（0=2×near_gap=0.12）：进态用 near_gap、
  退态用本值。10-13 首跑实录：单阈值时接近段 25 步增量在 60 mrad 两侧逐轮翻转=
  窄↔宽速度方波往复摆动（轮 9-21 完美交替 13 轮，loop_20261013_100407），滞回后
  整段稳定驻留近态
- `max_excursion = 3.0` — 偏离起始位护栏，rad，任一关节超限即停。2026-09-23 按
  数据集重标：199 轨合法抓取全程包络 max 2.785（中位 1.17），旧值 0.25 是语义
  测试期防漂移值，真任务 100% 误触；3.0 仍兜住失控漂移
- `settle = false` — true=停走（旧行为）；false=追踪式（v4 半程配速）
- `settle_frac = 0.5` — settle 模式换目标阈值，比例（追踪式已不用，保留兼容）
- `switch_dist = 0.06` — 【追踪式 v4 起不再使用，保留兼容】旧提前重定向阈值，rad

### [replay]（run_g1_replay 数据集影子回放，与 loop 解耦）

- `speed = 0.15` — 关节速度上限，rad/s。按 ep0 增量分布定标（2026-09-24）：每
  控制步最忙关节位移 p95=0.147，÷0.75s 自然窗口≈0.2，取 0.15 → 90% 步窗口内
  自然完成，全程无满速冲刺
- `pace = 0.95` — 节拍窗口，s：目标前视 6 帧、速度=导程÷(2×窗口) 半程配速，每窗
  只走一半导程→臂恒在途永不到点；窗口自发令前起算，推理重叠在内（2026-09-24 v4，
  治「一顿一顿」；外部方案根因 A/B 的 SDK 等效实现；速度下限 0.02 rad/s 内置）
- `catch_timeout = 8.0` — 到位确认超时，s（超时警告推进。轨迹锁定，数据集自动慢放）

### [gripper]（execute/loop 的 --grip、warmup 的 --grip 共用）

- `speed = 0.15` — 夹爪线速度，m/s。0.05 判慢（2026-09-30）：数据集释放是 3 帧快开
  （0.1s），0.05 m/s 把 80mm 开行程拖成 1.6s=每爪白扔 ~1.5s；0.15 开行程 0.53s。
  place 任务闭爪只在空爪（释放后回闭），无抓物冲击风险
- `effort = 30` — 夹爪力矩，N
- `chg = 2.0` — 重发变化阈值，%（0~100% 语义；变化小于它不重发）

### [inference]（run_g1_inference 只读推理）

- `rounds = 10` — 连续取图+推理轮数，轮
- `hold = 10` — 冻结帧纯推理次数，次

### [lerobot]（run_g1_loop_traj.py 专用档；2026-10-21 用户定档=traj 标准版·lerobot
对齐版）

只给 traj 脚本消费，不与 [loop]/[run] 共享以免互劫。标准跑缩到一条命令：
`run_g1_loop_traj.py --exec`（cli > 本档 > BUILTIN 三态，逐项覆盖示例见 USAGE §3.8）。
与同事 infer_policy 栈逐项对齐：爪=关节流（tfs=0 关节路径，set_gripper_command
端点起步定律不适用）、skip_install=skip_frames、seam_overlap_alpha=weighted_average
（0.7=0.3 旧+0.7 新）、ema_alpha=action_filter（dim23 全维单滤镜，爪维默认跟随）。
⚠ ckpt 耦合：rtc_horizon/head_crop 只对 training_rtc_d10 且 pick 相合法（place
训练无裁剪=place 相带 `--no-head-crop`；非 RTC 训练 ckpt 开引导=拉弯 chunk 伸歪，
10-16 定罪——脚本有 ckpt 名守卫提示）。

- `ckpt` — traj 版部署目录（`pi05_g1_training_rtc_d10_deploy`）
- `prompt` — pick 训练原句（同 [run].prompt）
- `rounds = 200` — 轮
- `execute_actions_per_chunk = 0` — 0=换块即取新计划（水位 0；新鲜度是接缝第一
  杠杆）；同事同名键
- `skip_frames = true` — 换块跳帧安装（同事 rtc_controller 同名参数）；反关
  `--no-skip-frames`〔CLI 仍收旧名 `--skip-install`〕
- `aggregate_fn = "weighted_average"` — 换块融合函数（上游 lerobot
  AGGREGATE_FUNCTIONS 注册表官方默认：0.3 旧+0.7 新固定 λ；可填
  latest_only/average/conservative；连续 α 覆盖=CLI `--fusion-alpha`）
  〔旧键 fusion_alpha/seam_overlap_alpha 已并入〕
- `cmd_every = 1` — 纯流式直发（本脚本扩展，同事无合步概念）
- `filter_alpha = 0.3` — 行目标 EMA（同事 action_filter.lowpass.alpha 同名；dim23
  全维；爪维默认跟随）〔旧名 `--ema-alpha`〕
- `grip_state_cmd = true` — state 爪维喂指令值（数据集语义；忘带=R 爪死 0）；反关
  `--no-grip-state-cmd`
- `max_joint_delta_per_step = 0.05` — rad/步（同事 control 段同名键同值；对原始
  增量 0.00% 截断=封版）〔旧名 `--delta-max`〕
- `burst_reserve_ms = 0.0` — 纯流式无突发预算
- `nav_suspend = true` — 闭环期搁置导航栈 7 进程（醒着 +60ms 税）；反关
  `--no-nav-suspend`
- `execution_horizon = 10` — 前缀引导窗口（同事 rtc.execution_horizon 同名；
  trained-RTC 权重专属；0=关）〔旧名 `--rtc-horizon`〕
- `head_crop = true` — 头图裁剪放大（sft_1012 训练同款；place 相勿带）；反关
  `--no-head-crop`

---

## s1.toml（S1 机）

两个读者：run_s1_loop.py（适配器版，内联预扫描只取它认识的键）与
run_s1_loop_traj.py（G1 traj 直移植版，s1_config 全量三态回填）。键名与 G1
config/g1.toml [lerobot] 对齐体系（docs/lerobot-alignment.md）。顶层键=CLI dest 名；
CLI 显式传参覆盖 toml；文件不存在则全用内置默认（s1_config.BUILTIN 镜像本文件）。

- `policy = "pi05"` — 权重族（另有 fineart_vla_s1）
- `ckpt` — 部署目录（现役=S1 pi05 工作点 010000；换权重改这里 + 同步 prompt）
- `prompt = "test"` — 训练 task 字符串（tasks.parquet 全库唯一；in-distribution）。
  010000 系的 task 原句；换 ckpt 必须同步换句（串味=输入侧 OOD）
- `rounds = 200` — 换块次数
- `ctrl_hz = 30.0` — 行节拍（traj 脚本 dest=fps；勿降速=时间维 OOD）
- `execute_actions_per_chunk = 0` — 水位=预取触发阈值（G1 traj 同名语义）：0=换块
  即预取（本块第 0 步下发后立即后台起跑下一块推理，块长≈推理时延）；N=消费到
  第 K 步起跑。换块=推理落地即整块换入弃尾；星饿超 starve-limit（CLI，默认 2.0s）停环
- `frames_per_row = 1` — 行内插值帧数（10-30 五角闭环定案=1 现役）：单点也带
  tfs=T 斜坡时间轴，真机静（五角：①单点tfs0响/③全零tfs响/②R2fr8静/④R1fr2静/
  ⑤R1fr1静——时间轴存在性=唯一必要条件，点数/窗长/合批全非自变量）。fr1=无插值
  最简、目标最新鲜；fr2~8=样条弧线备档（块内见「折线感」时升档）
- `rows_per_cmd = 1` — 跨行攒批行数 R（10-30 定案=1 现役）：R=1 每拍一包（本拍帧+
  时间轴）；R>1 攒 R 拍并一包（窗口 R×tick）——真机 R1/R2 均验静，取最简。
  爪流/warm/复位不受此键影响
- `max_joint_delta_per_step = 0.05` — rad/步（同事 control 段同名键同值；对原始
  增量 0.00% 截断=封版）
- `filter_alpha = 0.1` — 行目标 EMA（同事 action_filter.lowpass.alpha 同名）：
  α=新样本权重；S1 初档 0.1（用户定案 2026-10-28；G1 现役 0.3，首跑后可 A/B）
- `grip_velocity = 0.05` — m/s 爪速度帽（pyi：爪维 velocity/effort 生效）
- `grip_effort = 10` — 爪 effort（同事同款）
- `skip_frames = true` — 换块跳帧安装（水位 0 的官配对）
- `aggregate_fn = "weighted_average"` — 换块融合（真机 A/B 定案 10-30）：
  weighted_average=混接 crossfade 0.3旧/0.7新 + EMA 双层【现役】——latest_only
  （缝只留 EMA 单层，10-30 午间试过）真机用户判「没有之前的好」，判退；双层胜
  单层，缝上的旧流惯性项要留
- `cmd_every = 1` — 纯流式直发
- `burst_reserve_ms = 0.0` — 纯流式无突发预算
- `cache_frames = 1` — 2 已判死（G1 9/30 实录，见 base.toml [loop]）
- `max_excursion = 3.0` — rad 漂移护栏
- `grip_state_cmd = false` — state 爪维喂实时回读（SDK 爪回读滞后未测，首跑专项
  核查；G1 定档 true 不照抄）
- `nav_suspend = false` — S1 无导航栈，旗标 no-op（兼容档键）
- `execution_horizon = 10` — RTC 引导窗（11-12 定档）：在役 ckpt b3f637a6_010000
  =RTC 训练款（train_config rtc_training_max_delay=15，与 030000 同 run），推理
  必带 10（训练 15 拍、推理 p50 ~10 拍域内）。换非 RTC 权重须改回 0。
  注：ckpt 目录名无 "rtc" 字样，启动会打 ⚠ 命名提醒=已知误报（纯 print 不拦，
  010000 实为 RTC 款，11-02 train_config 实锤）
- `head_crop = false` — S1 训练口径=4:3 letterbox 全幅
- `dump_frames = false` — 每次推理把三路 letterbox224 后的模型实际输入图（处理图，
  非原图）落盘：`<目录>/<推理时刻>/` 布局，每次推理一个时间戳子目录
  （YYYYMMDD_HHMMSS_mmm），内为各视图 png。诊断黑帧/冻结/图像失配用；写盘在
  推理后台线程不占控制节拍；磁盘 ~0.4MB/推理。CLI `--dump-frames` 同义（优先）
- `dump_frames_dir = ""` — 帧落盘根目录；空=默认 `<仓库>/logs/frames_traj_<启动ts>/`
  （与日志同时间戳）；支持 `~`（脚本 expanduser 展开）。配置目录是**运行级父
  目录**：每跑一次脚本在其中建一个运行时间戳子目录，内再按推理时刻分文件夹
  （`<根>/<运行ts>/<推理ts>/视图.png`），多次运行互不混淆。CLI
  `--dump-frames-dir` 同义（优先）

### G1 [lerobot] 键的 S1 判读（无对应=刻意不带，非遗漏）

- `subtask_every` — fineart System 2 降频键（适配器版语义=每 N 轮；traj 版同键名
  顶层可写，语义=每 N 块 re-plan；traj 版开 System 2 须配 subtask_goal，11-10）
- `live_frames` — 适配器版合成图开关；traj 版取图即真实相机（冻结守卫常开），
  无此概念
- G1 的 `execution_horizon = 0` 判读：S1 在役 ckpt 是 RTC 训练款故=10（见上）

### [warm_pose]（warm 就位/归位姿态覆盖，工作人员自配）

缺省（整段不写）= policies/base.py 烘档 S1_HOME_POSE（clean_ready_224_1028
47 集首帧逐关节中位，in-distribution 起点）。**当前在役 = pick_pre**
（scripts/s1/pose/poses.yaml 同款：左爪 50mm/右爪全闭的不对称就位）。
换任务/换数据集时用提取脚本重生成再贴进来（输出已按跨集中位+散布报告核过；
配方与烘档同款可复算对照）：

```bash
~/miniforge3/envs/lerobot_cpu/bin/python \
  ~/holy/scripts/tools/warm_pose_from_dataset.py --dataset ~/datasets/<数据集>
```

- 设置任一键只覆盖对应组，未列的键沿用烘档。生效核对=traj 启动打印
  `[warm] 姿态覆盖 config/s1.toml [warm_pose]: [...]`
- `grip_width_m = [左宽 m, 右宽 m]` — poses.yaml `grippers` 同序，双爪不对称
  时用（低于行程下限 7mm 的值钳到全闭）；配了它则忽略 `grip_pct`
- `grip_pct` — 双爪同宽的百分比口径（0-100，线性换算宽度米）
- 跳过就位（人工/姿态工具已就位）：CLI `--skip-warm`（不影响跑完归位，
  归位目标同为 warm_pose）
