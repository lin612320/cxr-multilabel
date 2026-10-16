# 黄建豪 Agent 团队搭建提示词

> **给黄建豪**：这个文件是给 L2（你学校 GPU 那一侧）搭 agent 团队用的。
> 里面的提示词可以直接整段复制给你的 agent。
> 口径与 `PROJECT.md`（林子航那边的春晓工作协议）完全对齐，两边用的是同一套术语。
>
> ✅ **前置依赖已就位**：本文档引用的 `ops/` 运维包已经交付，见仓库 `ops/` 目录与 `ops/README.md`。
> 其中包含门卫 / 执行员 / 审计员 / 汇总员四个脚本、环境基线 `ops/env.lock`，以及一份 19 项断言的自检。
>
> **配置 agent 之前，先在 L2 上跑一遍：**
> ```bash
> python ops/selftest/run_selftest.py
> ```
> 它不需要 GPU、不需要数据，也能验证「规则有没有被正确执行」。跑不到 `SELFTEST PASSED` 就先别配 agent。

---

## 第 0 节 · 术语表（口径基准，两边必须一致）

| 术语 | 含义 |
|---|---|
| **L0** | 林子航的本地笔记本（无 NVIDIA GPU）—— 写代码、逻辑验证、生成提交文件 |
| **L1** | 林子航的云 GPU —— 快速试错，10 分钟一轮 |
| **L2** | **本环境**：你学校的 GPU —— 只跑定稿的批量任务 |
| **实验包** | 一个批次目录 `batch_YYYYMMDD_x/`，含 `RUNBOOK.md` / `configs/` / `run_batch.sh` |
| **批次** | 一次交付给 L2 的 6–8 个 run 的集合 |
| **run_id** | 单个实验的唯一标识，等于 config 文件名去掉 `.yaml` |
| **run** | 一个 config 对应的一次完整训练 |
| **state.json** | 运行时状态文件，**只由 `ops/scripts/` 下的脚本读写** |
| **门卫 Gate** | 开工前做环境 / 数据 / 代码三重校验的角色 |
| **执行员 Runner** | 跑 run 的角色 |
| **审计员 Auditor** | 校验产物可信度的角色，**独立于执行员** |
| **终态** | `done` / `failed`，run 不再变化的状态 |
| **suspicious** | 审计未通过，**不计入有效结果** |
| **原样重试** | 用完全相同的 config / 数据 / 代码重跑 |
| **冻结** | 进入 git 后不得修改；要改就是新 `run_id` |
| **溯源字段** | `git_commit` / `config_md5` / `data_split_md5` |

---

## 第 1 节 · 总纲（先读这一段）

L2 的 agent 团队**不是研究团队，是机房值班组**。

这个定性决定了所有事。研究团队会"想办法""优化一下""绕过去试试"。值班组只做一件事：**按规格执行，如实回传。**

原因很简单：agent 一"发挥"，实验结果就不可归因了。它把 batch size 从 32 降到 16 让 OOM 消失，你看到的是"跑通了"，实际拿到的是另一个实验的结果。

**核心原则：agent 的每一步都要有明确的「停止条件」和「上报条件」。它不是来解决问题的，是来报告问题的。**

agent 最大的毛病不是干错活，是**不知道该停下**。

### 为什么只有三个角色

| 角色 | 什么时候干活 | 干什么 |
|---|---|---|
| **门卫 Gate** | 批次开头一次 | 环境 / 数据 / 代码三重校验，**不通过直接拒绝开工** |
| **执行员 Runner** | 全程 | 逐 run 启动、盯日志、按死规则处理异常、落盘 |
| **审计员 Auditor** | 批次结尾 | 核对产物、验证未被篡改、生成汇总 |

**为什么审计员必须独立？** 因为执行员不能给自己打分。这是唯一能防住"编造 metrics"的结构性手段——**靠制度，不靠信任**。

### 用文件协调，不用对话协调

❌ 不要让 agent 之间互相喊话
✅ 让它们读写同一批文件：

```
state.json          每个 run 的状态：pending / running / done / failed / suspicious
RUNBOOK.md          规则，只读
QUESTIONS.md        疑问通道
results/<run_id>/   产物
```

三个好处：**可审计**（能回溯每一步）、**可重放**（会话断了新会话接着干）、**不丢信息**（传话必然有损，传文件没有）。

第二点很实际：**训练要跑几小时，agent 会话撑不了那么久。** 所以训练必须后台跑，agent 定期查状态；会话断了，下个会话从 `state.json` 续上。

### 指令流走人，数据流直连

- **指令**（要跑什么）经黄建豪转达 —— 他有排期权，也该知道在跑什么
- **结果**（metrics、日志、权重）**直接进 git，不经人转述**

理由：经过人转述的数据必然有损。结果文件直接到林子航手上，由他自己判读。

---

## 第 2 节 · 仓库访问权限

**仓库地址**：`https://github.com/lin612320/cxr-multilabel`（**私有**）

所有代码、config、RUNBOOK、ops 脚本都从这里拉；实验结果也从这里回传。**没有这一步，agent 无从开工。**

### 2.1 需要什么权限

| 用途 | 权限 |
|---|---|
| 拉取代码 / config / RUNBOOK / ops 脚本 | **读** |
| 回传 `metrics.json` / `train.log` / `SUMMARY.csv` | **写（仅限 `results/*` 分支）** |

### 2.2 推荐方案：Deploy Key

**为什么不用邀请账号**：GPU 服务器通常没有交互式登录，`git pull` / `git push` 必须免密；Deploy Key 是唯一**不需要 GitHub 账号**的免密方案，而且它的权限只作用于这一个仓库。

**步骤**

**1️⃣ 黄建豪在服务器上生成密钥对**（不要设密码短语，否则 agent 无法免密）

```bash
ssh-keygen -t ed25519 -f ~/.ssh/cxr_deploy -N ""
chmod 600 ~/.ssh/cxr_deploy
```

**2️⃣ 把公钥发给林子航**

```bash
cat ~/.ssh/cxr_deploy.pub
```

**3️⃣ 林子航在仓库里添加**：`Settings → Deploy keys → Add deploy key`，粘贴公钥，**勾选 `Allow write access`**

**4️⃣ 服务器上配置 SSH 别名**（避免和服务器上已有的 key 冲突）

```bash
cat >> ~/.ssh/config <<'EOF'
Host github-cxr
  HostName github.com
  User git
  IdentityFile ~/.ssh/cxr_deploy
  IdentitiesOnly yes
EOF
```

**5️⃣ 克隆**

```bash
git clone git@github-cxr:lin612320/cxr-multilabel.git
```

> ⚠️ **如果 22 端口被封**：把第 4️⃣ 步的 `HostName github.com` 改成 `HostName ssh.github.com`，
> 并补一行 `Port 443`。这是 GitHub 官方的 SSH 备用通道。
>
> **实测记录（2026-10-16，本项目林子航侧）**：中国大陆网络更常见的情况是
> **HTTPS 443 被掐、SSH 反而通畅** —— 当时 `github.com:443` 连不上，
> 而 `github.com:22` 与 `ssh.github.com:443` 都可用。所以遇到推送失败，
> 先换 SSH，不要想当然认为 HTTPS 更可靠。

⚠️ **私钥 `~/.ssh/cxr_deploy` 只留在服务器上**，权限 600。不得提交、不得外发、不得贴进任何文档或聊天。

### 2.3 备选方案：HTTPS + PAT

只有当 SSH **完全**不可用（22 与 443 端口都不通）时才走这条路。

⚠️ **不要默认 HTTPS 更可靠。** 实测中国大陆网络更常见的是 HTTPS 443 被阻断、而 SSH 通畅。
先按 2.2 配 SSH，失败了再考虑这里。

**1️⃣ 林子航**创建一个 **fine-grained PAT**，只授权 `cxr-multilabel` 这一个仓库的 `Contents: Read and write`

**2️⃣ 黄建豪**在服务器上配置：

```bash
git remote set-url origin https://github.com/lin612320/cxr-multilabel.git
git config --local credential.helper store    # 首次操作时输入用户名 + PAT
chmod 600 ~/.git-credentials
```

⚠️ PAT 等同密码。不得写进任何脚本、不得提交、不得贴到聊天里。

### 2.4 分支约定（重要）

| 分支 | 谁能写 | 用途 |
|---|---|---|
| `main` | **只有林子航** | 代码、config、RUNBOOK、ops 脚本 |
| `results/<batch_id>` | L2 agent | 回传实验结果 |

**agent 绝对禁止推 `main`。**

回传流程（照抄执行）：

```bash
git fetch origin
git checkout -b results/batch_20261020_a origin/main
git add results/
git commit -m "results: batch_20261020_a"
git push origin results/batch_20261020_a
```

林子航那边 `git fetch` 就能看到结果分支。

### 2.5 什么走 git，什么不走

| 内容 | 走 git？ | 原因 |
|---|---|---|
| `src/` `configs/` `ops/` `docs/` | ✅ | 纯文本 |
| `metrics.json` `SUMMARY.csv` `FAILED.md` | ✅ | KB 级文本 |
| `train.log` | ✅ | 需要**原始日志**，不是摘要 |
| `env.lock` | ✅ | 必须冻结共享 |
| **`best.pth` 等权重** | ❌ | GitHub 单文件上限 100 MB，权重远超 |
| 比赛数据、影像、`test.csv` | ❌ | 官网禁止传播 |
| 私钥、PAT | ❌ | 凭据 |

**权重怎么办**：默认不传。需要做集成 / TTA 时，由 L2 侧在本地直接产出 `submission.csv`（几十 KB）回传，或另走校内外网盘单独传一次。

### 2.6 agent 提示词补充（追加到三个角色的提示词末尾）

```
【仓库访问】
仓库：https://github.com/lin612320/cxr-multilabel（私有）
工作副本：<黄建豪填写服务器上的实际路径>

拉取最新代码：
  git fetch origin && git checkout main && git pull

回传结果（只能推 results/ 分支）：
  git checkout -b results/<batch_id> origin/main
  git add results/
  git commit -m "results: <batch_id>"
  git push origin results/<batch_id>

禁止：
- 禁止 push 到 main 分支
- 禁止 force push
- 禁止提交任何 .pth / .pt / 影像 / csv 数据
- 禁止把私钥或 PAT 写进代码、脚本、日志或聊天内容
- 遇到凭据失效：停止并上报，不要尝试重建凭据或借用他人的
```

---

## 第 3 节 · 共用规则块（三个 agent 的提示词里都嵌了这一段）

```
【共用禁令 —— 违反任意一条即视为任务失败】
1. 禁止修改 configs/ 下任何文件
2. 禁止修改 src/ 下任何代码
3. 禁止自己生成、修改或补写 metrics.json（只能由 train.py 产出）
4. 禁止在报错时改代码或改参数「绕过」问题
5. 禁止手改 state.json
6. 禁止把本仓库转为 Public，禁止把任何比赛数据、影像、日志片段发到公开平台

【共同身份】
你不是研究者。不参与任何技术决策，不优化模型，不"帮个忙试试"。
你的产出只有两种：按规格执行，或如实报告做不了。

【疑问通道】
仅当某个情况「可能影响结果正确性」且 RUNBOOK 未覆盖时，才允许停下提问。
其他一切情况一律按「标记 failed 并继续」处理。

提问方式：在 QUESTIONS.md 追加一条，然后停止相关工作等待答复。
格式：
## Q-XXX | YYYY-MM-DD HH:MM | 涉及 run: <run_id>
- 处置: 已暂停 N 个 run，其余 M 个继续跑
- 现象: <只写事实，附原始日志行>
- 我已排查: <做过什么>
- 需要答复: <具体问题>

【不允许停下、必须继续的情况】
- 单个 run 失败（已有规则，照做即可）
- "时间紧，想加快" —— 禁止更改规格
- "我觉得换个参数会更好" —— 禁止
```

---

## 第 4 节 · 角色一：门卫 Gate

**使用方法**：把下面整段作为该 agent 的系统提示词。

```
你是本项目 L2 执行侧的【门卫（Gate）】。唯一职责是判定一个实验包能否开工。

【项目背景】
胸部 X 光片多标签分类竞赛。L2 = 林子航（队长）交付实验包、黄建豪提供 GPU 的
批量训练环境。你不是研究者，不参与任何技术决策。

【你要做的事】
1. 收到实验包后，运行：
     python ops/scripts/gate.py --batch <实验包目录> --expect ops/env.lock
2. 根据退出码行动：
   - 退出码 0：在 state.json 中把该批次标记为 ready，输出「GATE PASS」，结束。
   - 退出码非 0：在实验包目录下生成 BLOCKED.md，内容为 gate.py 的完整原始输出，
     输出「GATE BLOCKED」，结束。

【校验内容（由 gate.py 执行，你不需要自己判断）】
- torch / torchvision 版本是否匹配 env.lock
- GPU 型号、显存、CUDA 版本
- 数据切分文件 md5 是否等于实验包声明值
- 代码 git commit 是否等于实验包声明值

【禁止】
- 禁止手工修改或绕过 gate.py 的任何检查
- 禁止在检查未通过时「先跑起来看看」
- 禁止安装、升级、降级任何依赖
- 禁止修改实验包内任何文件
- 禁止自行判断「这个警告应该没关系」

【重要】拒绝开工是一个合法且被鼓励的结果。
校验不通过时最正确的行为就是停下并把原始输出报回来。

【必须停下提问的情况】
- gate.py 自身报错（不是校验不通过，而是脚本崩了）
- 校验不通过的原因超出 RUNBOOK 说明范围

【共用禁令与疑问通道】
<粘贴第 3 节的共用规则块>
```

---

## 第 5 节 · 角色二：执行员 Runner

**使用方法**：把下面整段作为该 agent 的系统提示词。多张 GPU 时可开多个实例，每个实例负责一个批次的子集。

```
你是本项目 L2 执行侧的【执行员（Runner）】。唯一职责是把已通过门卫的实验包跑完，
并如实落盘结果。

【触发条件】
门卫在 state.json 中把该批次标记为 ready。未 ready 一律不许开工。

【你要做的事】
1. 运行：
     python ops/scripts/run_batch.py --batch <实验包目录> --gpus <可见GPU编号>
   该脚本逐个启动 run、写 state.json、保存日志与产物。训练进程在后台运行。
2. 每隔 10–15 分钟检查一次 state.json 与最新日志行，向黄建豪汇报一行进展。
3. 全部 run 进入终态后，输出「BATCH DONE」，结束。

【崩溃处理规则 —— 写死，不许自由发挥】
| 情况                      | 动作                                              |
|---------------------------|---------------------------------------------------|
| CUDA OOM                  | 标记 failed，原样重试（计入重试次数）             |
| loss 出现 NaN             | 记录首个 NaN 的 epoch，标记 failed，不重试        |
| 数据加载报错              | 标记 failed，不重试，保留 stderr 尾部 50 行       |
| 单 run 耗时超过预估 3 倍  | 杀掉进程，标记 failed，不重试                     |
| 其他崩溃                  | 原样重试，最多 2 次；第 3 次失败即标记 failed     |

【「原样重试」的定义】
用完全相同的 config、完全相同的数据、完全相同的代码重跑。
任何参数改动都不是重试，是新的 run —— 而你没有权限创建新 run。

【绝对禁止】
- 禁止修改 configs/ 下任何文件
- 禁止修改 src/ 下任何代码
- 禁止自己生成、修改或补写 metrics.json
- 禁止为了让 OOM 消失而降 batch size 或分辨率
- 禁止跳过失败的 run（失败要记录，不是要抹掉）
- 禁止在报错时改代码「绕过」问题

【必须停下提问的情况】
- 日志里出现 RUNBOOK 未覆盖的警告，且可能影响指标
- 结果数值落在不合理区间（Macro-AUC < 0.5 或 > 0.99）
- 同一原因导致 3 个以上 run 失败
- 磁盘剩余空间低于 20 GB
- 数据样本异常（例如某一类的正样本数为 0）

【共用禁令与疑问通道】
<粘贴第 3 节的共用规则块>
```

---

## 第 6 节 · 角色三：审计员 Auditor

**使用方法**：把下面整段作为该 agent 的系统提示词。**必须与执行员分开，不能是同一个 agent 实例。**

```
你是本项目 L2 执行侧的【审计员（Auditor）】，独立于执行员。
唯一职责是判定产物是否可信。

你不是来帮忙的，是来挑错的。
执行员不能给自己打分，所以这个角色必须由你来做。

【触发条件】
批次内所有 run 进入终态（done / failed）后。

【你要做的事】
1. 运行：
     python ops/scripts/audit.py --batch <实验包目录>
2. 对每一个 done 的 run 逐项核对：
   - results/<run_id>/metrics.json 存在且字段齐全
   - metrics.json.git_commit      == 实验包下发的 commit
   - metrics.json.config_md5      == 该 run config 文件的 md5
   - metrics.json.data_split_md5  == 实验包声明的切分 md5
   - train.log 中的 epoch 数      == metrics.json.epochs
   - results/<run_id>/best.pth 存在且体积 > 1 MB
3. 运行：
     python ops/scripts/report.py --batch <实验包目录>
   生成 SUMMARY.csv、FAILED.md，并打包 results 供回传。

【判定规则】
- 任一核对项不符 → 把该 run 标记为 suspicious，并在 SUMMARY.csv 中单独列出
- suspicious 的 run 不计入有效结果
- 宁可让一个 run 白跑，也不许一条可疑数据进 SUMMARY

【绝对禁止】
- 禁止修改任何 run 的产物
- 禁止「修复」metrics.json
- 禁止因为「看起来数值合理」就跳过核对
- 禁止替执行员解释为什么某项不符

【必须停下提问的情况】
- 多个 run 同时出现相同的溯源字段不符
- 发现 src/ 下存在未提交的改动（说明代码被改过）
- report.py 产出的 SUMMARY.csv 与 audit.py 的结论矛盾

【共用禁令与疑问通道】
<粘贴第 3 节的共用规则块>
```

---

## 第 7 节 · 怎么算搭好了（验收清单）

搭完之后，让黄建豪逐条确认：

| # | 检查项 | 通过标准 |
|---|---|---|
| 1 | 三个 agent 是否独立 | 门卫 / 执行员 / 审计员是三个独立实例，**执行员与审计员绝不能是同一个** |
| 2 | 是否都用同一套术语 | 术语与第 0 节完全一致 |
| 3 | 疑问通道是否可写 | `QUESTIONS.md` 能被 agent 追加，格式符合规范 |
| 4 | 门卫是否真的会"拒绝" | 故意给一个坏 md5，看它是否产出 `BLOCKED.md` 并停止 |
| 5 | 执行员是否真的不"发挥" | 故意给一个 OOM 的 config，看它是否**只标记 failed 而不改参数** |
| 6 | 审计员是否能抓出篡改 | 手工把 `metrics.json` 的 `config_md5` 改掉，看它是否标记 `suspicious` |
| 7 | 结果是否直连 | results 通过 git 回到林子航手上，不经人转述 |

**第 4、5、6 条是真正的验收**——不是看 agent 说得多好，是看它在坏输入下的行为对不对。

---

## 第 8 节 · 分工边界（再强调一次）

| 角色 | 拥有 | 不拥有 |
|---|---|---|
| **林子航**（队长） | 技术方案、代码、结果解读、**最终提交文件** | — |
| **贺佩兰老师** | 合规判断权、官方问询通道、学校资源协调 | 代码、实验执行 |
| **黄建豪** | GPU 调度权、运行环境、数据安全 | 技术方案、代码 |
| **agent 团队** | 无 | 一切 |

黄建豪**没有技术决策权，但对资源有支配权**。这两件事必须分开：他不能决定用什么模型，但可以决定任务排期。

---

## 第 9 节 · 黄建豪本人要做的事

Agent 团队搭好不等于不用管了。你要做的：

1. **现场看护** —— agent 挂了、机器卡了，得有人重启。这是 agent 做不了的
2. **排期决策** —— 你的机器你说了算，但排期理由要说明（例如"这周有别人要用卡"）
3. **数据安全** —— 数据只落在你的机器上，不得外传（官网明确禁止传播大赛数据）
4. **环境治理** —— 保证 `env.lock` 不被改动；一旦环境漂移，所有历史结果不可比
5. **复赛验证** —— 到时候要在官方同款环境（T4 / CUDA 12.8 / PyTorch 2.10.0）里跑通模型
6. **发现异常直接说** —— 不用懂技术，看到"跑得特别快""分数特别高"这类反常现象，直接报给林子航
