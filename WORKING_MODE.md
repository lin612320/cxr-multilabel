# WORKING_MODE.md · 这个项目怎么协作（**开工前读，别再忘**）

> 建立于 2026-11-07。**建立原因**：我把交付通道记成了「打包发微信/放本地目录」，
> 结果两次任务书都没送到黄建豪手上（2026-11-07 的 `FEEDBACK_batch20261107b` 两连空跑），
> 而实际上通道一直是 **git 仓库**。这类东西不能靠记性。

---

## 1. 交付通道 = git 仓库。**不是** zip，**不是**微信，**不是**本地目录

| 角色 | 怎么拿东西 |
|---|---|
| **黄建豪**（集群执行方） | 在 `~/projects/cxr-multilabel` 上 `git pull --ff-only` |
| **我 / 林子航**（本地） | `git add` → `git commit` → `git push` |
| 黄建豪 回传结果 | `FEEDBACK_*.zip` 放进 `11.03作业/`（这条**是**用 zip 的，只有回传用） |

- 仓库：`github.com/lin612320/cxr-multilabel`，分支 `main`
- 集群侧 2026-11-07 的 HEAD 是 `5172181`

### ⚠️ 本地必定踩的坑：HTTPS 不通，必须走 SSH

```bash
# 第一次就要设成 SSH，否则 push 会 20 秒超时
git remote set-url origin git@github.com:lin612320/cxr-multilabel.git
```

实测（2026-11-07）：`github.com:443` 的 **git-over-HTTPS 连不上**（`git push` 直接 timeout），
但 **SSH 通**：`github.com:22` / `github.com:443` / `ssh.github.com:443` 三个都 `True`，
`ssh -T git@github.com` 返回 `Hi lin612320!`。
⇒ **看到 push 连不上，先看是不是还挂着 HTTPS remote，别去折腾代理。**

### ⚠️ 第二个坑：文件留成 untracked 就等于没交付

2026-11-07 两份任务书（`任务_换血+多件线上裁决`、`复盘_78.08不可复现`）在本地一直是 `??`，
从没 `git add` 过，所以集群「所有 ref 的历史里都没有这两个路径」。

**出件前必做**：`git status --short` 看一眼，凡是 `??` 而对方需要的，一律 add 进去。
**判定标准：黄建豪 `git pull` 之后能不能 `ls` 到它。**

### ✅ 本地有 bash：`D:\Git\bin\bash.exe`（2026-11-08 确认）

以前一直以为「本地没有 bash，`bash -n` 只能让执行方跑」——**这个借口作废**。
`C:\Windows\System32\bash.exe` 是 WSL 外壳（无发行版，必失败），但 Git for Windows
自带 MSYS bash：

```powershell
& "D:\Git\bin\bash.exe" -n ops/run_night2.sh   # rc=0 才算过
```

`HARD_CONSTRAINTS.md` §5.3 要求的 `bash -n` 从此**本地就能做**，推之前必须做过。

---

## 2. 目录约定（集群侧也是这套）

| 路径 | 放什么 |
|---|---|
| `ops/` | 任务书（`任务_*.md`）、作业单（`作业单_*.md`）、复盘、规则要点、诊断脚本 |
| `configs/` | 训练配置 yaml，**键名只许用 `src/train.py` 里 `cfg.get()` 真实存在的** |
| `src/` | 训练与评测代码 |
| `submit/code/` | **出件与认定用的代码**（`predict.py` / `utils.py` / `cost.py`） |
| `reports/` | 分析报告（不改代码，只给结论） |
| `11.03作业/` 等 `MM.DD作业/` | 每日交付与回传包 |

---

## 3. 任务书的写法（黄建豪 反馈里点名要的）

一份能跑的任务书必须自带这 6 样，缺一样他就会 BLOCKED：

1. 执行顺序（哪段先哪段后）
2. 逐条可回答的检查清单（不是"看一下现状"）
3. 汇报骨架（一行一个数）
4. **训练参数 + config 路径**，且键名必须能对上 `src/train.py`
5. 判据口径（哪个集、几类 macro、agg 是什么）
6. 参照物路径（参照 csv / npz / emit 入口）

**没有核实过的东西一律不写。** 他按"不写没核实的参数"这条停下是对的，不是他卡我。

---

## 4. 硬约束

见根目录 `HARD_CONSTRAINTS.md`（提交次数、体积、耗时、可复现口径、合规红线）。
两份冲突时以 `HARD_CONSTRAINTS.md` 为准。
