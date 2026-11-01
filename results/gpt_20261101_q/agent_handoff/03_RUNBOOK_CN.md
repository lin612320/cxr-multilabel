# 复现与交接操作

仓库：`/home/scc/pb24010438/projects/cxr-multilabel`；分支`results/gpt-20261029-a`；venv `/home/scc/pb24010438/projects/cxr-venv/bin/python`；cache `/home/scc/pb24010438/projects/cxr-cache/v1_320`；raw `/home/scc/pb24010438/projects/cxr-data/extracted/cxr_first`。原始训练数据留107，不在本Git交接里复制。

所有GPU/训练/大批推理走Slurm，单用户总资源GPU1/CPU4/mem16G，已用anode09 RTX5090。先实际squeue/回执/FINISHED/日志，禁止重复提交；sacct若为空不能当作独立完成证明。不要取消其他人的作业。旧超时/日期保护不应直接删除。

本聊天获准的远端操作渠道为107网页终端与文件管理，不换SSH/隐藏API。终端“Process exited”后输入不代表命令执行；须平台refresh重新连接、恢复cd并看到实际echo/prompt。CUA stale时reset后同browser2/tab1重新绑定；input36/37会变，必须当前AX确认。新代理按它自身授权渠道操作，不能把这份运行笔记当作额外授权。

## 先做只读接手核查

```
git -c user.name=Codex -c user.email=codex@openai.com status --short
git -c user.name=Codex -c user.email=codex@openai.com log -5 --oneline
squeue -u pb24010438
python tests/gpt_handoff_20261101_verify.py
```

校验器默认核对本交接导入文件和原结果索引SHA，只读、不训练；可加`--large-artifacts`重读两大DEPLOY ZIP（约774MB IO）核验。metadata SHA一致不代表本次重新计算了所有checkpoint哈希。每个checkpoint何时重读以runner/source proof为准。

## 关键结果入口

Q125623 `results/gpt_20261101_q/full_screen/{summary.json,FINISHED.json}`；125646 `runtime_probe_1/{SUMMARY.json,NUMERICAL_AUDIT.json,LATENCY.json,FINISHED.json}`；125666 `train_prior_inverse/`；125679/125689 `deploy_v1/{PREPARED.json,precision_audit.json,RELEASE_COMPLETE.json}`；125695 `head_dropout_full/{summary.json,FINISHED.json,train/complete.json}`。具体文件真实存在情况与SHA以SOURCE_EVIDENCE_INDEX为准。

`deploy_v1/q_prior_ls`和`deploy_v1/q_control_backup`是服务器成品目录；其同目录内层ZIP为完整提交材料。每包包含`code/predict.py`、`code/cost.py`、model及manifest，必须完整解压，不从小型证据目录直接跑缺失权重的推理。

```
python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv
python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json
```

命令是独立成品包入口，推理本身仍须资源授权并按Slurm要求。内部expected-csv容差1.01e-6不等同字节一致；本次release外层另作byte-identical和SHA严格检查。

## 保护项与版本

src/train.py SHA `62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29`；src/dataset.py `023855afbc0366956d85b52d11e0a1c00a5f9f7a20be21fd480e41924eace78f`；ops/perclass_w02.json `7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a`。原submit/code/predict.py及utils.py、77.71原表和他人l2_paths.env不改。工作区存在他人的改动及历史未跟踪结果，不能git add全仓、clean/reset或强推。

Git每命令使用`-c user.name=Codex -c user.email=codex@openai.com`，不改全局；明确暂存清单，git ls-files确认test脚本。阶段提交→实际push→HEAD与origin一致，再记录SHA。失败证据保留，输出目录拒绝覆盖。模板review不等于真实批准JSON。

本地路径D:/Matchs/ncccu/gpt_work_*/只是作者电脑副本；代理在另一电脑应以Git仓库相对路径和107大文件路径为准。历史文档中的绝对本地路径保留为出处，不保证另机存在。local_records保存原文，当前入口与最终状态覆盖其中旧“RUNNING/待结果”。
