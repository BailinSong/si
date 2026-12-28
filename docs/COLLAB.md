# si 协作手册(docs/COLLAB.md)

> 便携版:这一页讲清楚「谁能动哪、怎么动、动了之后谁来把关」。
> 决策全量在 `PLAN.md`,此处只放协作约定。英文读者看 `README.md` 与 `CONTRIBUTING.md`。

## 一句话

si = 一个**自演进**的脑式认知系统。它靠进化循环不断更省(样本效率 + 少样本泛化),
并且能**有界地自改工程代码**。协作的核心问题只有一个:**什么能动、什么永远不能动。**

## 三层可动性

| 层 | 内容 | 谁动 | 闸门 |
|---|---|---|---|
| **L2 学习规则形态** | 可塑性项权重、拓扑、超参 | 进化循环自动 | 适应度本身 |
| **L4 工程自改** | `core/brain.py` 等工程代码、`params.json` | 系统提交补丁 | `gate.py` 全绿才自动合入 |
| **地基三件套** | `core/evaluator.py` `gate.py` `tests/test_fixed.py` (+`PLAN.md`) | **只能人来** | 进化产物一律拒 |

**开放项注册表(A-open)**:L4 允许向 `core/terms.py` *追加*新自创可塑性项,
不得改/删既有条目(旧基因组语义依赖顺序),且新项必须附 `tests/` 回归。
这是「自创机制」真正进系统的开关。

## 角色

- **发起人(你)**:定目标、定基准、持有地基改动权。风险(自动合入盲区)在此。
- **进化引擎**:`run.py` 无上限循环,读 `params.json` 旋钮,写 `ckpt/` `log/`。
- **L4 系统**:对自己工程代码打补丁,经 `gate.py` 自动合入;失败自动回滚。
- **人类协作者**:提 PR。可动 L4 区 + 追加项库 + `params.json`;**不可**动地基。

## 里程碑(只打点,不设停)

1. **M1 活路证明**:参考基因组在固定种子 `eval_seed=34` 上 `last3≥0.4` 且 `gen≥0.4`,
   胜 MLP 基线。✅ 达成(参考 q=0.505 vs MLP q=0.225,泛化 0.40 vs 0.00,能耗更低)。
2. **M2 首个「赢 MLP」证据点**:MAP-Elites 地图上出现一个格子支配同参数量 MLP 点。
   ✅ 达成(参考基因组已在记分板胜出;地图逐代外扩中)。
3. **M3 L4 首次自改合入**:系统提交的工程补丁经固定闸门全绿自动合入。
   ✅ 达成(`err_driven` 项由 L4 提议并自动 git 合入,项库回归仍绿)。
4. **M4 平台期**:连续 N 代地图不扩张 → 触发格内算子升级(CMA-lite → 全 CMA-ES)
   或接入远端算力;`proposer` 已能自动调 `params.json` 旋钮(σ、候选数)。
5. **M5 接服务器**:单代评估超预算时,把重评估 offload 到远端 GPU;
   沙箱与回归仍在本地基上跑。
6. **M6 A→C 升级**:可塑性基因从加权库升级成**规则网络(meta-learning)**;
   需要服务器算力,本机不做。

## 监控 / 停止(本地)

```bash
tail -f log/gen.jsonl            # 每代一条:gen/耗时/最佳 q/格数
tail -f log/loop.out            # 循环自身日志(含 L4 合入行)
ps aux | grep "[r]un.py"         # 看循环是否还活着
kill $(ps aux | grep "[r]un.py" | awk '{print $2}')   # 停止(断点已存 ckpt/last.npz,重启续跑)
SI_GENS=2 .venv/bin/python run.py            # 有限代调试
```

看门狗:单代 2h 超时或崩溃 → 写 `HALT.md` 并停,断点保留,可再启动续跑。

## 补丁协议(L4 / 人类共用)

补丁是 `patch.json`:`{"desc": str, "edits":[{"file","old","new"}]}`。
`old` 串在目标文件里必须**唯一命中**。流程:

```bash
.venv/bin/python gate.py patch.json --dry    # 只查静态+固定文件,不应用
.venv/bin/python gate.py patch.json          # 全绿才 git commit 合入,失败自动回滚
```

`gate.py` 依次做:① 固定文件/路径/危险导入/危险字样/超量 静态查;② 工作树必须干净;
③ 应用编辑;④ 沙箱跑 `tests/test_fixed.py` + `tests/test_terms.py`(RLIMIT_AS 1.5G /
CPU 600s / 超时 900s,macOS 不支持的限制自动跳过);⑤ 沙箱跑 `demo.py --quick --no-regress`;
⑥ 全绿 → `git commit`,任何一步失败或异常 → `git checkout` 回滚,工作树恢复原状。

## 不变量(钉子,不随「不停」松)

1. 地基三件套 + `PLAN.md` 不可被任何进化产物修改。
2. L4 自动合入 = 全绿才合;失败回滚;合入前工作树必须干净。
3. 看门狗:单代 2h 超时或崩溃 → `HALT.md` + 停,不空转烧机器。
4. 远端接入后,沙箱与回归仍在本地基上跑。

## 本地约定

- Python ≥ 3.15,纯 `numpy`(无 autodiff;前向脉冲 + 手写可塑性)。
- 单个体 ~1-2s,64 格每代 ~1-2min(Intel 无独显)。**效率优先**:L4 区不设人类可读性要求,
  闸门不查风格,只查安全。
- 断点:`ckpt/last.npz`;日志:`log/gen.jsonl`;MLP 基线缓存:`archive/mlp_point.json`。

## 谁负责什么(简表)

| 你 | 引擎 | L4 | 协作者 |
|---|---|---|---|
| 定标 / 持有地基 | 无上限跑 | 提补丁,过闸才合 | 提 PR(不可动地基) |
