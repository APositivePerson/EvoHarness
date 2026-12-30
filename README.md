# EvoHarness-RSI 3.3　在线递归改进的独立审计

**研究问题**　引导机器人可以重写限域控制程序。连续八轮更新后，面对与初代相同的新经验，它能否获得更大的学习收益？

本仓库是课程研究的 3.3 冻结版。训练逻辑、MuJoCo 物理模型和评价脚本按实验时的文件直接复制。补充入口只做数据导入、复算与演示。证据和新执行结果分目录保存。请在可写位置完整解压仓库，从包含本文件的目录开始。下列脚本均不需要 API 密钥。

## 1　无需安装，核验正式结果

```bash
python -I -S verify.py
```

只使用 Python 标准库。重新读取随包的 [记录档](evidence/records.zip)，验证训练输入清单中的已收录 RSI 源码哈希、20 组根指纹、960 份代际日志的摘要和父子关系、验收条件、预算、封存计划与逐项双分支结果。重新汇总并与 [每根记录](evidence/roots.csv)、[逐代曲线](evidence/history.csv)、[组别结果](evidence/metrics.csv)、[配对检验](evidence/contrasts.csv) 对照。预期主比较为 −0.625 个百分点，7 根为正、5 根为负、8 根持平，双侧精确符号翻转 p=0.892578125。不要开启 Python 的 `-O`。

核验的是**日志、指纹与统计一致性**。日志不包含全部 960 个模型的张量。原运行用权重重算部署指纹并绕过缓存执行 6023 个不同的配对查询，输出见 [完整重放日志](evidence/verification33.txt)。第 3 至 5 节可以亲自重放与重训。哈希只提供内容一致性检查，不证明时间先后或第三方预注册。

## 2　安装与统计复算

在 Ubuntu 24.04 和 CPython 3.13.12 环境完成测试。正式训练使用 PyTorch 2.9.1+cu128，MuJoCo 4.2.0，NumPy 2.2.6。使用具备 PyTorch CUDA 支持的环境进行正式训练。演示和重放可用 CPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
```

若仅做统计，安装 NumPy 即可。脚本从原始测试记录按根配对重算 19 个比较及 50000 次根级 bootstrap 百分位区间，写入 `results/paired33.csv`。同时导出 `results/lesson_flips.csv`，供逐案查核。主要检验只比较 Online 和初代在同一批 16 张探针图上各自课后减课前的差。其他分析为探索性，p 值未作多重校正。环形供体带来根之间的依赖，迁移结果仅作描述。

## 3　无需额外数据的真实闭环

```bash
cd src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=4
python -u demo33.py
python replay33.py
python case33.py 410599
python case33.py 410596
```

* `demo33.py` 用随包 THÖR-MAGNI 运动窗口训练一个根模型。每代由当前编辑器生成控制程序，执行新配对试验，进行四步梯度更新，在独立的验收图及保护样例上测试，再决定继承或保留。三代完成后锁定 G0 与 G3 的决定，统一在 8 张旧域图上评价。结果写入新建的 `src/runs/demo-*/`。查看 `round-1.json` 的 `loss`、`old`、`new`、`lost`、`accepted`、`deployed`，再比较下一代的 `before`。门控先比成功数，再比效用，最后比软效用，故成功数持平也可能更新。这个运行只展示流程，不与正式样本合并。
* `replay33.py` 逐项重放正式 MAGNI 旧域审计，跳过缓存并比较两支终局、步数与效用。历代计划均来自已锁定记录。
* `case33.py` 读取指定探针地图，显示课程更新前后的控制逻辑和终局。根 7 的地图 410599 从双超时变为双成功，410596 从双成功变为关闭追赶时机器人独自到达。两例来自同一批更新。端点 0、1、2、3、4 分别表示成功、碰撞、掉队、机器人单独到达、超时。各终局数组按允许和取消额外追赶排序。两条分支都成功时 J=1。

## 4　完整跨域物理重放及 CPU 先导复现

后续命令接上文，保持在 `src/`。依据 [数据说明](data/README.md) 提供六份 ETH/UCY 文本，或已处理的本地数组。选择下列一种导入方式。脚本逐一核对原实验的形状与数据指纹。

```bash
python data33.py --raw /path/to/ethucy_txt
# 已有原实验产物时改用下行
# python data33.py --npz /path/to/ethucy_test.npz
python replay33.py --all
RUN=pilot-fit bash rsi33/run.sh cpu
```

第一项重放包含自然场景、旧域、跨谱系、固定池以及课程前后决策。每个去重后的查询各执行允许、取消追赶两次。CPU 先导按 3 根 × 6 方法 × 3 代运行，需有 54 个部署检查点。先导每代 1 次优化更新，正式每代 4 次。

## 5　全量重新训练

在 `src/` 内执行。保留运行结果目录，建议预留至少 3 GiB 空间。此路径没有自动回退到 CPU 的行为。

```bash
python data33.py
set -o pipefail
RUN=gpu01 WORKERS=6 bash rsi33/run.sh cuda 2>&1 | tee -a gpu01.log
python analyze33.py
```

原实验使用 RTX 4060 Laptop 8 GB。脚本重建 CPU 根模型，运行 GPU 提案与梯度训练、CPU MuJoCo 配对仿真、统一审计和无缓存回放。原训练脚本对所有存在的 rsi 模块做快照。本包移除了未使用的开发文件，故目录级输入清单会不同。相同命令可继续当前包内同一运行。跨设备或库版本不能保证生成程序、浮点结果和权重逐位相同。新结果在 `src/runs/rsi33/`，原始比较在 `../evidence/`。若只看原记录，执行 `python -m zipfile -e ../evidence/records.zip runs/locked` 到单独目录，不要复制到训练目录。

## 6　代码与证据导读

| 路径 | 作用 |
|---|---|
| `src/rsi33/core.py`、`roots.py` | 分配不重复窗口，初始化 20 个根，管理查询权限和缓存 |
| `src/rsi23/language.py`、`src/rsi25/model.py` | 受限规则语言、自回归提案、候选评分、训练目标 |
| `src/rsi25/world.py`、`src/evo/sim/` | 成对试验和 MuJoCo 物理执行，访客行为受真实轨迹速度驱动 |
| `src/rsi33/evolve.py` | 在线采集、末轮回放、行为轨迹混合蒸馏和保留决策 |
| `src/rsi33/audit.py`、`report.py` | 先锁定所有决定，再查询扰动，核验权重链与逐项重放 |
| `evidence/records.zip` | 封存 JSON 和 SHA-256，含根权重指纹、各代程序、仿真反馈和选择结果 |
| `evidence/paired33.csv`、`lesson_flips.csv` | 根级配对分析及在线组全部 16 个成败翻转案例 |

Online 每轮用部署编辑器提出候选。Static 仍训练，但固定初代采集。Random 随机选择支持程序并去掉选择的多样性惩罚。其余三组分别去除行为损失、无条件继承、用当前经验替代回放位置。六组匹配逻辑仿真次数和更新数，Frozen 仅作初代参照。共同经验课为每根 6 张图和 8 次更新，使用临时副本。对照两端都受同一课前能力和剩余提升空间影响。额外的保护样例、供体重用、不同地图可共享录制等因素都限制外推。

## 7　复核问题

1. 在地图 410599 上，第一个早期规则为何不会触发？另一条规则或基础程序有没有变化？仅凭课前课后的差，能否确定哪条规则必要？
2. 在地图 410596 上，单看正常模式会错过什么失败？为何不能用“修好 8 个场景”单独说明学习进步？
3. 检查 [逐代曲线](evidence/history.csv)。如果随机组先在固定候选中得分更好，如何区分它在“选择已有候选”和“生成新候选”上的能力？

## 8　验收记录

本包在与原项目分离的工作目录中运行，复用同一 Python 软件环境，未重新执行 GPU 全量训练。可运行 `python -m unittest -v test_audit` 检查门控、精确检验和损坏记录拒绝。使用 `sha256sum -c SHA256SUMS` 核对静态文件。

| 执行入口 | 实测与证据 |
|---|---|
| 单根三代演示 | [CPU 运行](evidence/checks/demo.log)，三次门控均通过，示范组旧域 4/8 → 5/8 |
| MuJoCo 旧域查询 | [707 项配对仿真](evidence/checks/magni.log) 与原记录完全一致 |
| 外部轨迹本地导入后的全量重放 | [6023 项配对仿真](evidence/checks/replay.log) 与原记录完全一致 |
| CPU 先导 | [54 个检查点](evidence/checks/pilot.log)，79 项配对查询复核通过，四张统计表与原先导结果逐字节相同 |

示例轨迹和程序基于已有研究问题，理解与答辩需能逐项说明训练与查询的隔离、失败回退和统计推断边界。带有旧版本号的目录是本次实验实际调用的依赖，不包含历史阶段全部工具。请使用本文列出的命令。
# EvoHarness
