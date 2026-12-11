# 分布式对比学习训练引擎 · adc-021

Python 3.9+ / NumPy 2.0.2，CPU 实际独立进程。`make check`、`make demo`、`make demo-shared`、`make verify-shared`、`make bench`；先 `python3 -m pip install -r requirements.txt`。合成数据，无现实个人数据，原创实现，MIT。

当前语义是每次成对发生各有一个正配对。不同发生即使两侧实体名称重复也保留各自的位置；只有同一 occurrence、相同内容的重传由登记器去重，冲突拒绝。不是默认的实体级多正样本目标。JSONL 每行包含 occurrence/left_id/right_id 三个非空身份，left/right 为有限浮点向量；两侧维数分别一致。一条发生的左右输入总是一起分派。

双塔为独立两层全连接：第一层仿射及 tanh，第二层线性，输出除以平方和加 1e-12 后的平方根。参数采用 float64。log_scale 为可训练的对数逆温度，支持 [-12,12]；初值1。得分是两侧编码向量内积乘 exp(log_scale)。每个方向的目标是每次发生正确搭档的负对数归一概率，各方向对全部实际发生取平均，再平均两方向。所有发生都参与负样本集合；填充位置不存在。空批不执行更新，空进程仍参与协议。分片是同一批发生的连续片段，可任意不等长。

Adam 无权重衰减，默认 lr=.001，beta1=.9，beta2=.999，epsilon=1e-8，偏差修正按实际更新步计数。所有参数及log_scale、两类矩和步号一起形成新状态；输入旧State不原地改变。浮点归约不承诺逐位相同：公开验证以绝对误差1e-11核对参数/梯度，微扰梯度按1e-6中心差分核对。测试的更小例可收紧误差，但不扩展公开模型定义。

职责及所有权：pairs保存接受的发生及冲突规则；schedule划分逻辑批和真实分片；towers拥有本地编码激活与反向导数；transport管理步/阶段消息与公共超时边界；objective为本进程锚点产生全局键导数；gradients合并导数并取回所属输入行；state维护完整Adam候选并提交；checkpoint持久化完整步的自校验状态。engine连接它们，CLI不是独立能力模块。

worker_traced_peak_bytes 从接收本步原始输入和模型后开始，覆盖编码、交换、目标、导数回传及参数梯度生成的全部Python/NumPy分配，初始输入/模型不计入。在最终参数梯度发送完成后停止，包含其序列化缓冲；随后只发送峰值数字。缓存释放后才接受下一步；不等同于RSS。父进程工作集须由调用方从 step 调用前开始单独追踪。

每个工作进程编码自己的原始输入；向协调进程发布特征。协调进程向各进程分发完整特征，进程只计算自己的锚点损失，但为全局键产生导数。协调进程合并后将各行导数传回拥有编码激活的进程，该进程再反传到参数。原始输入由入口调度，交换阶段不再传播原始向量。参数导数最终汇合才执行一次更新。进程失败不返回部分更新，回收整组工作进程，下一步重新建立连接。整步检查点支持更换进程数恢复；不支持步内状态迁移。

## 显式共享末层投影

基线的六个规范槽位 `left_w1/left_b1/left_w2` 与 `right_w1/right_b1/right_w2` 各自是独立逻辑参数。即使把 `left_w2` 与 `right_w2` 的初值复制成完全相同，只要没有声明共享，它们仍各持一份参数与 Adam 两类矩，训练一步后分别改变——这不能表达“图片与文字必须使用同一个可训练投影”的模型。

共享关系与参数身份完全由输入声明（`contrastive.sharing.SharingPlan` 或 JSON 声明文件）给定；实现不按名字相似、命名约定或数组当前内容推断共享。数值相同但未声明共享的参数仍保持独立（验收中有专门对照：复制相等的两个 `w2` 跑一步后参数差约 2e-3、两类矩也各自不同）。

声明把规范槽位显式绑定到唯一逻辑身份，示例 `examples/shared_projection.json`：

```json
{
  "format": "sharing-v1",
  "left_dim": 8, "right_dim": 6, "hidden": 64, "embedding": 32,
  "owner": "coordinator",
  "groups": [
    {"id": "shared_proj", "members": ["left_w2", "right_w2"], "shape": [64, 32]}
  ]
}
```

语义与实现要点：

- 两侧前层 `*_w1/*_b1` 保持独立；末层 `left_w2`、`right_w2` 是同一个逻辑参数 `shared_proj`（形状 `(hidden, embedding)`）。`State.params/m/v` 一律按逻辑身份建键，共享矩阵在参数与两类矩中各只有一份（固定验收模型共 5 个逻辑参数）；槽位视图 `plan.slot_view(params)` 中 `view['left_w2'] is view['right_w2'] is params['shared_proj']`。
- 两个方向目标里锚点与远端候选的全部贡献，先按既有协议在协调进程合并全局特征导数并按拥有行回传；各真实工作进程仍回传六个规范槽位的参数梯度。`gradients.aggregate_slot_gradients` / `route_slot_piece` 把绑定到同一逻辑身份的**所有槽位、所有进程**的贡献相加，形成共享矩阵的唯一梯度；`state.commit` 对每个逻辑参数只执行一次 Adam 更新。共享矩阵的计算贡献可以来自不同实际进程（验收中 3 个 spawn 进程对该矩阵的梯度范数均非零），但优化器状态只由指定所有者——协调进程（`Trainer` 所在父进程，报告 `optimizer_owner` 记录 `role=coordinator` 与 pid、`commits=1`）提交；工作进程只拿到参数视图，不持有 `m/v`，也不调用提交。
- 冲突或不一致在更新前拒绝：槽位被多个组重复绑定、组内成员形状不一致、组身份与规范槽位撞名、组成员少于两个、未知 owner、声明与状态内嵌指纹不一致、`State.from_slot_parameters` 发现声明成员初值不逐元素相等、或对已训练状态调用 `adopt_sharing` 合并非零矩，都会在推进步计数/发送消息/提交之前抛 `ValueError`，旧状态指纹不变；修正声明或把初值显式复制一致后，同一训练器可正常重试（单元测试与验收脚本均覆盖“拒绝→修正→重试”）。
- 检查点把 `sharing` 声明随状态一起序列化（信封格式仍为 `adam-v1`，完整性哈希覆盖声明体），`checkpoint.load` 经 `SharingPlan.from_dict` 完整恢复绑定、身份、形状与所有者，`State.validate` 核对键集/形状/矩。恢复到 2 或 4 个进程（乃至 w2 检查点再换 w4 的链式恢复）后，同一逻辑投影不会被拆成两份动量；旧的无声明 `adam-v1` 检查点按六槽独立布局读取，基线行为不变；独立的 `left_w2/right_w2` 在拓扑变化后不会被错误合并。
- 编程入口：`SharingPlan.shared_projection(...)` / `SharingPlan.from_file(...)`；`State.fresh(..., sharing=plan)`（共享逻辑参数按唯一变量各画一次初始化）；`State.from_slot_parameters(slot_params, plan)`（从既有六槽数组构造并校验成员初值相等）；`legacy_state.adopt_sharing(plan)`（仅允许步 0、共享成员相等且矩为零的遗留状态显式采纳声明）；`Trainer.step(state, pairs, counts=..., sharing=plan)`（传入与状态内嵌声明不一致的计划即冲突拒绝；对无声明的步 0 遗留状态则执行采纳）。`engine.reference(state, pairs)` 已按状态布局成为“把共享矩阵作为单一变量”的集中参照，`engine.forward_backward` 只做前反向不提交。CLI 用法：`python3 -m contrastive --pairs 512 --workers 3 --seed 128 --hidden 64 --embedding 32 --sharing examples/shared_projection.json --checkpoint out.json`（`make demo-shared` 为小规模演示）。

公开验收：`make verify-shared` 运行 `benchmarks/verify_shared.py`，固定种子 128、512 对、两侧输入维 8 与 6、隐藏 64、嵌入 32、3 个真实 spawn 进程、三步训练。它以将共享矩阵作为单一变量的集中参照逐档核对：分布式梯度最大绝对差限 1e-5（本机实测约 2e-17），完整状态（全部逻辑参数、`m`、`v`、`log_scale` 及 scale 矩，含三步累计轨迹）差限 1e-11（实测最大约 1.1e-16）；另用 `h=1e-6` 中心差分对共享矩阵 45 个确定性条目与 6 个前层条目做独立微扰核验（最大误差约 6e-10，限 1e-5）。资源口径：共享状态参数加两类矩常驻 73728 字节，恰好等于按唯一逻辑参数计算的参照（不共享同形状双塔为 122880 字节，少一份投影的 p/m/v 共 49152 字节）；共享模型集中前反向 tracemalloc 峰值 16075940 字节，不超过不共享同形状双塔完整批次参照 16076973 字节（比值约 0.99994），分布式三个工作进程单进程峰值最大 5957985 字节（约为完整批次参照的 0.37）。检查点拓扑（w3→w2 的 `[200,312]`、w3→w4 的 `[128,128,128,128]`、w2→w4 链式）与独立检查点恢复全部通过，冲突/不一致拒绝与修正重试通过；合计 45 项检查。机器可读结果在 `benchmarks/shared_verification_report.json`，三步逐档检查点与完整梯度/损失在 `benchmarks/shared_artifacts/`（环境为 Linux aarch64、Python 3.11.2、NumPy 2.0.2、单线程后端；数值阈值不依赖本机结果）。

## 当前保留的扩展空间

实体级多对多正样本和矩形候选集合；受约束的编码激活保存/再计算与大批目标工作集。当前完整激活和每片锚点得分均保留到反向；没有把这些扩展答案预写进基线。共享投影的显式身份与单提交语义已在上面交付。

基准口径固定单线程数值后端；预热一次，记录五轮，中位数。进程启动不计入热训练计时。tracemalloc包含Python和NumPy追踪的分配，只表示对应进程被追踪的工作集，不是整机RSS；RSS单独报告且macOS单位为字节、Linux为KiB。不得把父进程峰值当作全进程峰值。所有原始轮次保留，不挑最快一次。本机CPU结果不能推称论文GPU成绩。

背景：[DisCo-CLIP](https://arxiv.org/abs/2304.08480)。只参考领域思想，未复制官方代码。项目不要求访问作者审计、技能或历史答案。

已知待解数值缺口：当一侧输入全部为零、双塔初始化隐藏偏置为零时，完整批与不同分片的微小浮点归约残差可经归一化和Adam放大；三步参数差可超过普通负载的1e-11阈值。当前基线未声称通过这一极端输入的多步一致性验收。诊断入口 `python3 benchmarks/diagnose_zero.py` 返回实际差异；不把诊断的成功运行误作数值一致性通过。此缺口未用另一题答案预先修复。
