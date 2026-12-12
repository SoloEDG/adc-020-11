# 竞争风险生存训练台 · adc-020
Python 3.9+，仅标准库，CPU本机及真实多进程训练。

```sh
make check
make demo
make bench
```

记录为 UTF-8 NDJSON，每行一名观察对象：id、entry、exit、cause（0为右删失，1..K为互斥原因）、weight（默认1）、revision（默认0）。每条记录以换行结束。完整记录才发布；同身份更高修订替换旧观察；冲突拒收。
时间段是 (前端点,后端点]；恰落分界的事件属于左段。入组以前不计暴露，观察到退出时终止。模型参数是每段每原因的对数发生强度。似然以无事件生存到退出、并在已知事件退出时发生该原因解释观察；训练按观察权重平均。预测条件为起始时刻仍无事件；各原因共享生存量，生存加全部累计发生概率为1。

职责与所有权：observations 的不可变观察及 Cohort 发布版本；stream 持有尚未完成记录；timeline 负责时间域及暴露编译；objective 产生不可变似然贡献；training 持有不可变模型/动量与步号并由父进程完成一次更新；prediction 计算联合概率；diagnostics 负责风险暴露/事件量及MLE；checkpoint 负责完整训练状态和时间口径的校验恢复。CLI把这些能力连成同一链路。各模块只通过返回值/公开方法交接，无共享可变模型。

当前支持精确事件、右删失、延迟入组、固定段强度及已知事件原因。不会把检查区间、重复发作、多状态转移或随访选择机制当作精确事件。研究扩展应保持既有契约兼容。
输入数据为本项目合成观察，无现实个体数据。项目源码为本次原创，采用 MIT 许可。模型背景参见 lifelines 的 PiecewiseExponentialFitter / AalenJohansenFitter 文档；未复制其代码。

多进程浮点汇合允许末位舍入差异；固定负载测试以绝对误差 1e-13 对照集中训练，不承诺跨分片逐位相同。

## 联合风险范围（suffstats / bounds / query / deliver）

单条“确定风险曲线”不足以表达不确定性。本扩展按同一份已发布观察版本和业务给定的参数范围，给出**所有损失距最优值不超过容差**的模型所支持的联合风险范围：

```
make contract
python3 -m survival.deliver --source instA.jsonl --source instB.jsonl --source instC.jsonl \
    --ends 1,2,3,4,5,6,7,8 --causes 3 --tol 1e-4 --gap 1e-6 \
    --terms "0/3:1+1,2-0.5" --terms "2/6:2+1,3-0.7" --verify
```

口径与不变量：

- 损失按段/原因可分：`F(t)=1/N Σ_b,c (E_b·exp(t_bc) − n_bc·t_bc)`，`E_b` 为加权暴露、`n_bc` 为加权事件量。`B` 箱与原因数在统计聚合层即可确定，无需原始记录。
- 合格集 `S = {t ∈ 业务盒 : F(t) ≤ F* + tol}` 为凸集，`F*` 为盒内最优值。查询是窗口×原因的带符号对数强度组合 `q·t`，其范围在 `S` 上为区间。
- 边界为双侧认证：
  - 下侧（`direction=min` 的 `low`，或 max 的 `low`）由返回的可行性支撑模型**达成**，可用聚合量独立复算其损失与查询值；
  - 上侧由对偶下界证明：任意 `µ≥0` 的拉格朗日点满足 `q·t ≥ q·t_µ + µ(φ(t_µ) − tol)`，对全部可行 `t` 成立。
  - 两者之差 `gap = high − low` 是**未封闭差距**，不作为全局边界；`status` 区分 `closed`、`open`（差距超请求容差）、`resolution-limited`（差距处于浮点分辨率）、`infeasible`（容差低于浮点分辨率或无暴露致强度不可辨识）与 `not-converged`。
- 支撑模型按 `tol − band` 验收（`band` 为浮点噪声带），因此独立复算必然判定 `eligible`；每个记录附模型指纹（含观察版本）。
- `limited_by` 区分 `box`（业务参数触边且最优点严格内点）与 `loss`（容差边界生效）；`at_edge` 列出触边坐标。参数触边、不收敛、真正不可行互不混淆。
- 版本纪律：`Delivery` 以单一 `stats.version` 绑定全部查询；`expect_version` 不符即拒绝；旧版本的模型指纹不会被当作新版本的覆盖证明；任何非零 `gap` 子范围都计入 `witness.total_unclosed_gap`，不会因其它查询已 `closed` 而漏计。
- 多进程：每个机构只在本地计算聚合（`ShardStats`，含内容摘要），父进程仅合并聚合；原始个人记录不跨进程。摘要覆盖完整记录内容，仅改 `revision`（即使聚合浮点相同）也会改变发布版本，从而拒绝旧边界。

小例参照：`benchmarks/reference.py` 为 2 段 2 原因独立穷举/投影参照，高精度参照 `benchmarks/reference_hp.py` 用 50+ 位十进制与稠密二分，不共享生产代码。`make contract` 以固定种子 30、80 人、8 段、3 原因、8 个相关查询，在同样 1e-6 封闭差距下比较五轮中位耗时与峰值状态，并校验支撑模型可行、损失资格、概率质量≈1 与版本隔离。
