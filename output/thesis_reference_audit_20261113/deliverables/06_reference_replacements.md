# 06 删除与新增替换文献完整核验档案

## 一、彻底删除的失实引用文献（共 1 篇）

### 原 `[32]` `li2026sensing`（已从 `reference.bib` 及正文全部位置删除）

- **原始题录**：李侍阳，朱晓荣. 面向感知与AI 协同任务的无人机巡检多维资源联合优化算法[J]. 电子与 信息学报，2026，48（5）：2166-2177.（DOI: `10.11999/JEIT251284`）
- **核验层级**：**全文证据已核验**（本地完整中文全文提取文档，含第 1–5 节全部数学模型与 4 阶段算法）。
- **原文真实研究内容**：面向输电线路智能巡检，研究**单架巡检无人机**将自身机载相机拍摄的电力巡检图像进行视觉定位裁剪后发往地面边缘节点执行故障检测的两阶段推理流水线（第 2.1–2.5 节），提出数据驱动边界学习、双辅助 MILP 与 SCA 带宽功率联合优化算法（第 3.1–3.5 节）。
- **删除原因（等级 E 严重矛盾）**：
  1. 原论文 `1.2.2（3）` 节（`U051`）引用该文支撑“机载服务程序缓存感知多维调度”，但该文全文无任何服务程序缓存放置、命中或动态替换模型；
  2. 原论文 `3.1` 节首句（`U109`）引用该文支撑“无人机集群的空间几何部署直接决定哪些地面终端需求能够进入后端传输与计算流程”，但该文既非多无人机集群，也不存在任何地面移动用户终端（UE）需求覆盖接纳问题。
- **替代方案**：`1.2.2（3）` 节补充双时间尺度无人机服务缓存文献 `zhang2026dualtimescale`（终稿 `[22]`）；`3.1` 节首句替换为多无人机硬截止期覆盖服务文献 `zhan2021multiuav`（终稿 `[16]`）与多机缓存覆盖卸载文献 `wang2026ccah`（终稿 `[12]`）。

## 二、新增补充与替换文献完整证据档案（共 6 篇，100% 经多源权威查证）

| 终稿编号 | BibTeX Key | 作者与年份 | 发表期刊/会议 | 卷(期): 页码 | DOI | 核验层级（规则 7） |
|---:|---|---|---|---|---|---|
| `[10]` | `wang2024joint` | Wang, Chen et al. (2024) | IEEE Transactions on Vehicular Technology | `73(9): 13076--13089` | `10.1109/TVT.2024.3388512` | 全文证据已核验 |
| `[16]` | `zhan2021multiuav` | Zhan, Cheng et al. (2021) | IEEE Internet of Things Journal | `8(20): 15553--15567` | `10.1109/JIOT.2021.3073208` | 全文证据已核验 |
| `[22]` | `zhang2026dualtimescale` | Zhang, Xuewei et al. (2026) | IEEE Internet of Things Journal | `13(15): 34629--34645` | `10.1109/JIOT.2026.3696305` | 官方题录+摘要已核验（无全文PDF） |
| `[52]` | `bernstein2002complexity` | Bernstein, Daniel S. et al. (2002) | Mathematics of Operations Research | `27(4): 819--840` | `10.1287/moor.27.4.819.297` | 全文证据已核验 |
| `[56]` | `foerster2018counterfactual` | Foerster, Jakob N. et al. (2018) | Proceedings of the AAAI Conference on Artificial Intelligence | `32(1): 2974--2982` | `10.1609/aaai.v32i1.11794` | 全文证据已核验 |
| `[74]` | `kleijnen1988analyzing` | Kleijnen, Jack P. C. et al. (1988) | Management Science | `34(1): 65--74` | `10.1287/mnsc.34.1.65` | 全文证据已核验 |

### 终稿 `[10]` `wang2024joint`

- **GB/T 7714 标准渲染格式**：Wang C, Zhai D, Zhang R, et al. Joint association, trajectory, offloading, and resource optimization in air and ground cooperative MEC systems[J]. IEEE Transactions on Vehicular Technology, 2024, 73(9): 13076-13089.
- **DOI 与权威元数据核验**：`https://doi.org/10.1109/TVT.2024.3388512`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**全文证据已核验（14页IEEE TVT正式PDF：cand_R3.pdf + Crossref/OpenAlex三重核实）**
- **原文核心证据位置与内容**：Section III (PDF p.3–5) 建立由地面移动终端、空中旋翼UAV与地面基站（BS/MBS）组成的空地协同MEC系统，联合终端接入关联（Association）、UAV轨迹（Trajectory）、任务卸载（Offloading）与计算/通信资源分配；Section IV (PDF p.5–10) 采用块坐标下降（BCD）、线性规划（LP）与连续凸近似（SCA）交替迭代求解。局限：单架UAV且依赖离线全局先验信息。
- **在修订稿中支撑的具体论断与位置**：支撑1.1节端—空—地三层协同架构（G004）、1.2.1（2）节空地协同联合关联—轨迹—卸载离线规划对比、以及4.1节已接纳请求在UAV与地面MBS间的协同执行路径选择。（终稿引用单元：NU010, NU028, NU033, NU145，终稿正文页码：1, 3, 46）
- **引入必要性说明**：补强端—空—地三层架构与联合关联—轨迹—卸载的最新IEEE TVT全文直接证据，并与本文在线分散式多机协同形成客观对照。
- **BibTeX 条目**：
```bibtex
@article{wang2024joint,
  title={Joint association, trajectory, offloading, and resource optimization in air and ground cooperative {MEC} systems},
  author={Wang, Chen and Zhai, Daosen and Zhang, Ruonan and Cai, Lin and Liu, Lei and Dong, Mianxiong},
  journal={IEEE Transactions on Vehicular Technology},
  volume={73},
  number={9},
  pages={13076--13089},
  year={2024},
  doi={10.1109/TVT.2024.3388512},
  publisher={IEEE}
}
```

### 终稿 `[16]` `zhan2021multiuav`

- **GB/T 7714 标准渲染格式**：Zhan C, Hu H, Liu Z, et al. Multi-UAV-enabled mobile-edge computing for time-constrained IoT applications[J]. IEEE Internet of Things Journal, 2021, 8(20): 15553-15567.
- **DOI 与权威元数据核验**：`https://doi.org/10.1109/JIOT.2021.3073208`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**全文证据已核验（15页IEEE IoTJ正式PDF：cand_R1.pdf + Crossref/OpenAlex三重核实）**
- **原文核心证据位置与内容**：Section III (PDF p.3–6) 针对带严格硬截止期（Hard Deadlines）约束的物联网设备建立多无人机辅助MEC的MINLP模型，联合优化无人机轨迹、二元用户服务指示变量（Service Indicator）、计算卸载与资源分配，目标函数直接**最大化按时完成计算任务的受服务IoT终端数量**；Section IV (PDF p.6–10) 提出惩罚函数重构、SCA交替迭代收敛至KKT解以及基于带时间窗多旅行商问题（m-TSPTW）的轨迹初始化方案。局限：需离线已知全体IoT设备坐标、任务量与截止期，且无地面MBS回传、无服务缓存、非在线分散式MARL。
- **在修订稿中支撑的具体论断与位置**：支撑1.2.1（2）节多无人机硬截止期按时服务用户数最大化代表性工作、2.3.3节硬截止期按时完成比例评价指标背景、以及3.1节首句多无人机空间几何部署决定地面时限需求接入能力（替代被删的电力巡检单机文献 [32]）。（终稿引用单元：NU027, NU032, NU115, NU127，终稿正文页码：3, 19, 23）
- **引入必要性说明**：任务书第7.1节明确要求重点核查对比的核心直接相关文献；引入后客观承认已有离线规划对多UAV硬截止期完成数的研究，将本文第三章创新点诚实锚定于分散式受限局部观测下的覆盖盲区机理与在线协同控制。
- **BibTeX 条目**：
```bibtex
@article{zhan2021multiuav,
  title={Multi-{UAV}-enabled mobile-edge computing for time-constrained {IoT} applications},
  author={Zhan, Cheng and Hu, Han and Liu, Zhi and Wang, Zhi and Mao, Shiwen},
  journal={IEEE Internet of Things Journal},
  volume={8},
  number={20},
  pages={15553--15567},
  year={2021},
  doi={10.1109/JIOT.2021.3073208},
  publisher={IEEE}
}
```

### 终稿 `[22]` `zhang2026dualtimescale`

- **GB/T 7714 标准渲染格式**：Zhang X, Li J, Ren Y, et al. Dual-time-scale framework for joint optimization of service caching and UAV trajectory based on self-attention deep reinforcement learning[J]. IEEE Internet of Things Journal, 2026, 13(15): 34629-34645.
- **DOI 与权威元数据核验**：`https://doi.org/10.1109/JIOT.2026.3696305`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**官方题录与摘要已核验【按规则7声明：全文PDF未获取，正文引用严格限定在IEEE官方摘要显式陈述范围内】**
- **原文核心证据位置与内容**：IEEE Xplore / OpenAlex / Semantic Scholar 官方摘要明确记载：在双时间尺度框架下联合优化机载服务缓存、无人机飞行轨迹与计算卸载；长周期采用LDA模型预测用户偏好并设计拉格朗日对偶分解算法，短周期在CTDE框架下设计自注意力MAPPO算法（Self-attention MAPPO），在每架UAV的Actor网络前端集成自注意力编码器以动态捕捉无人机自身与**全体用户（all users）**之间的相对重要性。摘要未提及有限物理覆盖半径截断下的未覆盖请求计入总分母或零扩维圈外需求槽位替换。
- **在修订稿中支撑的具体论断与位置**：支撑1.2.1（3）节与3.1节“已有自注意力MAPPO联合优化服务缓存、轨迹与卸载，但其前端对全场全体用户进行编码（依赖全量用户状态输入）”，同时支撑1.2.2（3）节双时间尺度无人机服务缓存与卸载联合优化（替代被删的 [32]）。（终稿引用单元：NU037, NU042, NU059, NU135，终稿正文页码：4, 5, 23）
- **引入必要性说明**：任务书第7.1节明确指定必须核查对比的最新直接相关文献；诚实引用其自注意力MAPPO+服务缓存+轨迹工作，并依据其官方摘要“between itself and all users”精准界定本文受限局部观测（30槽固定维度补入460m感知域未覆盖终端）的差异边界。
- **BibTeX 条目**：
```bibtex
@article{zhang2026dualtimescale,
  title={Dual-time-scale framework for joint optimization of service caching and {UAV} trajectory based on self-attention deep reinforcement learning},
  author={Zhang, Xuewei and Li, Jiantao and Ren, Yuan and Jiang, Fan and Wang, Junxuan and Zeng, Jie},
  journal={IEEE Internet of Things Journal},
  volume={13},
  number={15},
  pages={34629--34645},
  year={2026},
  doi={10.1109/JIOT.2026.3696305},
  publisher={IEEE}
}
```

### 终稿 `[52]` `bernstein2002complexity`

- **GB/T 7714 标准渲染格式**：Bernstein D S, Givan R, Immerman N, et al. The complexity of decentralized control of Markov decision processes[J]. Mathematics of Operations Research, 2002, 27(4): 819-840.
- **DOI 与权威元数据核验**：`https://doi.org/10.1287/moor.27.4.819.297`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**全文证据已核验（Crossref核实2002年Mathematics of Operations Research期刊正式题录，配对核验作者公开6页UAI 2000同题会议版全文PDF cand_R6.pdf 中 Theorem 1 完整定义与证明）**
- **原文核心证据位置与内容**：形式化定义多智能体分散式部分可观测马尔可夫决策过程（DEC-POMDP，含智能体集合、状态空间、联合动作转移核、局部观测映射与共享团队回报），并在Theorem 1中严格证明有限时域合作型DEC-POMDP最优联合策略求解属于NEXP-complete复杂度类（即使仅含两个合作智能体亦不可约化为P-SPACE的单智能体POMDP）。
- **在修订稿中支撑的具体论断与位置**：支撑1.2.3（1）节Dec-POMDP高计算复杂度出处、2.4节多时隙闭环Dec-POMDP形式化建模出处、3.1节分散式局部观测范围对空间控制策略的根本制约、以及3.3.1节上层Dec-POMDP七元组定义出处。（终稿引用单元：NU078, NU122, NU129, NU139，终稿正文页码：6, 21, 23, 29）
- **引入必要性说明**：补齐原论文2.4节与3.3.1节使用 Dec-POMDP 术语却仅引用单智能体 Sutton & Barto (2018) 与完全可观测 Littman (1994) 的基础理论文献缺口。
- **BibTeX 条目**：
```bibtex
@article{bernstein2002complexity,
  title={The complexity of decentralized control of {Markov} decision processes},
  author={Bernstein, Daniel S. and Givan, Robert and Immerman, Neil and Zilberstein, Shlomo},
  journal={Mathematics of Operations Research},
  volume={27},
  number={4},
  pages={819--840},
  year={2002},
  doi={10.1287/moor.27.4.819.297},
  publisher={INFORMS}
}
```

### 终稿 `[56]` `foerster2018counterfactual`

- **GB/T 7714 标准渲染格式**：Foerster J N, Farquhar G, Afouras T, et al. Counterfactual multi-agent policy gradients[C]. Proceedings of the AAAI Conference on Artificial Intelligence: Vol. 32. AAAI Press, 2018: 2974-2982.
- **DOI 与权威元数据核验**：`https://doi.org/10.1609/aaai.v32i1.11794`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**全文证据已核验（9页AAAI 2018官方OA全文PDF：cand_R8.pdf + Crossref/OpenAlex三重核实）**
- **原文核心证据位置与内容**：提出反事实多智能体策略梯度算法 COMA（Section 3–4, Eq. 4–7, PDF p.3–5）：在CTDE架构下使用集中式Critic估计联合动作价值 $Q(s,\mathbf{u})$，并在固定其余智能体动作 $\mathbf{u}^{-a}$ 的条件下对当前智能体单步离散动作分布求期望边缘化，构造单步价值网络反事实基线 $A^a(s,\mathbf{u}) = Q(s,\mathbf{u}) - \sum_{u'^a}\pi^a(u'^a|\tau^a)Q(s,(\mathbf{u}^{-a}, u'^a))$。
- **在修订稿中支撑的具体论断与位置**：支撑1.2.3（1）节CTDE经典代表算法，并在1.2.3（2）节与5.4.2节明确对比区分：经典COMA依赖集中式价值网络对单步离散动作求边缘基线，而本文第五章从公开状态克隆离散事件串联排队仿真器、在共享CRN预测到达流下显式执行三步反事实队列推演。（终稿引用单元：NU082, NU100, NU170，终稿正文页码：6, 7, 81）
- **引入必要性说明**：满足任务书第7.1/7.5节对“反事实控制已有方法客观对比”的审稿要求，防止读者混淆经典COMA单步Critic反事实基线与本文第五章基于CRN离散事件队列克隆的多步反事实微调。
- **BibTeX 条目**：
```bibtex
@inproceedings{foerster2018counterfactual,
  title={Counterfactual multi-agent policy gradients},
  author={Foerster, Jakob N. and Farquhar, Gregory and Afouras, Triantafyllos and Nardelli, Nantas and Whiteson, Shimon},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={32},
  number={1},
  pages={2974--2982},
  year={2018},
  doi={10.1609/aaai.v32i1.11794},
  publisher={AAAI Press}
}
```

### 终稿 `[74]` `kleijnen1988analyzing`

- **GB/T 7714 标准渲染格式**：Kleijnen J P C. Analyzing simulation experiments with common random numbers[J]. Management Science, 1988, 34(1): 65-74.
- **DOI 与权威元数据核验**：`https://doi.org/10.1287/mnsc.34.1.65`（Crossref + OpenAlex 标题相似度 `1.0`，作者顺序、卷期页码完全一致，无撤稿）
- **规则 7 核验状态**：**全文证据已核验（11页Management Science期刊全文PDF：cand_R7.pdf + Crossref/OpenAlex三重核实）**
- **原文核心证据位置与内容**：系统建立离散事件随机仿真实验中共同随机数（Common Random Numbers, CRN）的配对差值统计推断与方差缩减理论（Section 1–3, PDF p.1–8）：对不同系统设计方案输入相同的外生伪随机数流以诱导同一随机场景下的正协方差 $\mathrm{Cov}(Y_1, Y_2) > 0$，从而显著降低方案性能差值估计方差 $\mathrm{Var}(Y_1 - Y_2) = \mathrm{Var}(Y_1) + \mathrm{Var}(Y_2) - 2\mathrm{Cov}(Y_1, Y_2)$，并给出基于独立仿真重复（Replication/Workload）配对差值的置信区间分析方法。
- **在修订稿中支撑的具体论断与位置**：支撑1.2.3（2）节CRN配对仿真方差缩减原理、2.3.3节跨算法共享同源外生工作负载随机流的配对评价理论依据、5.1节三阶段框架中的CRN理论基础、以及5.4.2节同源到达流留一基线与候选分支共享预测到达任务流的CRN反事实仿真机制。（终稿引用单元：NU102, NU118, NU158, NU168, NU171，终稿正文页码：7, 20, 67, 81）
- **引入必要性说明**：补齐全文多处核心机制（第二章同源工作负载配对评估、第五章CRN留一法与CRN三步反事实队列推演）长期缺失的“共同随机数（Common Random Numbers）”经典离散事件仿真源头文献。
- **BibTeX 条目**：
```bibtex
@article{kleijnen1988analyzing,
  title={Analyzing simulation experiments with common random numbers},
  author={Kleijnen, Jack P. C.},
  journal={Management Science},
  volume={34},
  number={1},
  pages={65--74},
  year={1988},
  doi={10.1287/mnsc.34.1.65},
  publisher={INFORMS}
}
```
