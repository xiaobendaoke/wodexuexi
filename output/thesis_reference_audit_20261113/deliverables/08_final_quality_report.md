# 08 学位论文参考文献与正文引用最终质量报告

## 一、核心审计与修订统计总表

| 统计指标 | 修订前（原始基准） | 修订后（编译终稿） | 说明 |
|---|---:|---:|---|
| 参考文献总条目数 | `73` (`[1]`–`[73]`) | `78` (`[1]`–`[78]`) | 保留 `72` 篇 + 删除 `1` 篇 (`[32]`) + 新增 `6` 篇 |
| 虚构 / 撤稿 / 题录—DOI 异文冲突数 | `0` | `0` | 全部经 Crossref / OpenAlex / DOI Handle / OpenReview 多源核实 |
| 题录格式瑕疵条目数 | `7` | `0` | 已修复作者重音、缺失中国期刊 DOI、专著冗余系列名、报告出版地等 |
| **全文证据已核验**文献数（规则 7） | `51 / 73` (`69.86%`) | `55 / 78` (`70.51%`) | 含保留原文献 `50` 篇 + 新增文献 `5` 篇，均逐页核对原文 PDF/全文 |
| **官方题录+摘要已核验（无全文 PDF）**数 | `22 / 73` (`30.14%`) | `23 / 78` (`29.49%`) | 含保留原文献 `22` 篇 + 新增 `zhang2026dualtimescale` `1` 篇；严格保留全文未获取标记，正文全部收紧至摘要可证范围 |
| 正文引用命令组数（`\cite` / `\inlinecite`） | `100` (`G001`–`G100`) | `122` (`NG001`–`NG122`) | 编译 PDF 超链接流 `161 / 161` 100% 精确对齐 |
| 完全展开独立引用单元数 | `144` (`U001`–`U144`) | `174` (`NU001`–`NU174`) | 排除全部数学区间；前期草稿 `154` 源自已移除的旧版表 1-1（`10` 处） |
| 未被正文引用的冗余文献数 | `0` | `0` | `78` 条 `.bib` == `78` 条 `.bbl` == `78` 个被引用唯一 Key |
| LaTeX 未定义引用 / BibTeX 警告与错误 | `0` | `0` | `xelatex -> bibtex -> xelatex -> xelatex` 零警告零错误通过 |
| 展开单元 **A 级**（全文直接支持） | `67` | `129` | 均由 `55` 篇全文已核验文献直接支撑（全文文献共对应 `131` 个终稿单元） |
| 展开单元 **B 级**（条件清晰 / 官方摘要直接支持） | `42` | `45` | 含 `23` 篇官方摘要已核验文献对应的 `43` 个已收紧引用单元 + `2` 处宏观背景引导单元 |
| 展开单元 **C 级**（间接背景外推） | `19` | `0` | 原 `19` 处过度外推/归属模糊已 100% 改句收紧或调整位置 |
| 展开单元 **D 级**（证据不足 / 混淆自定义协议） | `9` | `0` | 原 `9` 处证据不足与协议归属混淆已 100% 替换或剥离 |
| 展开单元 **E 级**（与原论文明确矛盾） | `7` | `0` | 原 `7` 处严重矛盾（单机充集群、地面单AP充无人机缓存、MINLP误写凸、序数势博弈误写精确势博弈、电力巡检充缓存接入）已 100% 根除 |
| 展开单元 **U 级**（未核验放行） | `0` | `0` | 无任何未经核实的引用留存于终稿 |

## 二、七条不可违反规则（规则 1–7）逐项合规核查表

| 规则 | 合规状态 | 具体执行证据 |
|---|---|---|
| **规则 1：文献真实不等于引用正确** | 已严格执行 | 例如 `[10] huang2020deep`、`[22] zhou2018computation`、`[27] chen2016efficient`、`[32] li2026sensing`、`[33] tao2026online` 均为真实高水平文献，但因在原引用句中与论断不符被判定为 D/E 级并完成迁移、修正或删除。 |
| **规则 2：不凭标题/摘要证明具体公式与内部细节** | 已严格执行 | 对 `55` 篇全文文献均深入章节、定理与公式核对（如凭 `chen2016efficient` PDF p.5 Theorem 2 发现序数势博弈、凭 `li2024robust` Section IV-A 确认仅观测关联用户）；对未获取全文的 `23` 篇绝不声称其支撑任何内部公式细节。 |
| **规则 3：不凭空补充文献** | 已严格执行 | 新增的 `6` 篇文献全部通过 Crossref、OpenAlex 与出版社/DOI 句柄交叉核实，其中 `5` 篇已下载完整原文 PDF 核验，`1` 篇（`zhang2026dualtimescale`）核实 IEEE IoTJ 2026 卷期页码与完整摘要。 |
| **规则 4：不夸大文献内容，弱证据必收紧表述** | 已严格执行 | 如收紧 `marler2004survey`、`hewing2020learning`、`skaltsis2023allocation`、`levine2013guided` 等全部泛化表述，明确使用“借鉴……思想”区分基础方法与本文原创设计。 |
| **规则 5：不破坏论文已有研究事实** | 已严格执行 | 自动化不变量检查（`validation/phase8_post_revision_verification.json`）证实全书所有实验数值、置信区间、数学公式、引理定理证明、算法框图与表格 100% 零改动。 |
| **规则 6：不用来源不明领域常识替代文献证据** | 已严格执行 | 针对 Dec-POMDP 补引 `bernstein2002complexity`，针对 CRN 配对仿真与方差缩减补引 `kleijnen1988analyzing`，针对多 UAV 硬截止期与注意力缓存轨迹补引 `zhan2021multiuav` 与 `zhang2026dualtimescale`。 |
| **规则 7：绝不伪称完成全文核验** | 已严格执行 | 对未获取本地全文 PDF 的 `23` 篇文献在全部交付物中公开透明标注“官方题录与摘要已核验（全文 PDF 未获取）”，并对 `bernstein2002complexity` 透明说明采用 2002 期刊题录配对同题 UAI 2000 6 页全文 Theorem 1 核验。 |

## 三、按规则 7 透明披露：仅完成“官方题录与摘要核验（未获取全文 PDF）”的 23 篇文献清单

以下 `23` 篇文献因商业数据库付费墙（IEEE Xplore / Springer / Nature / ACM）或经典实体专著无合法免费公开全文 PDF，本次仅通过 Crossref、OpenAlex、Semantic Scholar、OpenReview 完成了完整题录与官方摘要核验；**它们在终稿中的所有引用句均已严格审查并收紧至官方摘要显式陈述的宏观问题/架构/准则范围内**，若作者后续在校园网环境下需要做进一步全文存档，可按此表优先归档：

| 终稿编号 | 原编号 | BibTeX Key | 简要题录 | 终稿引用位置与受控命题范围 |
|---:|---:|---|---|---|
| `[5]` | `[5]` | `abbas2018mobile` | Abbas N, Zhang Y, Taherkordi A, et al. Mobile edge computing: A survey[J]. IEEE Internet of Thi... | 终稿正文 p.1, p.3, p.11（共 `4` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[11]` | `[29]` | `zhou2022twotimescale` | Zhou R, Wu X, Tan H, et al. Two time-scale joint service caching and task offloading for UAV-as... | 终稿正文 p.1, p.5, p.46（共 `3` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[19]` | `[16]` | `wang2023bandwidth` | Wang J, Zhang X, He X, et al. Bandwidth allocation and trajectory control in UAV-assisted IoV e... | 终稿正文 p.3, p.23（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[20]` | `[17]` | `ren2022enabling` | Ren T, Niu J, Dai B, et al. Enabling efficient scheduling in large-scale UAV-assisted mobile-ed... | 终稿正文 p.4, p.23（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[21]` | `[18]` | `chen2024joint` | Chen Z, Wang F, Wang J. Joint optimization for service-caching, computation-offloading, and UAV... | 终稿正文 p.4, p.23（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[22]` | **新增** | `zhang2026dualtimescale` | Zhang X, Li J, Ren Y, et al. Dual-time-scale framework for joint optimization of service cachin... | 终稿正文 p.4, p.5, p.23（共 `4` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[25]` | `[21]` | `skaltsis2023allocation` | Skaltsis G M, Shin H S, Tsourdos A. A review of task allocation methods for UAVs[J]. Journal of... | 终稿正文 p.4（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[27]` | `[23]` | `bai2019energy` | Bai T, Wang J, Ren Y, et al. Energy-efficient computation offloading for secure UAV-edge-comput... | 终稿正文 p.4（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[29]` | `[25]` | `li2024computing` | Li X, Du X, Zhao N, et al. Computing over the sky: Joint UAV trajectory and task offloading sch... | 终稿正文 p.5（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[36]` | `[34]` | `marler2004survey` | Marler R T, Arora J S. Survey of multi-objective optimization methods for engineering[J]. Struc... | 终稿正文 p.5, p.17, p.51（共 `3` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[37]` | `[35]` | `lecun2015deep` | LeCun Y, Bengio Y, Hinton G. Deep learning[J]. Nature, 2015, 521(7553): 436-444.... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[38]` | `[36]` | `sutton2018reinforcement` | Sutton R S, Barto A G. Reinforcement learning: An introduction[M]. 2nd ed. MIT Press, 2018.... | 终稿正文 p.6, p.21（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[39]` | `[37]` | `busoniu2008comprehensive` | Busoniu L, Babuska R, De Schutter B. A comprehensive survey of multiagent reinforcement learnin... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[40]` | `[38]` | `gronauer2022multi` | Gronauer S, Diepold K. Multi-agent deep reinforcement learning: A survey[J]. Artificial Intelli... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[58]` | `[54]` | `hossain2024computation` | Hossain M A, Liu W, Ansari N. Computation-efficient offloading and power control for MEC in IoT... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[64]` | `[60]` | `zhang2025as` | Zhang P, Li G. A cooperative dynamic target search approach for multi-UAV systems utilizing the... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[65]` | `[61]` | `li2025tmac` | Li X, Xue S, He Z, et al. TMAC: A Transformer-based partially observable multi-agent communicat... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[66]` | `[62]` | `liu1973scheduling` | Liu C L, Layland J W. Scheduling algorithms for multiprogramming in a hard-real-time environmen... | 终稿正文 p.6, p.17, p.70（共 `3` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[67]` | `[63]` | `neely2010stochastic` | Neely M J. Stochastic network optimization with application to communication and queueing syste... | 终稿正文 p.6, p.67（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[68]` | `[64]` | `sohn2025joint` | Sohn V, Kim S, Lee H W. Joint frame drop and object detection task offloading for mobile device... | 终稿正文 p.6（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[69]` | `[65]` | `hewing2020learning` | Hewing L, Wabersich K P, Menner M, et al. Learning-based model predictive control: Toward safe ... | 终稿正文 p.7, p.67, p.85（共 `3` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[75]` | `[70]` | `kool2019buy` | Kool W, van Hoof H, Welling M. Buy 4 REINFORCE samples, get a baseline for free![C/OL]. ICLR Wo... | 终稿正文 p.7, p.81（共 `2` 处，均严格限于已核验官方摘要/专著标准定义范围） |
| `[78]` | `[73]` | `zipf1949human` | Zipf G K. Human behavior and the principle of least effort: An introduction to human ecology[M]... | 终稿正文 p.26（共 `1` 处，均严格限于已核验官方摘要/专著标准定义范围） |

## 四、第六阶段（第八步）全文逆向终检结论

1. **参考文献真实性与元数据完整性**：`78 / 78` 篇 100% 通过。
2. **正文引用双向一致性**：`78` 条 `.bib` 条目、`78` 条 `.bbl` 渲染条目、正文 `122` 处引用命令（`174` 个展开引用单元）完全一一闭合，无任何悬空问号 `[?]`、无未引用文献、无重复文献。
3. **系统模型、实验协议与数学性质归属清晰度**：第二章 `2.2.1`、`2.3.3`、第三章 `3.1`、第四章 `4.1`、`4.3.1`、第五章 `5.1`、`5.4.1`、`5.4.4` 均已显式剥离文献共性基础与本文自定义系统协议/独立证明结论。
4. **排版编译状态**：`latex/main.pdf`（共 `128` 页，正文第 `1`–`101` 页对应 PDF 第 `21`–`121` 页，参考文献位于 PDF 第 `122`–`126` 页）已重新完整编译生成，可直接用于学位论文提交。
