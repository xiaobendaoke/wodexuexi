# 05 各章正文引用段落修订前后对照定稿（第 1–6 章，除 1.2 节外全部修订处）

> 说明：第一章 `1.2 国内外研究现状` 的完整重写文本已单独收录于 `04_revised_literature_review.md`；本文件完整列出其余所有章节（`1.1`、第二章、第三章、第四章、第五章、结论）每一处修订前后的精确段落文本（所有修订均已实际写入 `latex/docs/*.tex` 并编译验证通过，未改动任何实验数值、公式或定理证明）。

## 1. 第一章 1.1 课题背景及研究的目的和意义（第 2 段）（`latex/docs/chap01.tex`）

- **修订原因与边界处理**：补充空地三层协同 `wang2024joint`，并将第二句误引的地面单AP/无缓存/无MBS文献 `[10,11,12]` 替换为真正涵盖多机服务缓存与空地算力调配的 `zhou2022twotimescale, wang2026ccah, you2026soft, yuan2022computation`。

### 【修订前原文（LaTeX）】
```latex
依托低空平台灵活的三维空间可达性与高仰角视距（Line-of-Sight，LoS）通信优势，在旋翼无人机机载任务舱部署轻量化边缘计算服务器，并与地面高算力宏基站（Macro Base Station，MBS）联合组成“端—空—地”三层协同计算网络，已成为突破地面固定边缘计算空间瓶颈的重要工程范式\cite{mozaffari2019tutorial,hu2019uav,yu2020joint}。在额定动力续航窗口内，无人机集群既可作为空中移动接入点按需抵近地面高密度业务区域，又可作为分布式异构计算与服务缓存节点就近分担处理负载，并借助视距机间中继链路或对地回传链路在机群内部及宏基站之间灵活调配算力资源\cite{huang2020deep,khurshid2021uav,zeng2026uav,wang2026ccah}。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
依托低空平台灵活的三维空间可达性与高仰角视距（Line-of-Sight，LoS）通信优势，在旋翼无人机机载任务舱部署轻量化边缘计算服务器，并与地面高算力宏基站（Macro Base Station，MBS）联合组成“端—空—地”三层协同计算网络，已成为突破地面固定边缘计算空间瓶颈的重要工程范式\cite{mozaffari2019tutorial,hu2019uav,yu2020joint,wang2024joint}。在额定动力续航窗口内，无人机集群既可作为空中移动接入点按需抵近地面高密度业务区域，又可作为分布式异构计算与服务缓存节点就近分担处理负载，并借助视距机间中继链路或对地回传链路在机群内部及宏基站之间灵活调配算力资源\cite{zhou2022twotimescale,wang2026ccah,you2026soft,yuan2022computation}。
```

### 【修订后终稿阅读版（带终稿编号）】
依托低空平台灵活的三维空间可达性与高仰角视距（Line-of-Sight，LoS）通信优势，在旋翼无人机机载任务舱部署轻量化边缘计算服务器，并与地面高算力宏基站（Macro Base Station，MBS）联合组成“端—空—地”三层协同计算网络，已成为突破地面固定边缘计算空间瓶颈的重要工程范式^[7-10]。在额定动力续航窗口内，无人机集群既可作为空中移动接入点按需抵近地面高密度业务区域，又可作为分布式异构计算与服务缓存节点就近分担处理负载，并借助视距机间中继链路或对地回传链路在机群内部及宏基站之间灵活调配算力资源^[11-14]。

## 2. 第二章 2.2.1 服务区域、节点异构性与三层协同架构（第 1 段）（`latex/docs/chap02.tex`）

- **修订原因与边界处理**：移除不研究移动边缘计算的机器人综述 `chung2018swarm`，补充空地三层边缘计算与缓存文献 `yu2020joint, wang2026ccah`，并新增显式边界说明：区分“文献共性建模范式”与“本文面向受控对比实验设定的统一系统协议（区域尺度、覆盖/感知半径、安全间距、异构算力与协议I/II结算规则）”。

### 【修订前原文（LaTeX）】
```latex
考虑在水平尺度为 $L_{\mathrm{area}}\times L_{\mathrm{area}}$（本文主场景取 $700\times 700\,\mathrm{m}^2$）的二维目标服务区域内，部署由 $N$ 架机动几何参数同构而机载计算与缓存容量异构的旋翼无人机组成的空中边缘计算集群 $\mathcal{U}=\{1,2,\ldots,N\}$（主场景 $N=5$）、一座位于固定中心位置 $\mathbf{q}_{\mathrm{MBS}}=(350,350)\,\mathrm{m}$（天线架高 $H_{\mathrm{MBS}}=30\,\mathrm{m}$）的地面宏基站（MBS）以及 $M$ 个地面移动或时变需求用户终端（UE）集合 $\mathcal{I}=\{1,2,\ldots,M\}$（主场景 $M=100$）。系统在离散宏决策时隙 $t\in\{0,1,\ldots,T-1\}$ 上运行，单宏时隙持续时间为 $\tau=1.0\,\mathrm{s}$。图~\ref{fig:mec_architecture} 与图~\ref{fig:uav_scenarios} 分别给出了端—空—地三层协同移动边缘计算的空间几何约束与三类执行路径机制：地面终端产生具有严格截止期约束的计算请求，无人机集群同时承担空中移动接入点与异构边缘计算/缓存节点的双重职能，地面宏基站则提供高算力与全量程序库回传支撑\cite{chung2018swarm,shi2016edge,mao2017survey,abbas2018mobile,wang2020edge}。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
考虑在水平尺度为 $L_{\mathrm{area}}\times L_{\mathrm{area}}$（本文主场景取 $700\times 700\,\mathrm{m}^2$）的二维目标服务区域内，部署由 $N$ 架机动几何参数同构而机载计算与缓存容量异构的旋翼无人机组成的空中边缘计算集群 $\mathcal{U}=\{1,2,\ldots,N\}$（主场景 $N=5$）、一座位于固定中心位置 $\mathbf{q}_{\mathrm{MBS}}=(350,350)\,\mathrm{m}$（天线架高 $H_{\mathrm{MBS}}=30\,\mathrm{m}$）的地面宏基站（MBS）以及 $M$ 个地面移动或时变需求用户终端（UE）集合 $\mathcal{I}=\{1,2,\ldots,M\}$（主场景 $M=100$）。系统在离散宏决策时隙 $t\in\{0,1,\ldots,T-1\}$ 上运行，单宏时隙持续时间为 $\tau=1.0\,\mathrm{s}$。图~\ref{fig:mec_architecture} 与图~\ref{fig:uav_scenarios} 分别给出了端—空—地三层协同移动边缘计算的空间几何约束与三类执行路径机制：地面终端产生具有严格截止期约束的计算请求，无人机集群同时承担空中移动接入点与异构边缘计算/缓存节点的双重职能，地面宏基站则提供高算力与全量程序库回传支撑\cite{shi2016edge,mao2017survey,abbas2018mobile,wang2020edge,yu2020joint,wang2026ccah}。需说明的是，三层空地边缘协同架构与高仰角视距通信机理承袭自上述边缘计算与无人机无线网络共性建模范式，而区域尺度、覆盖/感知半径、安全间距、节点异构算力配置以及协议 I/II 的结算规则均为本文面向受控对比实验设定的统一系统协议。
```

### 【修订后终稿阅读版（带终稿编号）】
考虑在水平尺度为 $L_{\mathrm{area}}\times L_{\mathrm{area}}$（本文主场景取 $700\times 700\,\mathrm{m}^2$）的二维目标服务区域内，部署由 $N$ 架机动几何参数同构而机载计算与缓存容量异构的旋翼无人机组成的空中边缘计算集群 $\mathcal{U}=\{1,2,\ldots,N\}$（主场景 $N=5$）、一座位于固定中心位置 $\mathbf{q}_{\mathrm{MBS}}=(350,350)\,\mathrm{m}$（天线架高 $H_{\mathrm{MBS}}=30\,\mathrm{m}$）的地面宏基站（MBS）以及 $M$ 个地面移动或时变需求用户终端（UE）集合 $\mathcal{I}=\{1,2,\ldots,M\}$（主场景 $M=100$）。系统在离散宏决策时隙 $t\in\{0,1,\ldots,T-1\}$ 上运行，单宏时隙持续时间为 $\tau=1.0\,\mathrm{s}$。图 \ref{fig:mec_architecture} 与图 \ref{fig:uav_scenarios} 分别给出了端—空—地三层协同移动边缘计算的空间几何约束与三类执行路径机制：地面终端产生具有严格截止期约束的计算请求，无人机集群同时承担空中移动接入点与异构边缘计算/缓存节点的双重职能，地面宏基站则提供高算力与全量程序库回传支撑^[3-6, 9, 12]。需说明的是，三层空地边缘协同架构与高仰角视距通信机理承袭自上述边缘计算与无人机无线网络共性建模范式，而区域尺度、覆盖/感知半径、安全间距、节点异构算力配置以及协议 I/II 的结算规则均为本文面向受控对比实验设定的统一系统协议。

## 3. 第二章 2.3.3 端到端截止期满足率（DSR）定义段（`latex/docs/chap02.tex`）

- **修订原因与边界处理**：补充硬截止期边缘计算按时完成率代表文献 `zhan2021multiuav, nguyen2024deadline`，同时明确以全体生成请求 $G$（含未进入覆盖半径请求）为分母的 DSR 及引理 2.3.1 双因子分解为本文在自然覆盖准入下的定义。

### 【修订前原文（LaTeX）】
```latex
为统一衡量空间自然覆盖接纳与后端计算卸载的整体服务质量，设单个评估单元内全体地面终端实际生成的服务请求总数为 $G$，经自然覆盖准则接纳的服务请求总数为 $A$，在截止时间前成功完成的服务请求总数为 $S$。当 $G>0$ 且 $A>0$ 时，端到端截止期满足率（DSR）定义为：
\begin{equation}
    \mathrm{DSR}=\frac{S}{G}
    =\frac{A}{G}\cdot\frac{S}{A}
    =\alpha\cdot\eta,
    \label{eq:ch1-dsr-factorization}
\end{equation}
其中 $\alpha=A/G$ 为自然覆盖接纳率，$\eta=S/A$ 为接纳后条件按时完成率（若极端退化下 $A=0$，约定 $\eta=0$ 且 $\mathrm{DSR}=0$）。同时，记地面终端 $m\in\mathcal{I}$ 截至时隙 $t$ 在单时隙步长阈值（$T_m\le\tau=1.0\,\mathrm{s}$）内成功完成各类请求（含计算服务请求与内容获取请求）的累计交互频次为 $c_m(t)$，全体终端的累计交互均衡性由 Jain 公平性指数\cite{jain1984quantitative}衡量：
\begin{equation}
    J(t)=\frac{\left(\sum_{m=1}^{M}c_m(t)\right)^2}
    {M\sum_{m=1}^{M}c_m(t)^2+\epsilon_0},
    \label{eq:ch2-jain}
\end{equation}
其中 $\epsilon_0=10^{-9}$ 为防止零分母的数值保护常数。针对同源外生工作负载下的算法配对归因，有如下精确分解性质：
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
在带硬截止期约束的边缘计算研究中，按时完成请求比例是衡量系统服务可靠性的关键指标\cite{zhan2021multiuav,nguyen2024deadline}。为在本文自然覆盖准入规则下统一衡量空间覆盖接纳与后端计算卸载的整体服务质量，设单个评估单元内全体地面终端实际生成的服务请求总数为 $G$（含未进入覆盖半径的请求），经自然覆盖准则接纳的服务请求总数为 $A$，在截止时间前成功完成的服务请求总数为 $S$。当 $G>0$ 且 $A>0$ 时，本文定义端到端截止期满足率（DSR）及其双因子分解为：
\begin{equation}
    \mathrm{DSR}=\frac{S}{G}
    =\frac{A}{G}\cdot\frac{S}{A}
    =\alpha\cdot\eta,
    \label{eq:ch1-dsr-factorization}
\end{equation}
其中 $\alpha=A/G$ 为自然覆盖接纳率，$\eta=S/A$ 为接纳后条件按时完成率（若极端退化下 $A=0$，约定 $\eta=0$ 且 $\mathrm{DSR}=0$）。同时，记地面终端 $m\in\mathcal{I}$ 截至时隙 $t$ 在单时隙步长阈值（$T_m\le\tau=1.0\,\mathrm{s}$）内成功完成各类请求（含计算服务请求与内容获取请求）的累计交互频次为 $c_m(t)$，全体终端的累计交互均衡性由 Jain 公平性指数\cite{jain1984quantitative}衡量：
\begin{equation}
    J(t)=\frac{\left(\sum_{m=1}^{M}c_m(t)\right)^2}
    {M\sum_{m=1}^{M}c_m(t)^2+\epsilon_0},
    \label{eq:ch2-jain}
\end{equation}
其中 $\epsilon_0=10^{-9}$ 为防止零分母的数值保护常数。针对同源外生工作负载下的算法配对归因，有如下精确分解性质：
```

### 【修订后终稿阅读版（带终稿编号）】
在带硬截止期约束的边缘计算研究中，按时完成请求比例是衡量系统服务可靠性的关键指标^[16, 28]。为在本文自然覆盖准入规则下统一衡量空间覆盖接纳与后端计算卸载的整体服务质量，设单个评估单元内全体地面终端实际生成的服务请求总数为 $G$（含未进入覆盖半径的请求），经自然覆盖准则接纳的服务请求总数为 $A$，在截止时间前成功完成的服务请求总数为 $S$。当 $G>0$ 且 $A>0$ 时，本文定义端到端截止期满足率（DSR）及其双因子分解为： \begin{equation} \mathrm{DSR}=\frac{S}{G} =\frac{A}{G}\cdot\frac{S}{A} =\alpha\cdot\eta, \label{eq:ch1-dsr-factorization} \end{equation} 其中 $\alpha=A/G$ 为自然覆盖接纳率，$\eta=S/A$ 为接纳后条件按时完成率（若极端退化下 $A=0$，约定 $\eta=0$ 且 $\mathrm{DSR}=0$）。同时，记地面终端 $m\in\mathcal{I}$ 截至时隙 $t$ 在单时隙步长阈值（$T_m\le\tau=1.0\,\mathrm{s}$）内成功完成各类请求（含计算服务请求与内容获取请求）的累计交互频次为 $c_m(t)$，全体终端的累计交互均衡性由 Jain 公平性指数^[77]衡量： \begin{equation} J(t)=\frac{\left(\sum_{m=1}^{M}c_m(t)\right)^2} {M\sum_{m=1}^{M}c_m(t)^2+\epsilon_0}, \label{eq:ch2-jain} \end{equation} 其中 $\epsilon_0=10^{-9}$ 为防止零分母的数值保护常数。针对同源外生工作负载下的算法配对归因，有如下精确分解性质：

## 4. 第二章 2.3.3 同源工作负载配对统计推断段（`latex/docs/chap02.tex`）

- **修订原因与边界处理**：补充离散事件随机仿真共同随机数（CRN）经典文献 `kleijnen1988analyzing`，与 `agarwal2021deep` 共同支撑同源外生工作负载配对评估与跨单元置信区间估计。

### 【修订前原文（LaTeX）】
```latex
\begin{proof}
由于需求到达完全由与策略动作解耦的外生工作负载种子生成，在同一评估单元 $b$ 下两策略面对完全一致的请求到达集合，故分母恒满足 $G_b^{(1)}=G_b^{(0)}=G_b>0$。当 $A_b^{(1)}>0$ 且 $A_b^{(0)}>0$ 时，将 $\bar{\eta}_b=(\eta_b^{(1)}+\eta_b^{(0)})/2$ 与 $\bar{\alpha}_b=(\alpha_b^{(1)}+\alpha_b^{(0)})/2$ 代入式~\eqref{eq:ch2-dsr-symmetric-diff} 右端并逐项展开：
\begin{align*}
    &\bar{\eta}_b\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big)+\bar{\alpha}_b\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\
    &\quad=\frac{\eta_b^{(1)}+\eta_b^{(0)}}{2}\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big)
      +\frac{\alpha_b^{(1)}+\alpha_b^{(0)}}{2}\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\
    &\quad=\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(1)}+\alpha_b^{(1)}\eta_b^{(0)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\
    &\qquad+\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(1)}\eta_b^{(0)}+\alpha_b^{(0)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\
    &\quad=\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)}
      =\frac{A_b^{(1)}}{G_b}\cdot\frac{S_b^{(1)}}{A_b^{(1)}}-\frac{A_b^{(0)}}{G_b}\cdot\frac{S_b^{(0)}}{A_b^{(0)}}
      =\frac{S_b^{(1)}-S_b^{(0)}}{G_b}=d_b,
\end{align*}
其中交叉乘积项 $\pm\frac{1}{2}\alpha_b^{(0)}\eta_b^{(1)}$ 与 $\pm\frac{1}{2}\alpha_b^{(1)}\eta_b^{(0)}$ 成对精确相消，第一项 $\bar{\eta}_b(\alpha_b^{(1)}-\alpha_b^{(0)})$ 度量前端空间覆盖接纳变化的主效应，第二项 $\bar{\alpha}_b(\eta_b^{(1)}-\eta_b^{(0)})$ 度量接纳后卸载与资源调度变化的主效应。至此，引理 2.3.1 证毕。
\end{proof}
在后续实验统计推断中，为严格消除同一训练随机种子或同一工作负载内多回合样本的聚类相关性\cite{agarwal2021deep}，本文统一以独立训练种子均值（第三章配对 $t$ 置信区间）或独立工作负载整群单元（第四、五章配对分块 Bootstrap 置信区间）对单元差值 $\{d_b\}_{b=1}^n$ 进行区间估计。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
\begin{proof}
由于需求到达完全由与策略动作解耦的外生工作负载种子生成，在同一评估单元 $b$ 下两策略面对完全一致的请求到达集合，故分母恒满足 $G_b^{(1)}=G_b^{(0)}=G_b>0$。当 $A_b^{(1)}>0$ 且 $A_b^{(0)}>0$ 时，将 $\bar{\eta}_b=(\eta_b^{(1)}+\eta_b^{(0)})/2$ 与 $\bar{\alpha}_b=(\alpha_b^{(1)}+\alpha_b^{(0)})/2$ 代入式~\eqref{eq:ch2-dsr-symmetric-diff} 右端并逐项展开：
\begin{align*}
    &\bar{\eta}_b\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big)+\bar{\alpha}_b\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\
    &\quad=\frac{\eta_b^{(1)}+\eta_b^{(0)}}{2}\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big)
      +\frac{\alpha_b^{(1)}+\alpha_b^{(0)}}{2}\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\
    &\quad=\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(1)}+\alpha_b^{(1)}\eta_b^{(0)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\
    &\qquad+\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(1)}\eta_b^{(0)}+\alpha_b^{(0)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\
    &\quad=\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)}
      =\frac{A_b^{(1)}}{G_b}\cdot\frac{S_b^{(1)}}{A_b^{(1)}}-\frac{A_b^{(0)}}{G_b}\cdot\frac{S_b^{(0)}}{A_b^{(0)}}
      =\frac{S_b^{(1)}-S_b^{(0)}}{G_b}=d_b,
\end{align*}
其中交叉乘积项 $\pm\frac{1}{2}\alpha_b^{(0)}\eta_b^{(1)}$ 与 $\pm\frac{1}{2}\alpha_b^{(1)}\eta_b^{(0)}$ 成对精确相消，第一项 $\bar{\eta}_b(\alpha_b^{(1)}-\alpha_b^{(0)})$ 度量前端空间覆盖接纳变化的主效应，第二项 $\bar{\alpha}_b(\eta_b^{(1)}-\eta_b^{(0)})$ 度量接纳后卸载与资源调度变化的主效应。至此，引理 2.3.1 证毕。
\end{proof}
在后续实验统计推断中，本文依据共同随机数（CRN）配对仿真方差缩减原理\cite{kleijnen1988analyzing}使待比较算法共享同源外生工作负载随机流，并为严格消除同一训练随机种子或同一工作负载内多回合样本的聚类相关性\cite{agarwal2021deep}，统一以独立训练种子均值（第三章配对 $t$ 置信区间）或独立工作负载整群单元（第四、五章配对分块 Bootstrap 置信区间）对单元差值 $\{d_b\}_{b=1}^n$ 进行区间估计。
```

### 【修订后终稿阅读版（带终稿编号）】
\begin{proof} 由于需求到达完全由与策略动作解耦的外生工作负载种子生成，在同一评估单元 $b$ 下两策略面对完全一致的请求到达集合，故分母恒满足 $G_b^{(1)}=G_b^{(0)}=G_b>0$。当 $A_b^{(1)}>0$ 且 $A_b^{(0)}>0$ 时，将 $\bar{\eta}_b=(\eta_b^{(1)}+\eta_b^{(0)})/2$ 与 $\bar{\alpha}_b=(\alpha_b^{(1)}+\alpha_b^{(0)})/2$ 代入式 \eqref{eq:ch2-dsr-symmetric-diff} 右端并逐项展开： \begin{align*} &\bar{\eta}_b\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big)+\bar{\alpha}_b\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\ &\quad=\frac{\eta_b^{(1)}+\eta_b^{(0)}}{2}\big(\alpha_b^{(1)}-\alpha_b^{(0)}\big) +\frac{\alpha_b^{(1)}+\alpha_b^{(0)}}{2}\big(\eta_b^{(1)}-\eta_b^{(0)}\big) \\ &\quad=\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(1)}+\alpha_b^{(1)}\eta_b^{(0)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\ &\qquad+\frac{1}{2}\Big(\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(1)}\eta_b^{(0)}+\alpha_b^{(0)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)}\Big) \\ &\quad=\alpha_b^{(1)}\eta_b^{(1)}-\alpha_b^{(0)}\eta_b^{(0)} =\frac{A_b^{(1)}}{G_b}\cdot\frac{S_b^{(1)}}{A_b^{(1)}}-\frac{A_b^{(0)}}{G_b}\cdot\frac{S_b^{(0)}}{A_b^{(0)}} =\frac{S_b^{(1)}-S_b^{(0)}}{G_b}=d_b, \end{align*} 其中交叉乘积项 $\pm\frac{1}{2}\alpha_b^{(0)}\eta_b^{(1)}$ 与 $\pm\frac{1}{2}\alpha_b^{(1)}\eta_b^{(0)}$ 成对精确相消，第一项 $\bar{\eta}_b(\alpha_b^{(1)}-\alpha_b^{(0)})$ 度量前端空间覆盖接纳变化的主效应，第二项 $\bar{\alpha}_b(\eta_b^{(1)}-\eta_b^{(0)})$ 度量接纳后卸载与资源调度变化的主效应。至此，引理 2.3.1 证毕。 \end{proof} 在后续实验统计推断中，本文依据共同随机数（CRN）配对仿真方差缩减原理^[74]使待比较算法共享同源外生工作负载随机流，并为严格消除同一训练随机种子或同一工作负载内多回合样本的聚类相关性^[59]，统一以独立训练种子均值（第三章配对 $t$ 置信区间）或独立工作负载整群单元（第四、五章配对分块 Bootstrap 置信区间）对单元差值 $\{d_b\}_{b=1}^n$ 进行区间估计。

## 5. 第二章 2.4 多时隙闭环 POMDP / Dec-POMDP 建模段（`latex/docs/chap02.tex`）

- **修订原因与边界处理**：补充分散式部分可观测马尔可夫决策过程（Dec-POMDP）奠基文献 `bernstein2002complexity`，消除仅用单智能体MDP与完全可观测马尔可夫博弈文献支撑 Dec-POMDP 的缺口。

### 【修订前原文（LaTeX）】
```latex
为求解上述空地协同序贯控制问题，将多时隙闭环控制统一表示为有限时域部分可观测马尔可夫决策过程（POMDP / Dec-POMDP）\cite{sutton2018reinforcement,littman1994markov}。设时隙 $t\in\{0,\ldots,T-1\}$ 系统底层状态为 $s_t\in\mathcal{S}$，控制器（第三章为各无人机分散式 Actor，第五章为宏基站集中式候选级策略）依据可获取观测信息采样动作 $a_t\sim\pi_\theta(\cdot\mid o_t)$，环境按状态转移核 $P(s_{t+1}\mid s_t,a_t)$ 演化并反馈即时奖励 $r_t$。以折扣因子 $\gamma\in(0,1)$ 定义有限时域期望累计折扣回报目标：
\begin{equation}
    J(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
    \label{eq:ch2-return}
\end{equation}
本文在线策略优化算法均以广义优势估计（GAE）\cite{schulman2015high}与近端策略优化（PPO / MAPPO）\cite{schulman2017proximal,yu2022surprising}为通用参数更新框架：利用参数化价值网络 $V_\phi$ 构造时序差分残差 $\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)$（$d_t\in\{0,1\}$ 为回合终止指示）及指数加权优势估计 $\widehat{A}_t=\sum_{l\ge 0}(\gamma\lambda_{\mathrm{GAE}})^l\big(\prod_{i=0}^{l-1}(1-d_{t+i})\big)\delta_{t+l}$，并通过新旧策略重要性概率比 $\rho_t(\theta)=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$ 优化裁剪代理目标：
\begin{equation}
    L_{\mathrm{clip}}(\theta)=\mathbb{E}_{\pi_{\theta_{\mathrm{old}}}}\left[
       \min\Big(\rho_t(\theta)\widehat{A}_t,\,
       \operatorname{clip}\big(\rho_t(\theta),1-\varepsilon,1+\varepsilon\big)\widehat{A}_t\Big)\right].
    \label{eq:ch2-ppo-clip}
\end{equation}
至于面向不同协议瓶颈的具体观测槽位扩展编码、上下层注意力/精简协同架构（第三章 3.3 节），以及跨时隙串联排队下的候选槽位置换同变双分支期望反馈网络、两轮规划蒸馏与共同随机数反事实辅助微调机制（第五章 5.3～5.4 节），将在后续各章结合具体控制问题专门建立。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
为求解上述空地协同序贯控制问题，将多时隙闭环控制统一表示为马尔可夫博弈框架下的有限时域部分可观测或分散式部分可观测马尔可夫决策过程（POMDP / Dec-POMDP）\cite{sutton2018reinforcement,littman1994markov,bernstein2002complexity}。设时隙 $t\in\{0,\ldots,T-1\}$ 系统底层状态为 $s_t\in\mathcal{S}$，控制器（第三章为各无人机分散式 Actor，第五章为宏基站集中式候选级策略）依据可获取观测信息采样动作 $a_t\sim\pi_\theta(\cdot\mid o_t)$，环境按状态转移核 $P(s_{t+1}\mid s_t,a_t)$ 演化并反馈即时奖励 $r_t$。以折扣因子 $\gamma\in(0,1)$ 定义有限时域期望累计折扣回报目标：
\begin{equation}
    J(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
    \label{eq:ch2-return}
\end{equation}
本文在线策略优化算法均以广义优势估计（GAE）\cite{schulman2015high}与近端策略优化（PPO / MAPPO）\cite{schulman2017proximal,yu2022surprising}为通用参数更新框架：利用参数化价值网络 $V_\phi$ 构造时序差分残差 $\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)$（$d_t\in\{0,1\}$ 为回合终止指示）及指数加权优势估计 $\widehat{A}_t=\sum_{l\ge 0}(\gamma\lambda_{\mathrm{GAE}})^l\big(\prod_{i=0}^{l-1}(1-d_{t+i})\big)\delta_{t+l}$，并通过新旧策略重要性概率比 $\rho_t(\theta)=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$ 优化裁剪代理目标：
\begin{equation}
    L_{\mathrm{clip}}(\theta)=\mathbb{E}_{\pi_{\theta_{\mathrm{old}}}}\left[
       \min\Big(\rho_t(\theta)\widehat{A}_t,\,
       \operatorname{clip}\big(\rho_t(\theta),1-\varepsilon,1+\varepsilon\big)\widehat{A}_t\Big)\right].
    \label{eq:ch2-ppo-clip}
\end{equation}
至于面向不同协议瓶颈的具体观测槽位扩展编码、上下层注意力/精简协同架构（第三章 3.3 节），以及跨时隙串联排队下的候选槽位置换同变双分支期望反馈网络、两轮规划蒸馏与共同随机数反事实辅助微调机制（第五章 5.3～5.4 节），将在后续各章结合具体控制问题专门建立。
```

### 【修订后终稿阅读版（带终稿编号）】
为求解上述空地协同序贯控制问题，将多时隙闭环控制统一表示为马尔可夫博弈框架下的有限时域部分可观测或分散式部分可观测马尔可夫决策过程（POMDP / Dec-POMDP）^[38, 51,52]。设时隙 $t\in\{0,\ldots,T-1\}$ 系统底层状态为 $s_t\in\mathcal{S}$，控制器（第三章为各无人机分散式 Actor，第五章为宏基站集中式候选级策略）依据可获取观测信息采样动作 $a_t\sim\pi_\theta(\cdot\mid o_t)$，环境按状态转移核 $P(s_{t+1}\mid s_t,a_t)$ 演化并反馈即时奖励 $r_t$。以折扣因子 $\gamma\in(0,1)$ 定义有限时域期望累计折扣回报目标： \begin{equation} J(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right]. \label{eq:ch2-return} \end{equation} 本文在线策略优化算法均以广义优势估计（GAE）^[49]与近端策略优化（PPO / MAPPO）^[50, 57]为通用参数更新框架：利用参数化价值网络 $V_\phi$ 构造时序差分残差 $\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)$（$d_t\in\{0,1\}$ 为回合终止指示）及指数加权优势估计 $\widehat{A}_t=\sum_{l\ge 0}(\gamma\lambda_{\mathrm{GAE}})^l\big(\prod_{i=0}^{l-1}(1-d_{t+i})\big)\delta_{t+l}$，并通过新旧策略重要性概率比 $\rho_t(\theta)=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$ 优化裁剪代理目标： \begin{equation} L_{\mathrm{clip}}(\theta)=\mathbb{E}_{\pi_{\theta_{\mathrm{old}}}}\left[ \min\Big(\rho_t(\theta)\widehat{A}_t,\, \operatorname{clip}\big(\rho_t(\theta),1-\varepsilon,1+\varepsilon\big)\widehat{A}_t\Big)\right]. \label{eq:ch2-ppo-clip} \end{equation} 至于面向不同协议瓶颈的具体观测槽位扩展编码、上下层注意力/精简协同架构（第三章 3.3 节），以及跨时隙串联排队下的候选槽位置换同变双分支期望反馈网络、两轮规划蒸馏与共同随机数反事实辅助微调机制（第五章 5.3～5.4 节），将在后续各章结合具体控制问题专门建立。

## 6. 第三章 3.1 引言（第 1–4 段）（`latex/docs/chap03.tex`）

- **修订原因与边界处理**：（1）首句移除单机IRS文献 `qin2023joint` 与单机电力巡检文献 `li2026sensing`，改引多UAV硬截止期与覆盖协同文献 `zhan2021multiuav, wang2026ccah`；（2）第二段以全文核验的 `bernstein2002complexity, li2024robust` 支撑分散式局部关联观测限制，并与编码全局/全场用户的 `you2026soft, zhang2026dualtimescale` 明确对比；（3）第三段移除挂在本文自定义协议 I 时序句末的 `tao2026online`，明确协议 I 为本文设定；（4）第四段将“早期文献中常见的”收紧为“部分简化模型中的全区域无条件关联假设”。

### 【修订前原文（LaTeX）】
```latex
在空地协同边缘计算场景中，无人机集群的空间几何部署直接决定了哪些地面终端需求能够进入后端传输与计算流程\cite{wu2018joint,qin2023joint,li2026sensing}。用户终端只有进入至少一架无人机的物理接入覆盖半径，其服务请求才具备上行传输、跨机分配与算力执行的条件；对于尚未进入覆盖范围的请求，即便集群总体机载算力充裕，后端任务分配层也没有可调度的输入。本文将这一几何准入约束称为自然覆盖接纳：终端接纳严格由实时欧氏距离与固定覆盖半径决定，不因请求临近截止时间、邻近无人机负载较轻或地面宏基站算力空闲而人为放宽。

在自然覆盖接纳规则下，上层轨迹策略的局部观测范围直接制约多智能体强化学习可习得的空间控制规律\cite{wang2023bandwidth,ren2022enabling,chen2024joint}。若局部观测仅编码当前已关联至本机的终端，策略网络虽能比较覆盖圆盘内部终端的距离与请求特征，却无法辨别覆盖圆盘外部的邻近空域究竟聚集了大量待服务热点，还是处于无需求状态。因高比例请求未覆盖而产生的低服务率团队奖励仅能告知策略“当前部署不佳”，却无法在局部观测空间中提供指向未覆盖需求热点的空间梯度信号。这种性能受限源于输入构造阶段的信息截断，而非神经网络参数容量不足：单纯增加隐藏层宽度或注意力头数无法恢复已在观测映射中被丢弃的外部需求位置。

围绕固定服务半径下无人机集群的需求感知协同轨迹规划问题，本章在第二章建立的空地协同统一模型基础上，首先针对协议 I（单时隙批量结算与服务缓存耦合）明确单步移动前结算与移动后拓扑演化的因果时序及动态缓存规则\cite{tao2026online}，并从理论上证明仅含已关联终端观测对未覆盖需求的策略梯度盲区性质；其次构建上层分散式部分可观测马尔可夫决策过程（Dec-POMDP），在保持固定观测槽位维度、网络拓扑与 $100\,\mathrm{m}$ 物理覆盖半径完全不变的前提下，提出按距离排序补入 $460\,\mathrm{m}$ 感知范围内未覆盖终端的预接纳需求扩展观测机制，并完整给出上层 Attention-MAPPO 与下层请求级卸载策略的协同训练流程；最后通过分层架构基准筛选、探索性实验与全新种子独立确认实验，定量检验预接纳观测扩展对自然接纳率 $\alpha$、接纳后条件完成率 $\eta$ 及端到端截止期满足率（DSR）的作用机理与信息边界。

需强调的是，本文不采用早期文献中常见的全连接强制关联假设替代自然覆盖。强制关联允许覆盖半径之外的终端直接接入最近无人机，从问题定义上消除了“空间未接纳”这一核心失败模式。在本章的自然覆盖协议下，未覆盖服务请求严格计入 DSR 分母 $G$ 而不进入下层卸载集合，上层轨迹控制必须通过后续时隙的受限机动改善空间覆盖，而不能依赖评估器越界补足接入。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
在空地协同边缘计算场景中，无人机集群的空间几何部署直接决定了哪些地面终端需求能够进入后端传输与计算流程\cite{wu2018joint,zhan2021multiuav,wang2026ccah}。用户终端只有进入至少一架无人机的物理接入覆盖半径，其服务请求才具备上行传输、跨机分配与算力执行的条件；对于尚未进入覆盖范围的请求，即便集群总体机载算力充裕，后端任务分配层也没有可调度的输入。本文将这一几何准入约束称为自然覆盖接纳：终端接纳严格由实时欧氏距离与固定覆盖半径决定，不因请求临近截止时间、邻近无人机负载较轻或地面宏基站算力空闲而人为放宽。

在自然覆盖接纳规则下，上层轨迹策略的局部观测范围直接制约分散式多智能体强化学习可习得的空间控制规律\cite{bernstein2002complexity,li2024robust}。既有无人机辅助边缘计算强化学习研究或结合分层与自注意力机制编码全局/全场用户状态以协调轨迹、缓存与卸载\cite{wang2023bandwidth,ren2022enabling,chen2024joint,you2026soft,zhang2026dualtimescale}，或在分散式执行阶段令每架无人机仅观测当前已服务关联的用户集合\cite{li2024robust}。若局部观测仅编码当前已关联至本机的终端，策略网络虽能比较覆盖圆盘内部终端的距离与请求特征，却无法辨别覆盖圆盘外部的邻近空域究竟聚集了大量待服务热点，还是处于无需求状态。因高比例请求未覆盖而产生的低服务率团队奖励仅能告知策略“当前部署不佳”，却无法在局部观测空间中提供指向未覆盖需求热点的空间梯度信号。这种性能受限源于输入构造阶段的信息截断，而非神经网络参数容量不足：单纯增加隐藏层宽度或注意力头数无法恢复已在观测映射中被丢弃的外部需求位置。

围绕固定服务半径下无人机集群的需求感知协同轨迹规划问题，本章在第二章建立的空地协同统一模型基础上，首先针对协议 I（单时隙批量结算与服务缓存耦合）明确本文设定的单步移动前结算与移动后拓扑演化因果时序及动态缓存更新规则，并从理论上证明仅含已关联终端观测对未覆盖需求的策略梯度盲区性质；其次构建上层分散式部分可观测马尔可夫决策过程（Dec-POMDP），在保持固定观测槽位维度、网络拓扑与 $100\,\mathrm{m}$ 物理覆盖半径完全不变的前提下，提出按距离排序补入 $460\,\mathrm{m}$ 感知范围内未覆盖终端的预接纳需求扩展观测机制，并完整给出上层 Attention-MAPPO 与下层请求级卸载策略的协同训练流程；最后通过分层架构基准筛选、探索性实验与全新种子独立确认实验，定量检验预接纳观测扩展对自然接纳率 $\alpha$、接纳后条件完成率 $\eta$ 及端到端截止期满足率（DSR）的作用机理与信息边界。

需强调的是，本文不采用部分简化模型中的全区域无条件关联假设替代自然覆盖。无条件关联允许覆盖半径之外的终端直接接入最近无人机，从问题定义上消除了“空间未接纳”这一前端失败模式。在本章的自然覆盖协议下，未覆盖服务请求严格计入 DSR 分母 $G$ 而不进入下层卸载集合，上层轨迹控制必须通过后续时隙的受限机动改善空间覆盖，而不能依赖评估器越界补足接入。
```

### 【修订后终稿阅读版（带终稿编号）】
在空地协同边缘计算场景中，无人机集群的空间几何部署直接决定了哪些地面终端需求能够进入后端传输与计算流程^[12, 15,16]。用户终端只有进入至少一架无人机的物理接入覆盖半径，其服务请求才具备上行传输、跨机分配与算力执行的条件；对于尚未进入覆盖范围的请求，即便集群总体机载算力充裕，后端任务分配层也没有可调度的输入。本文将这一几何准入约束称为自然覆盖接纳：终端接纳严格由实时欧氏距离与固定覆盖半径决定，不因请求临近截止时间、邻近无人机负载较轻或地面宏基站算力空闲而人为放宽。 在自然覆盖接纳规则下，上层轨迹策略的局部观测范围直接制约分散式多智能体强化学习可习得的空间控制规律^[24, 52]。既有无人机辅助边缘计算强化学习研究或结合分层与自注意力机制编码全局/全场用户状态以协调轨迹、缓存与卸载^[13, 19-22]，或在分散式执行阶段令每架无人机仅观测当前已服务关联的用户集合^[24]。若局部观测仅编码当前已关联至本机的终端，策略网络虽能比较覆盖圆盘内部终端的距离与请求特征，却无法辨别覆盖圆盘外部的邻近空域究竟聚集了大量待服务热点，还是处于无需求状态。因高比例请求未覆盖而产生的低服务率团队奖励仅能告知策略“当前部署不佳”，却无法在局部观测空间中提供指向未覆盖需求热点的空间梯度信号。这种性能受限源于输入构造阶段的信息截断，而非神经网络参数容量不足：单纯增加隐藏层宽度或注意力头数无法恢复已在观测映射中被丢弃的外部需求位置。 围绕固定服务半径下无人机集群的需求感知协同轨迹规划问题，本章在第二章建立的空地协同统一模型基础上，首先针对协议 I（单时隙批量结算与服务缓存耦合）明确本文设定的单步移动前结算与移动后拓扑演化因果时序及动态缓存更新规则，并从理论上证明仅含已关联终端观测对未覆盖需求的策略梯度盲区性质；其次构建上层分散式部分可观测马尔可夫决策过程（Dec-POMDP），在保持固定观测槽位维度、网络拓扑与 $100\,\mathrm{m}$ 物理覆盖半径完全不变的前提下，提出按距离排序补入 $460\,\mathrm{m}$ 感知范围内未覆盖终端的预接纳需求扩展观测机制，并完整给出上层 Attention-MAPPO 与下层请求级卸载策略的协同训练流程；最后通过分层架构基准筛选、探索性实验与全新种子独立确认实验，定量检验预接纳观测扩展对自然接纳率 $\alpha$、接纳后条件完成率 $\eta$ 及端到端截止期满足率（DSR）的作用机理与信息边界。 需强调的是，本文不采用部分简化模型中的全区域无条件关联假设替代自然覆盖。无条件关联允许覆盖半径之外的终端直接接入最近无人机，从问题定义上消除了“空间未接纳”这一前端失败模式。在本章的自然覆盖协议下，未覆盖服务请求严格计入 DSR 分母 $G$ 而不进入下层卸载集合，上层轨迹控制必须通过后续时隙的受限机动改善空间覆盖，而不能依赖评估器越界补足接入。

## 7. 第三章 3.3.1 上层分散式部分可观测马尔可夫决策过程建模（第 1 段）（`latex/docs/chap03.tex`）

- **修订原因与边界处理**：在七元组 Dec-POMDP 形式化定义处补充经典文献 `bernstein2002complexity`。

### 【修订前原文（LaTeX）】
```latex
将上层多无人机协同轨迹规划建模为七元组 $\langle\mathcal{U},\allowbreak\mathcal{S},\allowbreak\{\mathcal{O}_u\}_{u\in\mathcal{U}},\allowbreak\{\mathcal{Z}_u\}_{u\in\mathcal{U}},\allowbreak P,\allowbreak\{r_u\}_{u\in\mathcal{U}},\allowbreak\gamma\rangle$ 描述的分散式部分可观测马尔可夫决策过程（Dec-POMDP）。其中，$\mathcal{U}=\{1,\ldots,N\}$ 为无人机智能体集合（严格区别于地面终端集合 $\mathcal{I}$），$\mathcal{S}$ 为包含全体无人机与终端位置、机载缓存状态及业务请求属性的底层环境状态空间，$\mathcal{O}_u\subset\mathbb{R}^{295}$ 为受感知半径 $R_s$ 与固定槽位限制的局部观测空间，$\mathcal{Z}_u=\mathbb{R}^2$ 为连续原始轨迹动作空间，$\gamma=0.99$ 为长期折扣因子。在集中式训练分散式执行（CTDE）范式下，各无人机在执行阶段仅依据局部观测 $o_{u,t}\in\mathcal{O}_u$ 共享同一组 Actor 参数决策，而在训练阶段由集中式 Critic 聚合当步五架无人机的联合观测张量 $\mathbf{o}_t=(o_{1,t},\ldots,o_{N,t})$ 评估状态价值（不额外注入局部观测之外的未覆盖终端特权坐标）。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
将上层多无人机协同轨迹规划建模为七元组 $\langle\mathcal{U},\allowbreak\mathcal{S},\allowbreak\{\mathcal{O}_u\}_{u\in\mathcal{U}},\allowbreak\{\mathcal{Z}_u\}_{u\in\mathcal{U}},\allowbreak P,\allowbreak\{r_u\}_{u\in\mathcal{U}},\allowbreak\gamma\rangle$ 描述的分散式部分可观测马尔可夫决策过程（Dec-POMDP）\cite{bernstein2002complexity}。其中，$\mathcal{U}=\{1,\ldots,N\}$ 为无人机智能体集合（严格区别于地面终端集合 $\mathcal{I}$），$\mathcal{S}$ 为包含全体无人机与终端位置、机载缓存状态及业务请求属性的底层环境状态空间，$\mathcal{O}_u\subset\mathbb{R}^{295}$ 为受感知半径 $R_s$ 与固定槽位限制的局部观测空间，$\mathcal{Z}_u=\mathbb{R}^2$ 为连续原始轨迹动作空间，$\gamma=0.99$ 为长期折扣因子。在集中式训练分散式执行（CTDE）范式下，各无人机在执行阶段仅依据局部观测 $o_{u,t}\in\mathcal{O}_u$ 共享同一组 Actor 参数决策，而在训练阶段由集中式 Critic 聚合当步五架无人机的联合观测张量 $\mathbf{o}_t=(o_{1,t},\ldots,o_{N,t})$ 评估状态价值（不额外注入局部观测之外的未覆盖终端特权坐标）。
```

### 【修订后终稿阅读版（带终稿编号）】
将上层多无人机协同轨迹规划建模为七元组 $\langle\mathcal{U},\mathcal{S},\{\mathcal{O}_u\}_{u\in\mathcal{U}},\{\mathcal{Z}_u\}_{u\in\mathcal{U}}, P,\{r_u\}_{u\in\mathcal{U}},\gamma\rangle$ 描述的分散式部分可观测马尔可夫决策过程（Dec-POMDP）^[52]。其中，$\mathcal{U}=\{1,\ldots,N\}$ 为无人机智能体集合（严格区别于地面终端集合 $\mathcal{I}$），$\mathcal{S}$ 为包含全体无人机与终端位置、机载缓存状态及业务请求属性的底层环境状态空间，$\mathcal{O}_u\subset\mathbb{R}^{295}$ 为受感知半径 $R_s$ 与固定槽位限制的局部观测空间，$\mathcal{Z}_u=\mathbb{R}^2$ 为连续原始轨迹动作空间，$\gamma=0.99$ 为长期折扣因子。在集中式训练分散式执行（CTDE）范式下，各无人机在执行阶段仅依据局部观测 $o_{u,t}\in\mathcal{O}_u$ 共享同一组 Actor 参数决策，而在训练阶段由集中式 Critic 聚合当步五架无人机的联合观测张量 $\mathbf{o}_t=(o_{1,t},\ldots,o_{N,t})$ 评估状态价值（不额外注入局部观测之外的未覆盖终端特权坐标）。

## 8. 第四章 4.1 引言（第 1 段）（`latex/docs/chap04.tex`）

- **修订原因与边界处理**：（1）首句移除单无人机文献 `zhou2018computation, bai2019energy`，改引空地多节点任务分担文献 `yu2020joint, yuan2022computation, you2026soft`；（2）第二句将纯地面MEC文献 `kim2023joint, tang2025collaborative` 从“接入无人机选择协作UAV/MBS”移至后一分句“改变缓存回源开销、跨节点转发时延与计算负载”，并在无人机多路径选择处补入 `wang2026ccah, wang2024joint`；（3）第三句明确区分多主体负载竞争背景类比与本文协议 I 的批量等份算力共享机制。

### 【修订前原文（LaTeX）】
```latex
第三章研究无人机集群如何通过空间部署接纳地面需求，本章进一步研究集群如何分担已经接纳的计算任务\cite{zhou2018computation,bai2019energy,yuan2022computation}。请求接入某架无人机后，其执行节点仍可选择来源本机、允许的协作无人机或地面 MBS\cite{zhou2022twotimescale,kim2023joint,tang2025collaborative}。执行位置会改变回源、机间转发和机载计算负载。该问题不仅涉及为单个请求选择最快节点，还涉及选择后整批请求如何分享各机算力\cite{chen2016efficient,huang2026madr,you2026soft}。一项迁移可能使目标请求提前完成，也可能同时使迁入节点上多个原有请求超时。因此，跨机任务分配需要在同一执行模型中考虑全批次影响。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
第三章研究无人机集群如何通过空间部署接纳地面需求，本章进一步研究空地协同节点如何分担已经接纳的计算任务\cite{yu2020joint,yuan2022computation,you2026soft}。请求接入某架无人机后，其执行节点仍可选择来源本机、允许的协作无人机或地面 MBS\cite{zhou2022twotimescale,wang2026ccah,wang2024joint}；执行位置的选择会同时改变服务程序缓存回源开销、跨节点转发时延与机载计算负载\cite{kim2023joint,tang2025collaborative}。与多主体资源竞争及负载协同问题类似\cite{chen2016efficient,huang2026madr}，该决策不仅涉及为单个请求选择最快节点，在本文协议 I 的批量等份算力共享机制下还直接决定整批已接纳请求如何分摊各机算力：一项跨机迁移可能使被迁请求自身提前完成，却同时稀释迁入节点的分摊算力并导致该节点上多个原有请求越过截止期。因此，跨机任务分配需要在同一冻结快照执行模型中评估全批次耦合影响。
```

### 【修订后终稿阅读版（带终稿编号）】
第三章研究无人机集群如何通过空间部署接纳地面需求，本章进一步研究空地协同节点如何分担已经接纳的计算任务^[9, 13,14]。请求接入某架无人机后，其执行节点仍可选择来源本机、允许的协作无人机或地面 MBS^[10-12]；执行位置的选择会同时改变服务程序缓存回源开销、跨节点转发时延与机载计算负载^[33,34]。与多主体资源竞争及负载协同问题类似^[23, 31]，该决策不仅涉及为单个请求选择最快节点，在本文协议 I 的批量等份算力共享机制下还直接决定整批已接纳请求如何分摊各机算力：一项跨机迁移可能使被迁请求自身提前完成，却同时稀释迁入节点的分摊算力并导致该节点上多个原有请求越过截止期。因此，跨机任务分配需要在同一冻结快照执行模型中评估全批次耦合影响。

## 9. 第四章 4.3.1 Iterative-Base 基线与势函数性质对比段（`latex/docs/chap04.tex`）

- **修订原因与边界处理**：改为显式正向对比表述：将具有精确势函数或序数势函数从而保证自利更新收敛的经典博弈 `monderer1996potential, chen2016efficient` 与本章异构截止期、异构计算周期及批量等份算力共享下的二元字典序个体代价 $f_m(\mathbf{a})$ 明确区分。

### 【修订前原文（LaTeX）】
```latex
Iterative-Base 从同一个贪心分配出发，重复枚举单请求迁移，筛选自身代价严格改善的选项，并按自身差值元组、请求编号和目标编号择优。在异构截止时间与异构计算周期并存的拥塞博弈中，不同请求的个体字典序代价 $f_m(\mathbf{a})$ 一般不存在精确全局势函数\cite{monderer1996potential,chen2016efficient}，自身变化可能使整体目标变差，也可能引发有限状态环路。因此实现显式记录已访问分配集合，以无自身改善、环路守卫或轮数预算退出，不把其终止自动解释为系统目标的邻域最优。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
Iterative-Base 从同一个贪心分配出发，重复枚举单请求迁移，筛选自身代价严格改善的选项，并按自身差值元组、请求编号和目标编号择优。不同于具有精确势函数或序数势函数从而保证自利改进收敛的同质/无线干扰卸载博弈\cite{monderer1996potential,chen2016efficient}，在本章异构截止时间、异构计算周期与批量等份算力共享并存的条件下，不同请求的个体二元字典序代价 $f_m(\mathbf{a})$ 并不对应与系统全局目标 $F(\mathbf{a})$ 一致的精确势函数：单请求自身改善可能使系统整体超时数恶化（如表~\ref{tab:ch4-externality-example} 所示），也可能在离散状态空间中引发有限状态环路。因此实现显式记录已访问分配集合，以无自身改善、环路守卫或轮数预算退出，不把其终止自动解释为系统目标的邻域最优。
```

### 【修订后终稿阅读版（带终稿编号）】
Iterative-Base 从同一个贪心分配出发，重复枚举单请求迁移，筛选自身代价严格改善的选项，并按自身差值元组、请求编号和目标编号择优。不同于具有精确势函数或序数势函数从而保证自利改进收敛的同质/无线干扰卸载博弈^[30,31]，在本章异构截止时间、异构计算周期与批量等份算力共享并存的条件下，不同请求的个体二元字典序代价 $f_m(\mathbf{a})$ 并不对应与系统全局目标 $F(\mathbf{a})$ 一致的精确势函数：单请求自身改善可能使系统整体超时数恶化（如表 \ref{tab:ch4-externality-example} 所示），也可能在离散状态空间中引发有限状态环路。因此实现显式记录已访问分配集合，以无自身改善、环路守卫或轮数预算退出，不把其终止自动解释为系统目标的邻域最优。

## 10. 第五章 5.1 引言（第 1–2 段）（`latex/docs/chap05.tex`）

- **修订原因与边界处理**：（1）第一段将不含持续队列的 `li2024computing` 替换为全文含显式 Task Queuing Model 的 `tao2026online`；（2）第二段将基础方法组件（DAgger与策略蒸馏 `ross2011dagger, rusu2015distillation`、CRN `kleijnen1988analyzing`、PPO-GAE `schulman2015high, schulman2017proximal`、学习型MPC思想 `hewing2020learning`）前置交代，避免把本章原创的三阶段协同控制框架误归于基础算法文献。

### 【修订前原文（LaTeX）】
```latex
第三章证明了预接纳需求可见性对改善无人机集群空间覆盖接纳的作用，第四章进一步刻画了给定位置与请求集合下机载批量算力竞争的二元字典序重分配余量。然而，在连续突发到达的实际边缘计算服务中，未完成的无线传输与计算工作量往往跨时隙持久保留\cite{neely2010stochastic,nguyen2024deadline,li2024computing}：当前时隙的空间位置与卸载分配不仅决定本步任务的即刻处理速率，还会通过上传队列、转发队列与机载 CPU 队列的跨步积压深刻影响后续到达任务的等待延迟与过期风险。若控制器仅优化当前单步批次而忽略跨时隙排队耦合，极易在业务突发高峰期诱发严重的级联阻塞。为此，本章在第二章建立的协议 II（跨时隙释放时间工作守恒 EDF 串联排队协议）下，系统研究突发请求驱动的轨迹与卸载联合控制问题。

如第二章图~\ref{fig:ch2-dual-protocols} 与表~\ref{tab:ch2-two-protocols} 所示，协议 II 保持五架无人机、一百个地面终端、一座地面宏基站、$100\,\mathrm{m}$ 物理覆盖半径与 $200\,\mathrm{m}$ 最小安全间距不变，但将协议 I 的单时隙批量结算扩展为保留跨时隙上传、转发与节点先占式最早截止期优先（EDF）计算进度的持续排队网络，并包含高峰到达后的完整排空结算阶段；所有实验比较均严格限定在相同协议 II 仿真器与同源确认工作负载内部，不与协议 I 下的单步或快照指标跨协议拼接。针对该持续排队系统中长视距信用分配困难与在线规划耗时受限的双重挑战，本章提出一套由“两轮数据聚合（DAgger）规划知识蒸馏、共同随机数（CRN）短视界反事实辅助近端策略优化（PPO）微调、以及神经引导 Top-6 模型预测控制（MPC）”构成的三阶段协同控制框架\cite{schulman2017proximal,schulman2015high,ross2011dagger,hewing2020learning}，系统检验各核心环节对提升端到端截止期满足率与降低在线决策耗时的独立贡献。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
第三章证明了预接纳需求可见性对改善无人机集群空间覆盖接纳的作用，第四章进一步刻画了给定位置与请求集合下机载批量算力竞争的二元字典序重分配余量。然而，在连续突发到达的实际边缘计算服务中，未完成的无线传输与计算工作量往往以动态队列形式跨时隙持久保留\cite{neely2010stochastic,nguyen2024deadline,tao2026online}：当前时隙的空间位置与卸载分配不仅决定本步任务的即刻处理速率，还会通过上传队列、转发队列与机载 CPU 队列的跨步积压深刻影响后续到达任务的等待延迟与过期风险。若控制器仅优化当前单步批次而忽略跨时隙排队耦合，极易在业务突发高峰期诱发严重的级联阻塞。为此，本章在第二章建立的协议 II（跨时隙释放时间工作守恒 EDF 串联排队协议）下，系统研究突发请求驱动的轨迹与卸载联合控制问题。

如第二章图~\ref{fig:ch2-dual-protocols} 与表~\ref{tab:ch2-two-protocols} 所示，协议 II 保持五架无人机、一百个地面终端、一座地面宏基站、$100\,\mathrm{m}$ 物理覆盖半径与 $200\,\mathrm{m}$ 最小安全间距不变，但将协议 I 的单时隙批量结算扩展为保留跨时隙上传、转发与节点先占式最早截止期优先（EDF）计算进度的持续排队网络，并包含高峰到达后的完整排空结算阶段；所有实验比较均严格限定在相同协议 II 仿真器与同源确认工作负载内部，不与协议 I 下的单步或快照指标跨协议拼接。针对该持续排队系统中长视距信用分配困难与在线规划耗时受限的双重挑战，结合数据聚合（DAgger）与策略蒸馏\cite{ross2011dagger,rusu2015distillation}、共同随机数（CRN）方差缩减\cite{kleijnen1988analyzing}、近端策略优化（PPO-GAE）\cite{schulman2015high,schulman2017proximal}以及学习型模型预测控制思想\cite{hewing2020learning}，本章提出一套由“两轮数据聚合规划知识蒸馏、共同随机数短视界反事实辅助 PPO 微调、以及神经引导 Top-6 模型预测控制（MPC）”构成的三阶段协同控制框架，系统检验各核心环节对提升端到端截止期满足率与降低在线决策耗时的独立贡献。
```

### 【修订后终稿阅读版（带终稿编号）】
第三章证明了预接纳需求可见性对改善无人机集群空间覆盖接纳的作用，第四章进一步刻画了给定位置与请求集合下机载批量算力竞争的二元字典序重分配余量。然而，在连续突发到达的实际边缘计算服务中，未完成的无线传输与计算工作量往往以动态队列形式跨时隙持久保留^[28, 35, 67]：当前时隙的空间位置与卸载分配不仅决定本步任务的即刻处理速率，还会通过上传队列、转发队列与机载 CPU 队列的跨步积压深刻影响后续到达任务的等待延迟与过期风险。若控制器仅优化当前单步批次而忽略跨时隙排队耦合，极易在业务突发高峰期诱发严重的级联阻塞。为此，本章在第二章建立的协议 II（跨时隙释放时间工作守恒 EDF 串联排队协议）下，系统研究突发请求驱动的轨迹与卸载联合控制问题。 如第二章图 \ref{fig:ch2-dual-protocols} 与表 \ref{tab:ch2-two-protocols} 所示，协议 II 保持五架无人机、一百个地面终端、一座地面宏基站、$100\,\mathrm{m}$ 物理覆盖半径与 $200\,\mathrm{m}$ 最小安全间距不变，但将协议 I 的单时隙批量结算扩展为保留跨时隙上传、转发与节点先占式最早截止期优先（EDF）计算进度的持续排队网络，并包含高峰到达后的完整排空结算阶段；所有实验比较均严格限定在相同协议 II 仿真器与同源确认工作负载内部，不与协议 I 下的单步或快照指标跨协议拼接。针对该持续排队系统中长视距信用分配困难与在线规划耗时受限的双重挑战，结合数据聚合（DAgger）与策略蒸馏^[71,72]、共同随机数（CRN）方差缩减^[74]、近端策略优化（PPO-GAE）^[49,50]以及学习型模型预测控制思想^[69]，本章提出一套由“两轮数据聚合规划知识蒸馏、共同随机数短视界反事实辅助 PPO 微调、以及神经引导 Top-6 模型预测控制（MPC）”构成的三阶段协同控制框架，系统检验各核心环节对提升端到端截止期满足率与降低在线决策耗时的独立贡献。

## 11. 第五章 5.3.3 离线教师评分与两轮规划知识蒸馏（第 1 段）（`latex/docs/chap05.tex`）

- **修订原因与边界处理**：将引导策略搜索（GPS `levine2013guided`：通过轨迹优化生成引导样本）与策略蒸馏（`rusu2015distillation`：将教师输出分布作为监督训练目标）精确拆分为两个对应分句。

### 【修订前原文（LaTeX）】
```latex
引导策略搜索与策略蒸馏将较昂贵规划器或教师策略的输出作为学生网络的监督训练目标\cite{levine2013guided,rusu2015distillation}。为使离线规划教师完整可复现，下面给出摊销规划基线评分 $Q_{\mathrm{amort}}(s,k,m)$ 与离线蒸馏教师评分 $Q_T(s,k,m)$ 的显式构成。首先，对候选库中每个联合候选 $(k,m)$，从当前状态克隆离散事件队列仿真器（不注入未来新到达），首步执行 $(k,m)$、随后两步执行级联安全分配与悬停，记录三步确定性推进的完成数 $\Delta S_{\mathrm{det}}^{(3)}$、过期数 $\Delta E_{\mathrm{det}}^{(3)}$、断链数 $\Delta D_{\mathrm{det}}^{(3)}$ 及未完成已接纳计数 $U_{\mathrm{det}}^{(3)}=\max(A_{\mathrm{det}}^{(3)}-S_{\mathrm{det}}^{(3)},0)$，结合拥塞门控系数 $(\eta_{\mathrm{pen}}(s),\zeta(s))$（拥塞门控触发时取 $(0.45,0)$，否则取 $(0.15,0.25)$）与上游基础神经评分 $s_{km}^{\mathrm{neu}}$ 构造确定性三步基础分：
\begin{equation}
 Q_{\mathrm{det}}^{(3)}(s,k,m)=\Delta S_{\mathrm{det}}^{(3)}-0.65\Delta E_{\mathrm{det}}^{(3)}-0.05\Delta D_{\mathrm{det}}^{(3)}-\eta_{\mathrm{pen}}(s)U_{\mathrm{det}}^{(3)}+\zeta(s)R_{\mathrm{rescue}}(s,m)+0.35s_{km}^{\mathrm{neu}}.
 \label{eq:ch5-det-rollout-score}
\end{equation}
进一步以最高先验候选 $(k_{\mathrm{ref}},m_{\mathrm{ref}})$ 为锚点叠加解析未来两步到达净收益差分，得到摊销规划评分 $Q_{\mathrm{amort}}(s,k,m)=Q_{\mathrm{det}}^{(3)}(s,k,m)+\big[(\widehat{S}_{km}^{\mathrm{fut}}-0.65\widehat{O}_{km}^{\mathrm{fut}})-(\widehat{S}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}}-0.65\widehat{O}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}})\big]$（该评分亦直接用于驱动 5.4.4 节与 5.5 节中的“在线规划基线”）。在此基础上，离线蒸馏教师综合单遍排队近似项 $(\widehat{C}_{km}^{\mathrm{Lin}},\widehat{O}_{km}^{\mathrm{Lin}})$、超载惩罚 $\Omega_k=\sum_{u=1}^5[\ell_{k,u}-1]_+^2$（拥塞时 $w_{\mathrm{over}}(s)=1.0$，否则 $0.5$）、安全方案奖励以及拥塞期救援动作抑制项（对索引超出基础运动库 $N_{\mathrm{mot},0}$ 的扩展救援动作在拥塞期施加 $-5.0$ 软掩码），并以 $0.01$ 量化步长规整得到教师效用值：
\begin{equation}
 \begin{aligned}
 Q_T(s,k,m)=\operatorname{round}_{0.01}\Big(&Q_{\mathrm{amort}}(s,k,m)+0.35\big(\widehat{C}_{km}^{\mathrm{Lin}}-0.65\widehat{O}_{km}^{\mathrm{Lin}}\big)\\
 &-0.65w_{\mathrm{over}}(s)\Omega_k+0.15\mathbf{1}\{k=k_{\mathrm{safe}}\}\\
 &-5.0\mathbf{1}\{\mathrm{congested}\land m>N_{\mathrm{mot},0}\}\Big).
 \end{aligned}
 \label{eq:ch5-teacher-score}
\end{equation}
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
引导策略搜索通过轨迹优化生成引导样本以辅助策略参数学习\cite{levine2013guided}，策略蒸馏则进一步将教师策略或规划器的输出分布作为学生网络的监督训练目标\cite{rusu2015distillation}。为使离线规划教师完整可复现，下面给出摊销规划基线评分 $Q_{\mathrm{amort}}(s,k,m)$ 与离线蒸馏教师评分 $Q_T(s,k,m)$ 的显式构成。首先，对候选库中每个联合候选 $(k,m)$，从当前状态克隆离散事件队列仿真器（不注入未来新到达），首步执行 $(k,m)$、随后两步执行级联安全分配与悬停，记录三步确定性推进的完成数 $\Delta S_{\mathrm{det}}^{(3)}$、过期数 $\Delta E_{\mathrm{det}}^{(3)}$、断链数 $\Delta D_{\mathrm{det}}^{(3)}$ 及未完成已接纳计数 $U_{\mathrm{det}}^{(3)}=\max(A_{\mathrm{det}}^{(3)}-S_{\mathrm{det}}^{(3)},0)$，结合拥塞门控系数 $(\eta_{\mathrm{pen}}(s),\zeta(s))$（拥塞门控触发时取 $(0.45,0)$，否则取 $(0.15,0.25)$）与上游基础神经评分 $s_{km}^{\mathrm{neu}}$ 构造确定性三步基础分：
\begin{equation}
 Q_{\mathrm{det}}^{(3)}(s,k,m)=\Delta S_{\mathrm{det}}^{(3)}-0.65\Delta E_{\mathrm{det}}^{(3)}-0.05\Delta D_{\mathrm{det}}^{(3)}-\eta_{\mathrm{pen}}(s)U_{\mathrm{det}}^{(3)}+\zeta(s)R_{\mathrm{rescue}}(s,m)+0.35s_{km}^{\mathrm{neu}}.
 \label{eq:ch5-det-rollout-score}
\end{equation}
进一步以最高先验候选 $(k_{\mathrm{ref}},m_{\mathrm{ref}})$ 为锚点叠加解析未来两步到达净收益差分，得到摊销规划评分 $Q_{\mathrm{amort}}(s,k,m)=Q_{\mathrm{det}}^{(3)}(s,k,m)+\big[(\widehat{S}_{km}^{\mathrm{fut}}-0.65\widehat{O}_{km}^{\mathrm{fut}})-(\widehat{S}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}}-0.65\widehat{O}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}})\big]$（该评分亦直接用于驱动 5.4.4 节与 5.5 节中的“在线规划基线”）。在此基础上，离线蒸馏教师综合单遍排队近似项 $(\widehat{C}_{km}^{\mathrm{Lin}},\widehat{O}_{km}^{\mathrm{Lin}})$、超载惩罚 $\Omega_k=\sum_{u=1}^5[\ell_{k,u}-1]_+^2$（拥塞时 $w_{\mathrm{over}}(s)=1.0$，否则 $0.5$）、安全方案奖励以及拥塞期救援动作抑制项（对索引超出基础运动库 $N_{\mathrm{mot},0}$ 的扩展救援动作在拥塞期施加 $-5.0$ 软掩码），并以 $0.01$ 量化步长规整得到教师效用值：
\begin{equation}
 \begin{aligned}
 Q_T(s,k,m)=\operatorname{round}_{0.01}\Big(&Q_{\mathrm{amort}}(s,k,m)+0.35\big(\widehat{C}_{km}^{\mathrm{Lin}}-0.65\widehat{O}_{km}^{\mathrm{Lin}}\big)\\
 &-0.65w_{\mathrm{over}}(s)\Omega_k+0.15\mathbf{1}\{k=k_{\mathrm{safe}}\}\\
 &-5.0\mathbf{1}\{\mathrm{congested}\land m>N_{\mathrm{mot},0}\}\Big).
 \end{aligned}
 \label{eq:ch5-teacher-score}
\end{equation}
```

### 【修订后终稿阅读版（带终稿编号）】
引导策略搜索通过轨迹优化生成引导样本以辅助策略参数学习^[70]，策略蒸馏则进一步将教师策略或规划器的输出分布作为学生网络的监督训练目标^[71]。为使离线规划教师完整可复现，下面给出摊销规划基线评分 $Q_{\mathrm{amort}}(s,k,m)$ 与离线蒸馏教师评分 $Q_T(s,k,m)$ 的显式构成。首先，对候选库中每个联合候选 $(k,m)$，从当前状态克隆离散事件队列仿真器（不注入未来新到达），首步执行 $(k,m)$、随后两步执行级联安全分配与悬停，记录三步确定性推进的完成数 $\Delta S_{\mathrm{det}}^{(3)}$、过期数 $\Delta E_{\mathrm{det}}^{(3)}$、断链数 $\Delta D_{\mathrm{det}}^{(3)}$ 及未完成已接纳计数 $U_{\mathrm{det}}^{(3)}=\max(A_{\mathrm{det}}^{(3)}-S_{\mathrm{det}}^{(3)},0)$，结合拥塞门控系数 $(\eta_{\mathrm{pen}}(s),\zeta(s))$（拥塞门控触发时取 $(0.45,0)$，否则取 $(0.15,0.25)$）与上游基础神经评分 $s_{km}^{\mathrm{neu}}$ 构造确定性三步基础分： \begin{equation} Q_{\mathrm{det}}^{(3)}(s,k,m)=\Delta S_{\mathrm{det}}^{(3)}-0.65\Delta E_{\mathrm{det}}^{(3)}-0.05\Delta D_{\mathrm{det}}^{(3)}-\eta_{\mathrm{pen}}(s)U_{\mathrm{det}}^{(3)}+\zeta(s)R_{\mathrm{rescue}}(s,m)+0.35s_{km}^{\mathrm{neu}}. \label{eq:ch5-det-rollout-score} \end{equation} 进一步以最高先验候选 $(k_{\mathrm{ref}},m_{\mathrm{ref}})$ 为锚点叠加解析未来两步到达净收益差分，得到摊销规划评分 $Q_{\mathrm{amort}}(s,k,m)=Q_{\mathrm{det}}^{(3)}(s,k,m)+\big[(\widehat{S}_{km}^{\mathrm{fut}}-0.65\widehat{O}_{km}^{\mathrm{fut}})-(\widehat{S}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}}-0.65\widehat{O}_{k_{\mathrm{ref}}m_{\mathrm{ref}}}^{\mathrm{fut}})\big]$（该评分亦直接用于驱动 5.4.4 节与 5.5 节中的“在线规划基线”）。在此基础上，离线蒸馏教师综合单遍排队近似项 $(\widehat{C}_{km}^{\mathrm{Lin}},\widehat{O}_{km}^{\mathrm{Lin}})$、超载惩罚 $\Omega_k=\sum_{u=1}^5[\ell_{k,u}-1]_+^2$（拥塞时 $w_{\mathrm{over}}(s)=1.0$，否则 $0.5$）、安全方案奖励以及拥塞期救援动作抑制项（对索引超出基础运动库 $N_{\mathrm{mot},0}$ 的扩展救援动作在拥塞期施加 $-5.0$ 软掩码），并以 $0.01$ 量化步长规整得到教师效用值： \begin{equation} \begin{aligned} Q_T(s,k,m)=\operatorname{round}_{0.01}\Big(&Q_{\mathrm{amort}}(s,k,m)+0.35\big(\widehat{C}_{km}^{\mathrm{Lin}}-0.65\widehat{O}_{km}^{\mathrm{Lin}}\big)\\ &-0.65w_{\mathrm{over}}(s)\Omega_k+0.15\mathbf{1}\{k=k_{\mathrm{safe}}\}\\ &-5.0\mathbf{1}\{\mathrm{congested}\land m>N_{\mathrm{mot},0}\}\Big). \end{aligned} \label{eq:ch5-teacher-score} \end{equation}

## 12. 第五章 5.4.2 同源到达留一法与 CRN 短视界反事实优势估计（第 1–2 段）（`latex/docs/chap05.tex`）

- **修订原因与边界处理**：（1）在同源外生到达流留一基线处补充共同随机数经典文献 `kleijnen1988analyzing`；（2）在短视界反事实候选组处补充与经典 COMA 单步价值网络边缘反事实基线 `foerster2018counterfactual` 的方法差异说明，并在 CRN 配对仿真机制处引用 `kleijnen1988analyzing`。

### 【修订前原文（LaTeX）】
```latex
在训练采样中，每个训练工作负载同步运行 $N_t=2$ 条独立采样动作流，利用同源外生到达流构造留一法（Leave-One-Out）协变量基线\cite{kool2019buy}。对第 $i$ 条动作流，定义阻尼留一优势：
\begin{equation}
 \widetilde A_{i,t}=\widehat A_{i,t}
 -\frac{0.5}{N_t-1}\sum_{j\neq i}\widehat A_{j,t},\quad N_t\geq2,
 \label{eq:ch5-loo}
\end{equation}
随后在当前更新批次内执行均值--标准差标准化并裁剪至 $[-4,4]$（当某排空时刻仅剩单条活跃流即 $N_t=1$ 时直接保留 $\widehat A_{i,t}$）。式~\eqref{eq:ch5-loo} 引入 $0.5$ 收缩系数而非全额相减的原因在于：两条动作流虽共享外生到达过程，但历史动作差异已导致各自的队列状态与位置轨迹分歧；若记同步两流优势的方差为 $\sigma_A^2$、流间相关系数为 $\rho_t$，则全额差分的方差为 $2(1-\rho_t)\sigma_A^2$（一旦状态分歧使 $\rho_t<0.5$ 反而放大方差），而 $0.5$ 阻尼差分的方差为 $(1.25-\rho_t)\sigma_A^2$，只要同源工作负载保持弱正相关（$\rho_t>0.25$）即可实现稳健降方差。每轮 Critic 参数更新完毕后，系统立即用新价值函数重新计算真实轨迹 GAE 优势，再送入 Actor 更新。

为解决稀疏单步轨迹难以直接比较同一排队状态下不同候选联合动作优劣的信用分配瓶颈，暖启动微调期间每隔 $4$ 个活跃宏步从旧策略分布构建候选组 $\mathcal{B}_t$（至多 $4$ 个去重联合动作，由真实已执行动作、旧策略确定性 Top-3 动作及不足四个时补抽的一个均匀随机候选并集构成）。对 $\mathcal{B}_t$ 中每个候选动作 $(k,m)$，从同一公开状态 $s_t$ 克隆离散事件队列仿真器，首步执行 $(k,m)$，随后两步固定采用级联安全分配 $k_{\mathrm{safe}}$ 与悬停动作；两步未来到达由因果滑窗估计 $\hat{\lambda}_{\mathrm{win3}}(s_t)$ 生成，且同一状态下的全部候选分支注入完全相同的预测到达任务流，即共同随机数（Common Random Numbers，CRN）。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
在训练采样中，每个训练工作负载同步运行 $N_t=2$ 条独立采样动作流，利用同源外生到达流（共同随机数）构造留一法（Leave-One-Out）协变量基线\cite{kleijnen1988analyzing,kool2019buy}。对第 $i$ 条动作流，定义阻尼留一优势：
\begin{equation}
 \widetilde A_{i,t}=\widehat A_{i,t}
 -\frac{0.5}{N_t-1}\sum_{j\neq i}\widehat A_{j,t},\quad N_t\geq2,
 \label{eq:ch5-loo}
\end{equation}
随后在当前更新批次内执行均值--标准差标准化并裁剪至 $[-4,4]$（当某排空时刻仅剩单条活跃流即 $N_t=1$ 时直接保留 $\widehat A_{i,t}$）。式~\eqref{eq:ch5-loo} 引入 $0.5$ 收缩系数而非全额相减的原因在于：两条动作流虽共享外生到达过程，但历史动作差异已导致各自的队列状态与位置轨迹分歧；若记同步两流优势的方差为 $\sigma_A^2$、流间相关系数为 $\rho_t$，则全额差分的方差为 $2(1-\rho_t)\sigma_A^2$（一旦状态分歧使 $\rho_t<0.5$ 反而放大方差），而 $0.5$ 阻尼差分的方差为 $(1.25-\rho_t)\sigma_A^2$，只要同源工作负载保持弱正相关（$\rho_t>0.25$）即可实现稳健降方差。每轮 Critic 参数更新完毕后，系统立即用新价值函数重新计算真实轨迹 GAE 优势，再送入 Actor 更新。

为解决稀疏单步轨迹难以直接比较同一排队状态下不同候选联合动作优劣的信用分配瓶颈，不同于仅利用集中式价值网络对单步离散动作计算边缘反事实基线的 COMA 方法\cite{foerster2018counterfactual}，本章在暖启动微调期间每隔 $4$ 个活跃宏步从旧策略分布构建候选组 $\mathcal{B}_t$（至多 $4$ 个去重联合动作，由真实已执行动作、旧策略确定性 Top-3 动作及不足四个时补抽的一个均匀随机候选并集构成），显式执行短视界多步队列反事实推演。对 $\mathcal{B}_t$ 中每个候选动作 $(k,m)$，从同一公开状态 $s_t$ 克隆离散事件队列仿真器，首步执行 $(k,m)$，随后两步固定采用级联安全分配 $k_{\mathrm{safe}}$ 与悬停动作；两步未来到达由因果滑窗估计 $\hat{\lambda}_{\mathrm{win3}}(s_t)$ 生成，且同一状态下的全部候选分支注入完全相同的预测到达任务流，即采用共同随机数（Common Random Numbers，CRN）配对仿真机制\cite{kleijnen1988analyzing}。
```

### 【修订后终稿阅读版（带终稿编号）】
在训练采样中，每个训练工作负载同步运行 $N_t=2$ 条独立采样动作流，利用同源外生到达流（共同随机数）构造留一法（Leave-One-Out）协变量基线^[74,75]。对第 $i$ 条动作流，定义阻尼留一优势： \begin{equation} \widetilde A_{i,t}=\widehat A_{i,t} -\frac{0.5}{N_t-1}\sum_{j\neq i}\widehat A_{j,t},\quad N_t\geq2, \label{eq:ch5-loo} \end{equation} 随后在当前更新批次内执行均值--标准差标准化并裁剪至 $[-4,4]$（当某排空时刻仅剩单条活跃流即 $N_t=1$ 时直接保留 $\widehat A_{i,t}$）。式 \eqref{eq:ch5-loo} 引入 $0.5$ 收缩系数而非全额相减的原因在于：两条动作流虽共享外生到达过程，但历史动作差异已导致各自的队列状态与位置轨迹分歧；若记同步两流优势的方差为 $\sigma_A^2$、流间相关系数为 $\rho_t$，则全额差分的方差为 $2(1-\rho_t)\sigma_A^2$（一旦状态分歧使 $\rho_t<0.5$ 反而放大方差），而 $0.5$ 阻尼差分的方差为 $(1.25-\rho_t)\sigma_A^2$，只要同源工作负载保持弱正相关（$\rho_t>0.25$）即可实现稳健降方差。每轮 Critic 参数更新完毕后，系统立即用新价值函数重新计算真实轨迹 GAE 优势，再送入 Actor 更新。 为解决稀疏单步轨迹难以直接比较同一排队状态下不同候选联合动作优劣的信用分配瓶颈，不同于仅利用集中式价值网络对单步离散动作计算边缘反事实基线的 COMA 方法^[56]，本章在暖启动微调期间每隔 $4$ 个活跃宏步从旧策略分布构建候选组 $\mathcal{B}_t$（至多 $4$ 个去重联合动作，由真实已执行动作、旧策略确定性 Top-3 动作及不足四个时补抽的一个均匀随机候选并集构成），显式执行短视界多步队列反事实推演。对 $\mathcal{B}_t$ 中每个候选动作 $(k,m)$，从同一公开状态 $s_t$ 克隆离散事件队列仿真器，首步执行 $(k,m)$，随后两步固定采用级联安全分配 $k_{\mathrm{safe}}$ 与悬停动作；两步未来到达由因果滑窗估计 $\hat{\lambda}_{\mathrm{win3}}(s_t)$ 生成，且同一状态下的全部候选分支注入完全相同的预测到达任务流，即采用共同随机数（Common Random Numbers，CRN）配对仿真机制^[74]。

## 13. 第五章 5.4.4 在线部署的两种控制模式（第 1 段）（`latex/docs/chap05.tex`）

- **修订原因与边界处理**：将 `hewing2020learning` 收紧为“借鉴学习型模型预测控制思想构建的……模式：本章利用学习到的联合策略分布将全候选网格裁剪至高先验概率子集”，明确区分综述思想与本章 Top-6 候选裁剪设计。

### 【修订前原文（LaTeX）】
```latex
在线部署阶段设置两种不同计算预算的控制模式（完整流程见算法~\ref{alg:ch5-dynamic-control}）。第一种为“零在线仿真前瞻模式”：控制器在当前公开观察上构建候选库与解析特征，按式~\eqref{eq:ch5-joint-policy}（采样温度 $1.0$）直接采样联合动作并提交实际环境，在线不调用任何离散事件队列仿真器克隆推演，也不查询离线教师（但仍执行上游提议模型、候选安全校验与定义 5.3.1 的解析排队特征计算，故单步耗时并非纯神经网络矩阵乘法开销）。第二种为“神经引导 Top-6 模型预测控制（MPC）模式”\cite{hewing2020learning}：利用学习到的联合策略分布将全候选网格裁剪至高先验概率子集，并结合短视界共同随机数队列推演完成在线择优。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
在线部署阶段设置两种不同计算预算的控制模式（完整流程见算法~\ref{alg:ch5-dynamic-control}）。第一种为“零在线仿真前瞻模式”：控制器在当前公开观察上构建候选库与解析特征，按式~\eqref{eq:ch5-joint-policy}（采样温度 $1.0$）直接采样联合动作并提交实际环境，在线不调用任何离散事件队列仿真器克隆推演，也不查询离线教师（但仍执行上游提议模型、候选安全校验与定义 5.3.1 的解析排队特征计算，故单步耗时并非纯神经网络矩阵乘法开销）。第二种为借鉴学习型模型预测控制思想\cite{hewing2020learning}构建的“神经引导 Top-6 模型预测控制（MPC）模式”：本章利用学习到的联合策略分布将全候选网格裁剪至高先验概率子集，并结合短视界共同随机数队列推演完成在线择优。
```

### 【修订后终稿阅读版（带终稿编号）】
在线部署阶段设置两种不同计算预算的控制模式（完整流程见算法 \ref{alg:ch5-dynamic-control}）。第一种为“零在线仿真前瞻模式”：控制器在当前公开观察上构建候选库与解析特征，按式 \eqref{eq:ch5-joint-policy}（采样温度 $1.0$）直接采样联合动作并提交实际环境，在线不调用任何离散事件队列仿真器克隆推演，也不查询离线教师（但仍执行上游提议模型、候选安全校验与定义 5.3.1 的解析排队特征计算，故单步耗时并非纯神经网络矩阵乘法开销）。第二种为借鉴学习型模型预测控制思想^[69]构建的“神经引导 Top-6 模型预测控制（MPC）模式”：本章利用学习到的联合策略分布将全候选网格裁剪至高先验概率子集，并结合短视界共同随机数队列推演完成在线择优。

## 14. 结论与展望 全文工作总结第 1 条（`chap06.tex`）（`latex/docs/chap06.tex`）

- **修订原因与边界处理**：将原“突破既有研究……的局限”稳健收紧为客观学术表述“针对既有研究或假定全场终端态势已知、或仅观测已关联终端导致覆盖圈外需求不可见的问题”，保留全部实验与理论事实不变。

### 【修订前原文（LaTeX）】
```latex
\begin{enumerate}
\item 揭示了自然覆盖准入下的预接纳观测混叠与梯度盲区机理，提出了零扩维感知域未覆盖需求扩展观测协同轨迹规划方法。突破既有研究或假定全场终端特权已知、或仅观测已关联终端导致圈外需求不可见的局限，从分散式策略得分函数局部可辨识角度形式化证明了预接纳观测盲区性质，在不放宽物理覆盖半径且不增加网络输入维度的条件下按距离序注入感知域未覆盖活跃需求，与精简无注意力下层形成稳健的跨层协同演化。
```

### 【修订后终稿（LaTeX，可直接替换）】
```latex
\begin{enumerate}
\item 揭示了自然覆盖准入下的预接纳观测混叠与梯度盲区机理，提出了零扩维感知域未覆盖需求扩展观测协同轨迹规划方法。针对既有研究或假定全场终端态势已知、或仅观测已关联终端导致覆盖圈外需求不可见的问题，从分散式策略得分函数局部可辨识角度形式化证明了预接纳观测盲区性质，在不放宽物理覆盖半径且不增加网络输入维度的条件下按距离序注入感知域未覆盖活跃需求，与精简无注意力下层形成稳健的跨层协同演化。
```

### 【修订后终稿阅读版（带终稿编号）】
\begin{enumerate} \item 揭示了自然覆盖准入下的预接纳观测混叠与梯度盲区机理，提出了零扩维感知域未覆盖需求扩展观测协同轨迹规划方法。针对既有研究或假定全场终端态势已知、或仅观测已关联终端导致覆盖圈外需求不可见的问题，从分散式策略得分函数局部可辨识角度形式化证明了预接纳观测盲区性质，在不放宽物理覆盖半径且不增加网络输入维度的条件下按距离序注入感知域未覆盖活跃需求，与精简无注意力下层形成稳健的跨层协同演化。
