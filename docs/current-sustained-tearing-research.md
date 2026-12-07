# 外源维持背景电流的撕裂失稳与磁岛

## 范围

这里的“电流驱动”指外源抵消背景电流片的电阻扩散，撕裂模则由该背景自身的不稳定性长出。它不等于用边界共振扰动直接打开磁岛，也不等于对已有磁岛施加稳定化电流。[Dahlburg 等（1983）](https://pubmed.ncbi.nlm.nih.gov/16593375/)在 p. 5798 采用未加源项的电阻 MHD，只在线性分析中近似冻结会缓慢扩散的背景；图 8 是线性本征扰动的可视化，不是磁岛的非线性时间演化。

## 直接匹配的模型

- **Qi Tang 等，*An adaptive scalable fully implicit algorithm based on stabilized finite element for reduced visco-resistive MHD*（2022）。** [第 2 节式 (1b)、第 8.3 节图 7–8](https://arxiv.org/html/2106.00260v2#S8.SS3)：无背景流的二维单 Harris 电流片，沿片周期、横向导电壁。感应方程中的 $-E_0$ 取 $E_0=\eta\nabla^2\Psi_0$，所以净扩散项是 $\eta\nabla^2(\Psi-\Psi_0)$。图 7 给出磁岛时的磁通和电流，图 8 给出扰动和中心电流的时间历史。这是所查文献里与 Dahlburg 几何最接近的带源时变算例；磁场剖面和约化方程不同，不直接复用 Dahlburg 的增长率。[发表版 DOI](https://doi.org/10.1016/j.jcp.2022.110967)。
- **F. Deluzet 等，*Numerical study of the plasma tearing instability on the resistive time scale*（2015）。** [作者稿第 2.1 节与式 (2.3)、(2.8)–(2.9)](https://www.math.univ-toulouse.fr/~cnegules/Article/RMHD_soumis.pdf#page=4) 给出同类固定源，感应方程扩散项为 $(\eta/\mu_0)\Delta(\psi-\psi_e)$。第 5.1 节图 1–2 对双周期、无背景流的余弦磁通剖面，给出线性指数增长、Rutherford 增长和非线性饱和。它比 Tang 更直接地提供了岛宽随时间的对照，但不采用横向壁面。[发表版 DOI](https://doi.org/10.1016/j.jcp.2014.10.003)。
- **Hubert Baty, *On the explosive phase of the tearing mode in double current sheet plasmas*（2021，arXiv:2107.10069v2）。** [第 II 节，式 (2)、(5)–(6)](https://arxiv.org/html/2107.10069v2#S2) 在二维平板约化 MHD 的电流演化式中使用 $\eta\nabla^2(J-J_e)$。固定源项 $-\eta\nabla^2J_e$ 抵消双电流片参考态的扩散；它不逐时把总电流重置为 $J_e$。[第 III 节，图 3–4](https://arxiv.org/html/2107.10069v2#S3) 用 FINMHD 时间推进，给出早期磁岛和后续爆发阶段的磁力线、电流密度图。适合对接**外源如何写进方程、磁岛如何在时间推进中长出**；它是双电流片，不是 Dahlburg 的单电流片。
- **D. Urbanski、F. L. Waelbroeck、A. Tenerani，*Nonlinear Tearing Modes in Current-Vortex Sheets*（2026 年预印本）。** [第 II 节，式 (3)–(6)](https://arxiv.org/html/2607.12291v2#S2) 明说参考电流片和涡量片由外源维持；采用 $J=\nabla_\perp^2\psi$ 的约定，磁通方程的扩散项写作 $S^{-1}(J-J_0)$。在单个平板 Harris 电流片上还叠加背景速度剪切，并用 [第 V 节，图 5–7](https://arxiv.org/html/2607.12291v2#S5) 的时间推进结果分析非线性岛宽增长率。几何比 Baty 的双片更接近 Dahlburg，主要研究问题则是速度剪切对岛增长的影响。
- **N. Arcis、D. F. Escande、M. Ottaviani，*Rigorous approach to the nonlinear saturation of the tearing mode in cylindrical and slab geometry*（2006）。** [第 II.1 节，式 (2)–(3)](https://arxiv.org/html/physics/0603204v1#S2.SS1) 用 $J=-\mu_0^{-1}\Delta_\perp\psi$ 的约定，将欧姆项写为 $\eta(J_{\rm eq}-J)$。模型 A 用均匀电阻率和预设背景源；模型 B 满足 $\eta(r)J_{\rm eq}(r)=E_z$，对应均匀轴向电场。主要是小岛宽的匹配渐近理论，给出非线性岛宽演化和饱和关系，而不是对 Dahlburg 算例的数值复现。[发表版 DOI](https://doi.org/10.1063/1.2199208)。
- **J. Loizu 与 D. Bonfiglio（2023），[J. Plasma Phys.](https://doi.org/10.1017/S0022377823000934)。** [第 4 节、式 (4.1)、图 4–5、15](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/nonlinear-saturation-of-resistive-tearing-modes-in-a-cylindrical-tokamak-with-and-without-solving-the-dynamics/7EF6001C43628AD9199FB26DFEC343F2#sec4) 是另一种驱动：圆柱壁外加恒定轴向电场，不用预设体源；时间推进得到饱和的 $2/1$ 磁岛与局部电流展平。

## 实验与检索边界

- **W. Gekelman 等（2016），[Physica Scripta](https://doi.org/10.1088/0031-8949/91/5/054002)。** [第 3 节图 2、第 4.2 节图 5–6](https://plasma.physics.ucla.edu/papers/Gekelman-PhysicaScripta-tearing.pdf) 给出 UCLA 大型等离子体装置里独立阴极–阳极电路产生的电流片。通电约 15 微秒后首次观察到撕裂，电流源当时仍开启，后续磁场测量显示多个岛状截面和三维磁通绳。背景在失稳时仍在建立，作者预期电子惯性主导，不是稳态电阻 MHD 的定量验证。
- **M. Kong 等（2020），[Nuclear Fusion](https://doi.org/10.1088/1741-4326/ab56c5)。** TCV 托卡马克的近轴电子回旋电流驱动改变电流剖面，引发新的 $2/1$ 磁岛。[作者学位论文第 4.2–4.3.1 节、图 4.1–4.3](https://infoscience.epfl.ch/bitstreams/bfdabf45-8c6c-4cfd-bf06-b1af9e03996d/download#page=61) 记录出现时刻和有限岛宽；其第 4.5.2 节图 4.26 的匹配注入功率对照中，净同向电流驱动越强，模式越早出现，近零净驱动的放电未观察到该模式。这里是电流驱动使剖面失稳，不是仅补偿固定电流片的扩散。
- **M. R. Stoneking 等，*Fivefold confinement time increase in the Madison Symmetric Torus using inductive poloidal current drive*（1997）。** [第 I、II、III.A 节及图 1–3](https://wippl.wisc.edu/pub_files/journal/Stoneking430.pdf) 区分两种外场：常规环向电场维持反场箍缩位形，形成具有撕裂驱动力的尖峰电流剖面；额外的极向感应脉冲反而压低主导撕裂模的涨落。实验测的是磁涨落，不是从无到有的岛宽曲线。另见 [Auriemma 等（2011）](https://doi.org/10.1088/0741-3335/53/10/105006)，用边缘磁测量结合 MHD 模型重建 MST 主导撕裂模产生的内部螺旋磁面。
- **T. S. Hahm 与 R. M. Kulsrud，*Forced magnetic reconnection*（1985）。** [原论文摘要](https://www.osti.gov/biblio/5398876) 明确是扰动不可压缩等离子体的边界来诱导磁岛；这是直接的边界强迫，不是仅维持背景电流。

最接近 Dahlburg 的带源数值对照先读 Tang 第 8.3 节；若要对照从指数增长到饱和的岛宽，再读 Deluzet 图 1–2。固定源只抵消**参考态**的电阻扩散，没有沿电流片方向的撕裂波数分量，既不直接施加岛形，也不钳制非线性演化中的总电流。检索词：`tearing mode with a sustained equilibrium current`、`tearing instability with an equilibrium-maintaining source term`、`nonlinear tearing mode magnetic island saturation`。

## 不只是镜像单岛的图像

- **外源维持、双岛先形成后消退：** Baty [图 3](https://arxiv.org/html/2107.10069v2#S3.F3) 显示两个电流片上的岛错相增长；一个岛的 O 点对着另一片上的 X 点。这是错相排列，不等于模型没有对称性。[图 4](https://arxiv.org/html/2107.10069v2#S3.F4) 进入爆发期，岛先变成近三角形，之后闭合磁力线与外部磁力线再次重联，最终消失。黑线是磁力线，颜色是电流密度。单帧可看 [$t=695$ 的三角形畸变](https://arxiv.org/html/2107.10069v2/fig4a.png) 和 [$t=727$ 的剩余闭合岛](https://arxiv.org/html/2107.10069v2/fig4d.png)。
- **背景本身不镜像对称：** Murphy 等（2013）的 [图 2(a)](https://arxiv.org/html/1305.3646v1#S3.F2) 采用两侧上游磁场强度比 $0.25$，显示大小不一的磁岛偏向弱场侧；斜着撞上岛的重联喷流使岛获得净涡量。对照图 1 的对称入流，图 3 则局部放大两个岛的后续合并。这是另一类非对称电阻 MHD 重联，不是用固定源维持背景电流的算例。
- **同一基模撕裂指标，不同磁岛演化：** Militello、Grasso 与 Borgogno（2014），[*The deceiving Δ′*](https://doi.org/10.1063/1.4900643)。二维、无背景流，[式 (1)](https://arxiv.org/html/1403.6376v1#S0.E1) 用 $\eta\nabla_\perp^2(\psi-\psi_{\rm eq})$ 抵消参考电流片扩散。[图 3](https://arxiv.org/html/1403.6376v1#S0.F3) 每一行对照相同的基模 $\Delta'$、不同的背景剖面；下排两者都有电流带，但右侧剖面在带内形成短暂的次生磁岛。作者将差异联系到高次谐波的不同稳定性。[图 4](https://arxiv.org/html/1403.6376v1#S0.F4) 是另一个参数点：第二谐波从线性阶段就比基模长得快，非线性结果是双岛，不应和图 3 的次生小岛混为一谈。
- **一个主岛诱发次生岛：** Loureiro 等（2005），[*X-Point Collapse and Saturation in the Nonlinear Tearing Mode Reconnection*](https://doi.org/10.1103/PhysRevLett.95.235003)。[开放稿图 2](https://arxiv.org/html/physics/0507206v1#S0.F2) 是 X 点拉成细电流片的前后对照；[图 7](https://arxiv.org/html/physics/0507206v1#S0.F7) 是另一强撕裂算例中的六帧次生岛序列：细片再次撕裂产生小岛，小岛随后参与并合。图中曲线是磁通等值线。该稿式 (2) 未列出维持背景的固定源项；此处引用的是二次撕裂现象，不是外源维持的证据。
