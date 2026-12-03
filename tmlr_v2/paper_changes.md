# PI-NCA TMLR draft v2: changes against the original draft

Removed text is ~~struck through~~; added text is **bold**. Only changed lines are shown, under the section or paragraph they belong to. LaTeX source as written.

## Paper text (main_src.tex)

### 1. Abstract

Neural cellular automata (NCAs) apply one small learned rule at every cell of a grid, which makes them a natural template for compact local emulators of partial differential equations (PDEs). The standard NCA rule predicts an unconstrained state increment and therefore does not enforce the conservation laws that many physical systems obey. We study a minimal change of output parameterisation: the rule emits one flux per spatial axis and field, and the state is advanced by the periodic discrete divergence of that flux. In exact arithmetic the resulting model, PI-NCA, preserves every field's discrete total for any parameter value; a parameter-free restoration step, adapted from clip-and-assured-sum, makes this compatible with a hard state range. We characterise the consequences in a controlled study of ten periodic two-dimensional phenomena and fourteen models, with uncertainty estimated at the level of independently trained seeds, an identity floor, an audit of what each reference solver itself conserves, and per-step compute counts. Five findings stand out. (i) On a matched backbone, replacing a residual head by a flux head lowers heat error by $4.4\times$ (95\% seed-level interval $[2.4, 7.6]$) and raises Nagumo error by $24\times$; across ten phenomena the direction of the effect largely follows how much the reference itself changes the conserved total. (ii) On conservative rollouts that the divergence guard does not clamp, the recorded drift of flux-form models stays at the single-precision summation floor ($\le 4\times10^{-7}$ of $\sum|s|$; recorded over all fields together, and verified per field on shallow water for one seed), whereas every unconstrained model drifts by $10^{-4}$--$10^{-2}$. (iii) On shallow water the compact flux models are the most accurate of the fourteen, ahead of a Fourier neural operator (FNO) of similar per-cell cost, in every or all but one training seed. (iv) On a clipped Cahn--Hilliard target, bounded flux models lead every unclipped ~~baseline,~~ **baseline of the main benchmark,**  but the gain comes from the ~~clip,~~ **clip: given the same clip**  and ~~no clipped unconstrained baseline was trained.~~ **restoration, the ResNet and U-Net are as accurate, and an unbounded facewise finite-volume network has a lower mean error; replacing the clip by a local flux limiter gives the lowest mean error of any model we trained on this target.**  (v) The flux head is not specific to cellular automata: ~~at reduced scale~~ **under the main protocol**  it~~also~~  improves spectral and convolutional ~~backbones, and~~ **backbones on shallow water by $1.4\times$, where PI-NCA is also more accurate than**  a facewise finite-volume network~~outperforms PI-NCA~~  at matched ~~size.~~ **size; on Cahn--Hilliard the facewise network is the more accurate.**  We therefore present flux-form NCAs as a carefully characterised, strictly local instance of a conservative output ~~parameterisation,~~ **parameterisation and**  report the regimes in which it ~~fails, and list the experiments that could still change these conclusions.~~ **fails.**

### 2. Contributions.

\item \textbf{Attribution of the effect} (Sections~\ref{sec:ablation}--\ref{sec:transfer}). Matched-backbone head swaps, perception and bound-handling ablations, and~~reduced-scale~~  controls **under the main protocol**  that attach the flux head to FNO, ResNet and U-Net backbones and compare it with a facewise finite-volume ~~network~~ **network, with conservation imposed by projection instead of divergence, with clipped unconstrained baselines in the guard-free setting,**  and **with**  a ~~lumped-conservation alternative.~~ **local flux limiter.**

\item \textbf{A quantitative account of failure} (Sections~\ref{sec:fail}--\ref{sec:discussion}). The direction of the effect tracks how much the reference changes its own total; we report where the prior is wrong, where the evidence is exploratory, and ~~which experiments would most change our conclusions.~~ **how sensitive the main comparisons are to the shared training recipe.**

### 3. Summary of findings.

\paragraph{Summary of findings.} On a matched backbone the flux head improves a conservative problem and degrades a reactive one by more than an order of magnitude. Flux-form models hold totals at round-off. On shallow water, a coupled conservation law, the compact flux models are the most accurate models in the benchmark. On Cahn--Hilliard, bounded flux models ~~lead,~~ **lead the benchmark's fourteen models,**  but because only they received the clip that the reference also applies, this is evidence for clipping plus conservation, not for the flux head ~~alone.~~ **alone: clipped and restored ResNet and U-Net baselines are as accurate or slightly more accurate, and an unbounded facewise network has a lower mean error still. With a local flux limiter in place of the clip, flux models have the lowest mean error on this problem.**  On smooth scalar transport the FNO is the most accurate model; on advection--diffusion the present seed-level analysis resolves no difference between PI-NCA and the FNO, and **on heat**  PI-NCA~~and~~  is not distinguishable from small convolutional ~~baselines on heat. At reduced scale~~ **baselines, while MS-PI-NCA is more accurate than the U-Net by a small margin at twenty seeds. Under the main protocol**  the flux head ~~helps other backbones~~ **also improves FNO, ResNet**  and **U-Net backbones on shallow water;**  a facewise FINN-style network is ~~stronger~~ **less accurate**  than ~~PI-NCA.~~ **PI-NCA there and more accurate on Cahn--Hilliard.**  Parameter counts differ by two orders of magnitude, but per-cell compute does not: the FNO costs $1.4\times$ the per-cell FLOPs of PI-NCA. We make no speed claim against the reference solvers.

### 4. Data sources and scales

**Controls, main protocol & $48^2$ & 1,200 steps, batch 32 & 5 (40) & flux head on other backbones, FINN-style, projection; limiter; clipped baselines \\**

**Extra seeds & $48^2$ & 1,200 steps, batch 32 & 10 (80) & seeds 10--19 on heat and Cahn--Hilliard (twenty in total) \\**

**Recipe sweep (exploratory) & $48^2$ & 1,200 steps, batch 32 & 1 (8) & learning rate $3\times10^{-3}$ and cosine decay for the models in Table~\ref{tab:claims} \\**

**Recipe check & $48^2$ & 1,200 steps, batch 32 & 5 (40), 10 (80) & learning rate $3\times10^{-3}$ on the comparisons the sweep moved \\**

### 5. Overview

\caption{\textbf{Every model on every phenomenon} (main matrix, $48^2$, five seeds). Each cell is the model's mean error divided by the best mean error on that phenomenon (1 = best; bold = best two). Rows above the first white line are flux-form ~~models; between~~ **models;between**  the lines are unconstrained learned baselines; the last row is the identity floor. Phenomena left of the vertical line conserve every field (blue labels); the others contain reactions or global coupling (orange labels). Navier--Stokes values include the five initial conditions on which the reference diverges (Table~\ref{tab:nsclean}). The FINN-style network was not trained under this protocol; its comparison with PI-NCA is in Section~\ref{sec:transfer}.}

### 6. Shallow water: the clearest result.

\paragraph{Shallow water: the clearest result.} Shallow water is the problem the per-field construction is built for. PI-NCA ($0.00709\pm0.0017$) and MC-PI-NCA ($0.00742\pm0.0014$) have the two lowest mean errors of the fourteen models. Both are consistently more accurate than the FNO (ratios $1.23$ $[1.06,1.52]$ with four of five seeds, and $1.17$ $[1.09,1.27]$ with five of five), than the U-Net, and than the parameter-matched ResNet-S ($1.70$ $[1.31,2.41]$). The FNO costs $1.4\times$ PI-NCA's per-cell FLOPs and the U-Net $14\times$. In the one seed for which per-field drift was recorded, the flux models hold each of the three fields' totals to within $3\times10^{-7}$ of its scale, against $5\times10^{-3}$ to $3\times10^{-2}$ for the FNO's momenta and up to 98\% for the standard NCA's (Table~\ref{tab:swfield}). The reference conserves to $10^{-8}$, so these differences measure emulator quality. **Two controls trained under the same protocol (Section~\ref{sec:transfer}) qualify this lead: the FNO with a flux head is more accurate still ($0.0063$), and PI-NCA is more accurate than a facewise FINN-style network ($1.20\times$, five of five seeds).**

### 7. Cahn--Hilliard: a clipping result.

\paragraph{Cahn--Hilliard: a clipping result.} With the bound restoration, MS-PI-NCA+B ($0.357$) and PI-NCA+B ($0.368$) have the two lowest mean errors across ten seeds and cannot be separated from each other ($1.03$ ~~$[0.97,1.09]$).~~ **$[0.97,1.09]$; over twenty seeds $1.01$ $[0.97,1.05]$, Table~\ref{tab:seeds}).**  Both are consistently more accurate than the strongest unconstrained model, the full ResNet ($1.26$ $[1.16,1.38]$, nine of ten seeds, $p_{\mathrm{seed}}=0.004$), and than the FNO ($1.77$, ten of ten). Three facts limit this result. First, the gain over the unbounded flux model comes from the clip (Section~\ref{sec:ablation}). Second, **in the main benchmark**  only the flux models received the ~~clip: no clipped unconstrained baseline was trained,~~ **clip,**  so the comparison **in Table~\ref{tab:claims}**  is ``flux plus clip'' against ``no clip''. **We therefore also trained every unconstrained baseline with the same clip and total restoration (seeds 0--4; Figure~\ref{fig:bounds}, Table~\ref{tab:bounds}). The clip improves the NCA, ResNet, ResNet-S, U-Net and U-Net-S by $1.3$--$1.5\times$ on every seed and leaves the FNOs unchanged. With it, the full ResNet ($0.339$) is more accurate than both bounded flux models on every seed ($1.06\times$ and $1.11\times$), and the U-Net ($0.345$) is level with MS-PI-NCA+B and more accurate than PI-NCA+B on four of five seeds; the bounded flux models keep lower mean errors than the clipped compact baselines (resolved against U-Net-S on every seed) and the FNOs. Replacing clip and restoration by the local flux limiter of Section~\ref{sec:ablation} lowers the flux models' error further: PI-NCA and MS-PI-NCA with the limiter ($0.259$ and $0.253$) are $1.3\times$ more accurate than the clipped ResNet and U-Net on every seed, and have a lower mean error than the FINN-style network discussed next, a difference not resolved at five seeds.**  Third, the target is a clipped, under-resolved discrete map whose own total changes by $\sim10^{-3}$ (Section~\ref{sec:setup}). ~~At reduced scale,~~ **Under the same protocol,**  the flux head does not help any **other**  backbone on this ~~problem~~ **problem,**  and ~~a~~ **an unbounded**  FINN-style network is ~~$2.5\times$~~ **$1.8\times$**  more accurate than PI-NCA **and has a lower mean error than both bounded flux models ($0.29$ against $0.36$ and $0.38$ on seeds 0--4), a difference not resolved at five seeds**  (Section~\ref{sec:transfer}). **A higher learning rate improves most Cahn--Hilliard models, but over five seeds both bounded flux models remain more accurate than the ResNet at each model's better setting (Section~\ref{sec:recipe}).**  The absolute accuracy is also modest: $0.36$ against $0.92$ for the identity floor and $0.044$ for the solver's own timestep error.

**\begin{figure}[t]**

**\centering**

**\includegraphics[width=\linewidth]{fig_bounds.pdf}**

**\caption{\textbf{Where the Cahn--Hilliard accuracy comes from} (main protocol, seeds 0--4; small markers are per-seed means, bars are means over seeds). Open circles: no bound. Arrows to filled circles: the same model with the clip and total restoration (for the flux models, PI-NCA+B and MS-PI-NCA+B). Dashed arrows to diamonds: the flux models with the local flux limiter instead. The bound helps every convolutional model about as much as it helps the flux models, and does not help the FNOs; the limiter gives the lowest errors. The unbounded FINN-style network is shown for reference.}**

**\label{fig:bounds}**

**\end{figure}**

### 8. Advection--diffusion: no resolved difference from the FNO.

\paragraph{Advection--diffusion: no resolved difference from the FNO.} PI-NCA ($0.00150$) is consistently more accurate than the U-Net ($2.3\times$), the ResNet ($3.1\times$) and ResNet-S ($3.7\times$), and its difference from the FNO~~($0.00123$)~~  is not consistent across **seeds. Because this was the closest comparison in the five-seed matrix, we trained both models on five further seeds: over ten**  seeds ~~($0.82$ $[0.65,1.19]$;~~ **PI-NCA ($0.00164$) and**  the FNO ~~is~~ **($0.00145$) are each**  better on ~~four of five).~~ **five, and the interval still includes 1 ($0.88$ $[0.66,1.18]$).**  Both errors are far below the reference's own error against the closed-form solution ($0.0047$). This says that both models reproduce the solver closely; it does not rank their accuracy against the continuum. For emulator $\hat u$, reference $r$ and true solution $u$, $\|\hat u-u\|\le\|\hat u-r\|+\|r-u\|$, so here the continuum error may be dominated by the reference's own error, and the emulator--reference errors cannot rank the emulators against the continuum; that would require scoring against the closed-form solution directly.

### 9. Heat: at most a small advantage over CNNs.

\paragraph{Heat: ~~no consistent~~ **at most a small**  advantage over CNNs.} The FNO has by far the lowest mean error on heat ($0.00145$), followed by SF-PI-NCA ($0.0034$), MS-PI-NCA ($0.0037$) and MC-PI-NCA ($0.0038$). The compact flux models are not consistently different from the U-Net or from the parameter-matched ResNet-S: every interval comparing MC-PI-NCA, MS-PI-NCA or PI-NCA ($0.0061$) with these baselines in Table~\ref{tab:claims} includes 1. **With ten further seeds (twenty in total; Table~\ref{tab:seeds}), MS-PI-NCA becomes consistently more accurate than the U-Net by a small margin ($1.16\times$ $[1.02,1.32]$, 14 of 20 seeds, $p_{\mathrm{seed}}=0.029$), while the intervals for MC-PI-NCA and PI-NCA still include 1.**  Part of the reason is large seed-to-seed variation of the compact flux models. Four independent runs of the identical PI-NCA architecture on heat give means between $0.0064$ and $0.0088$, and individual seeds range from $0.0015$ to $0.0155$ (Table~\ref{tab:replicates}). On heat, the flux head is worth having relative to a residual head on the same backbone, but it does not make the compact ~~model~~ **PI-NCA**  better than a small CNN.

### 10. Navier--Stokes.

\caption{\textbf{Seed-level comparisons behind the main claims.} **$^{\dagger}$: ten seeds, the five of the main matrix and five trained later under the same protocol.**  Errors are means over seeds $\pm$ the standard deviation of per-seed means. ``B/A'' is the ratio of mean errors with a hierarchical bootstrap 95\% interval over seeds and ICs; bold marks intervals that exclude 1. ``Seeds A$<$B'' counts seeds on which A has the lower mean error. $p_{\mathrm{seed}}$: exact two-sided sign-flip test over seeds (minimum attainable 0.0625 with five seeds, 0.002 with ten). Heat, Cahn--Hilliard and Navier--Stokes use the ten-seed confirmation group (Navier--Stokes: all ICs as recorded); the others the five-seed main matrix. The family was chosen after the results were seen.}

### 11. Bound handling.

\paragraph{Bound handling.} On Cahn--Hilliard, enabling the restoration on PI-NCA lowers the ten-seed error from $0.528$ to $0.368$ ($1.43\times$, all ten seeds). Panel (b) of Figure~\ref{fig:ablation} decomposes this on the MS-PI-NCA backbone: clipping alone accounts for the accuracy gain ($0.515\to0.359$), and restoring the total afterwards, uniformly or by headroom, leaves the error unchanged (intervals $[0.99,1.01]$ and $[0.97,1.05]$) while reducing the drift from 19 units to $10^{-4}$ and $5\times10^{-5}$. The restoration therefore makes clipping compatible with conservation; it is not an accuracy device. Proposition~\ref{prop:proj} gives the headroom rule a guarantee that the uniform rule lacks, but in these experiments the practical difference is small. A local flux limiter \citep{boris1973flux,zhang2010maximum} ~~could provide~~ **provides**  the same bound with a strictly local ~~update~~ **update: each face flux is scaled by the smaller of its donor cell's outflow factor**  and ~~was not tested.~~ **its receiving cell's inflow factor, so that no cell can leave $[\ell,h]$ and every flux stays antisymmetric. On PI-NCA it replaces clip and restoration with no global step, and over seeds 0--4 its error is $0.259$ against $0.377$ for PI-NCA+B ($1.45\times$, every seed); on the MS-PI-NCA backbone it reaches $0.253$ against $0.359$ ($1.42\times$, every seed; Table~\ref{tab:bounds}).**  The restoration should be enabled only for genuinely bounded fields: it changes nothing on heat or Allen--Cahn and more than doubles the error on shallow water.

### 12. Is it the automaton or the flux head?

**We then repeated the controls that bear on the main claims under the protocol of the main matrix ($48^2$, 1,200 steps, batch 32, seeds 0--4 and the same held-out conditions) on shallow water and Cahn--Hilliard, and added a per-field mean-projected residual control: the PI-NCA trunk with a free increment whose spatial mean is removed field by field, which preserves every field's total exactly, as the flux head does, but by projection instead of divergence (4,544 parameters for one field). Table~\ref{tab:controls} gives the seed-level comparisons. These runs used different hardware from the main matrix; re-training two shallow-water PI-NCA seeds on it reproduced the main-matrix per-seed errors to within 0.1\%.**

**\begin{table}[t]**

**\centering**

**\caption{\textbf{Controls under the main protocol} ($48^2$, 1,200 steps, batch 32, seeds 0--4, eight held-out ICs each; reference models from the main matrix, and on Cahn--Hilliard seeds 0--4 of the ten-seed group). Notation as in Table~\ref{tab:claims}. On Cahn--Hilliard, a single field, the lumped and per-field projections coincide.}**

**\label{tab:controls}**

**\small**

**\resizebox{\linewidth}{!}{%**

**%%TABLE:review_controls%%**

**}**

**\end{table}**

### 13. The head transfers.

\paragraph{The head transfers.} On heat and shallow water the flux head lowers the error of every backbone on both seeds: by $2.1\times$ and $2.4\times$ for the FNO, $1.7\times$ and $3.0\times$ for ResNet-S, and $1.5\times$ and $1.3\times$ for U-Net-S. It also transfers conservation; the FNO's heat drift falls from $1.5$ to $2.4\times10^{-4}$ units. On Cahn--Hilliard at this scale the head does not help any backbone and hurts the FNO ($0.78\times$ on both seeds). One flux model, U-Net-S with the flux head on Cahn--Hilliard, shows a drift of 0.032; we attribute it to the divergence guard, which acts after the conservative update, but have not verified this. **Under the main protocol the shallow-water result holds on every seed: the flux head lowers the error of the FNO by $1.39\times$ $[1.27,1.55]$, of ResNet-S by $1.39\times$ $[1.11,1.84]$ and of U-Net-S by $1.43\times$ $[1.19,1.84]$, and the FNO with the flux head ($0.0063$) is the most accurate shallow-water model we trained. On Cahn--Hilliard it again hurts the FNO ($0.92\times$, five of five seeds) and resolves no difference for ResNet-S or U-Net-S.**  The benefit of predicting fluxes is therefore not specific to cellular automata.

### 14. FINN-style: stronger on Cahn--Hilliard, weaker on shallow water.

~~\paragraph{FINN-style is~~ **\paragraph{FINN-style:**  stronger ~~at matched size.} The~~ **on Cahn--Hilliard, weaker on shallow water.} At reduced scale the**  FINN-style network is more accurate than PI-NCA on all three phenomena and both seeds: by $2.7\times$ on heat, $1.2\times$ on shallow water and $2.5\times$ on Cahn--Hilliard, at a similar parameter count (4,672 against 4,576) and per-step latency. **Under the main protocol the shallow-water ranking reverses: PI-NCA is $1.20\times$ more accurate (five of five seeds). On Cahn--Hilliard the FINN-style network remains $1.8\times$ more accurate than PI-NCA (five of five seeds) and has the lowest mean error of any model we trained on that phenomenon, bounded flux models included, although the difference from those is not resolved at five seeds.**  If the goal is the most accurate conservative local emulator at a fixed budget, ~~a facewise~~ **neither**  parameterisation ~~is the better default~~ **dominates**  in our measurements. Why ~~it~~ **the facewise network**  is ~~stronger, particularly~~ **stronger**  on ~~Cahn--Hilliard,~~ **Cahn--Hilliard**  is not resolved; its explicit jump-proportional diffusive flux is one candidate explanation. Removing conservation from FINN (adding a learned source) makes it $3.3\times$ worse on heat and $1.6\times$ worse on shallow water on both seeds, which is consistent with a benefit from imposing conservation on these problems; on Cahn--Hilliard the source variant is slightly more accurate ($0.065$ against $0.071$, both seeds), although adding the source head also changes the model's parameterisation and ~~capacity. Whether these rankings hold under~~ **capacity;**  the ~~full protocol is~~ **source variant was not repeated under**  the ~~most important open question for this paper.~~ **main protocol.**

### 15. Per-field totals, and how they are imposed.

\paragraph{Per-field ~~conservation matters.}~~ **totals, and how they are imposed.}**  The lumped control keeps the sum over all shallow-water fields to within $7\times10^{-4}$ units, yet its three fields drift by $2.4$, $7.0$ and $4.6$ units, and it is $6.2\times$ less accurate than PI-NCA on both seeds. This is the failure that Proposition~\ref{prop:perfield} excludes. The control differs from PI-NCA in two ways at once, the granularity of conservation and the mechanism (projection rather than ~~divergence); a~~ **divergence), and the**  per-field mean-projected ~~residual head would separate~~ **control separates them. Under**  the ~~two~~ **main protocol on shallow water it is $3.1\times$ less accurate than PI-NCA ($[2.4,4.0]$, five of five seeds)**  and ~~was not trained.~~ **no more accurate than the lumped control ($0.95$ $[0.60,1.42]$). The accuracy gap therefore comes from the mechanism: imposing the totals by projecting a free increment is much less accurate than predicting a flux whose divergence updates the state, while the granularity of the constraint governs the per-field totals but has no resolved effect on accuracy. On Cahn--Hilliard the projection control is within 6\% of PI-NCA (not resolved).**

### 16. Stability without the guard

We removed the guard and ran 96-step rollouts, counting a rollout as failed once it becomes non-finite or exceeds ten times the reference's range (stress group, $16^2$, one seed, eight conditions). On heat and Navier--Stokes no model fails. On Cahn--Hilliard every unbounded model fails, the standard NCA, PI-NCA, MS-PI-NCA, the FNO, the ResNet and the U-Net, with median survival between 58 and 73 steps, and every bounded variant (MS-PI-NCA with clip and uniform or headroom restoration) survives all 96 steps (Figure~\ref{fig:stability}; Table~\ref{tab:stability}). This survival is guaranteed by construction: a bounded model's state cannot exceed the failure threshold. The experiment shows that unbounded models, conservative or not, leave the admissible range on this problem; it does not show that the bounded models' long trajectories are accurate, which we did not ~~measure, and no~~ **measure. We then added**  clipped **versions of every**  unconstrained ~~model was included.~~ **baseline (NCA, ResNet, ResNet-S, U-Net, U-Net-S, FNO and FNO-S, each with and without total restoration), PI-NCA+B, and PI-NCA and MS-PI-NCA with the local flux limiter of Section~\ref{sec:ablation}; re-running the original ten models first reproduced their failure statistics exactly. All seventeen added models survive all 96 steps (Table~\ref{tab:stress2}). Survival without the guard is therefore a property of the bound, available to any architecture, not of the flux form.**  Conservation alone did not prevent failure.

### 17. Sensitivity to the training recipe

**\subsection{Sensitivity to the training recipe}**

**\label{sec:recipe}**

**Every model is trained with one shared recipe (Section~\ref{sec:setup}). To check whether the comparisons of Table~\ref{tab:claims} depend on it, we retrained each model that enters them, on all five phenomena of that table, at a three times higher learning rate ($3\times10^{-3}$) and with the shared rate decayed to zero by a cosine schedule, otherwise unchanged (seed 1, eight held-out conditions), and compared each with the same seed under the shared recipe (Figure~\ref{fig:recipe}, Table~\ref{tab:sweep}). On shallow water the shared recipe remains the best setting for PI-NCA, the other models gain 4--29\% from one of the two changes, and every shallow-water ordering in Table~\ref{tab:claims} is unchanged at each model's best setting. On advection--diffusion the U-Net improves by $1.7\times$ at the higher rate ($0.0022$) but remains behind PI-NCA ($0.0013$), the cosine schedule helps ResNet-S ($2.1\times$), and PI-NCA and the FNO stay within 1\% of each other at their best settings. On Cahn--Hilliard the higher rate improves every model: PI-NCA+B by $1.25\times$ ($0.317$), MS-PI-NCA+B by $1.09\times$ ($0.361$), the FNO by $1.11\times$ and the ResNet most, by $1.30\times$ ($0.371$), whereas the cosine schedule helps none. At each model's better setting PI-NCA+B remains the most accurate of these four on this seed, but MS-PI-NCA+B and the ResNet are within 3\% of each other. On heat, one of the two changes improves every model except MC-PI-NCA, MS-PI-NCA most ($2.0\times$), and on Navier--Stokes the higher rate improves the flux models and the standard NCA by 3--16\% and the cosine schedule improves the FNO by 13\%. At each model's best setting every heat and Navier--Stokes ordering in Table~\ref{tab:claims} keeps its direction on this seed except one: the standard NCA at the higher rate ($0.401$) has a lower error than the identity floor ($0.438$).**

**We repeated the comparisons that the sweep moved at more seeds, at $3\times10^{-3}$ (Table~\ref{tab:tuned}). On Cahn--Hilliard (seeds 0--4) the higher rate improves PI-NCA+B on every seed ($1.15\times$), MS-PI-NCA+B on three and the FNO on every seed, whereas the ResNet improves on three seeds, is worse on one and fails on the fifth (error $2.0$). At each model's better setting both bounded flux models remain more accurate than the ResNet on every seed ($1.37\times$ and $1.32\times$) and than the FNO ($1.85\times$ and $1.78\times$); with both at $3\times10^{-3}$, each bounded flux model is more accurate than the ResNet on every seed, including the four on which the ResNet trains stably. On advection--diffusion the U-Net's gain does not hold over five seeds ($1.06\times$ $[0.57,1.84]$, three of five), and PI-NCA remains more accurate than the U-Net at its better setting on every seed ($2.19\times$). On Navier--Stokes we trained the standard NCA and PI-NCA at $3\times10^{-3}$ on the ten seeds of the confirmation group. The higher rate leaves PI-NCA unchanged ($0.99\times$ $[0.97,1.01]$), and it remains more accurate than the identity floor on every seed ($1.15\times$). The standard NCA has a lower error than the identity floor on eight of ten seeds, by a median of 7\%, but on the other two its error exceeds 1 ($3.0$ and $2.1$), so over ten seeds it is still not consistently better than the floor ($0.58$ $[0.33,1.09]$ in the notation of Table~\ref{tab:claims}, $p_{\mathrm{seed}}=0.50$). At more seeds, no comparison in Table~\ref{tab:claims} changes direction.**

**\begin{figure}[t]**

**\centering**

**\includegraphics[width=\linewidth]{fig_recipe.pdf}**

**\caption{\textbf{Sensitivity to the training recipe} (recipe sweep, seed 1). Each marker is one model's error at a three times higher learning rate (circles) or with cosine decay of the shared rate (triangles), divided by its error under the shared recipe. Most changes stay within $\pm30\%$. At each model's best setting, the only ordering of Table~\ref{tab:claims} that reverses on this seed is the standard NCA against the identity floor on Navier--Stokes, and it does not hold over ten seeds (text). Values per model in Table~\ref{tab:sweep}.}**

**\label{fig:recipe}**

**\end{figure}**

### 18. A working hypothesis for practitioners.

\paragraph{A working hypothesis for practitioners.} Within the periodic systems tested, the evidence supports a short guide (Figure~\ref{fig:guide}), which we offer as a hypothesis rather than a rule. If each chosen variable obeys a source-free balance law, a flux head with one flux pair per field is preferable to a free increment on the same backbone, and it eliminates structural drift in exact arithmetic, before any subsequent modification of the state such as a guard or clip. Whether it is preferable to other conservative parameterisations depends on the ~~target and protocol;~~ **target: under the main protocol PI-NCA was more accurate than**  a facewise network **on shallow water and less accurate on Cahn--Hilliard, and it**  was ~~stronger in our reduced-scale comparison.~~ **much more accurate than imposing the totals by projection.**  If the reference confines the state to a hard range, **limit the fluxes locally, the most accurate option we tested, or**  clip and restore the total; otherwise leave the restoration off. If the dynamics create or destroy the quantity, do not impose the constraint; a flux head plus a learned source term is the natural extension and was not tested for NCAs. If the dynamics are globally coupled, expect a gap to global models.

### 19. What the automaton contributes.

\paragraph{What the automaton contributes.} The controls separate two things that are easy to conflate. The flux head with a fixed divergence is responsible for exact conservation and for the accuracy changes on conservative and reactive dynamics; **on shallow water**  it attaches to spectral and convolutional backbones with similar effect. The cellular automaton contributes a compact, homogeneous and strictly local rule: a few thousand stored weights, a 15-cell update neighbourhood, no global communication in the unbounded configuration, and natural transfer to larger periodic domains. These are properties of the backbone, not of the conservation law. The facewise FINN-style network is also compact (4,672 parameters) and strictly local, with a five-cell update neighbourhood, and **under the main protocol**  was more accurate ~~in our reduced-scale comparison;~~ **than PI-NCA on Cahn--Hilliard and less accurate on shallow water;**  we did not test its transfer to other grid sizes. The prior also assumes that the conserved variables are known in advance; where they are not, approaches that learn invariants from data are the relevant alternative \citep{alet2021noether,liu2021machine}.~~\paragraph{What would change our conclusions.} Four experiments, all feasible with the released code, would most directly test the claims of this paper: (1) the matched head swap on all ten phenomena under the main protocol; (2) FINN-style networks and flux-equipped CNN and FNO backbones under the main protocol on shallow water and Cahn--Hilliard, together with a per-field mean-projected residual control; (3) clipped and total-restored unconstrained baselines on Cahn--Hilliard, in both the accuracy and guard-free settings, and a local flux limiter in place of the global restoration; and (4) a small, equal-opportunity learning-rate and schedule sweep for every model, with more seeds for the comparisons that are currently close. We would also re-run Navier--Stokes with a dealiased, stable reference.~~

### 20. Limitations.

(i)~All domains are periodic and regular; non-periodic boundaries need explicit boundary fluxes. (ii)~Uncertainty rests on five or ten training seeds, which limits the attainable significance; the **main-protocol controls have five seeds, and the**  head-transfer, three-dimensional and stress experiments **and the recipe sweep**  have one or two seeds and are ~~exploratory.~~ **exploratory; the recipe comparisons that the sweep moved were repeated at five or ten seeds.**  (iii)~No model received per-architecture ~~tuning,~~ **tuning in the main matrix,**  the learning rate is held constant without decay or averaging, and the full ResNet saw half as many training samples; rankings are specific to this ~~recipe.~~ **recipe, although the checks of Section~\ref{sec:recipe} (a higher learning rate and a cosine schedule, with the comparisons they moved repeated at five or ten seeds) reverse none of the orderings in Table~\ref{tab:claims}.**  (iv)~Our FINN-style model is a re-implementation applied unchanged to every phenomenon, not a reproduction of the original equation-specific models. (v)~The linear targets are exactly representable by a $3\times3$ stencil, so their rankings measure optimisation under a fixed budget. (vi)~The Cahn--Hilliard target is a clipped, under-resolved discrete map that conserves only approximately; we measured neither its free energy nor coarsening statistics, and the restoration conserves mass, not free energy. (vii)~The Navier--Stokes reference diverges on about 6\% of initial conditions, which affects both training targets and evaluation. (viii)~Primary evaluation uses end-of-rollout error and drift. Apart from the error-growth curves of Figure~\ref{fig:growth} and one spectral diagnostic on heat (55\% of PI-NCA's residual energy lies in the upper half of the spectrum, against 4\% for the FNO), systematic physical diagnostics (energy and enstrophy, positivity, maximum-principle violations) and long-horizon accuracy were not evaluated. (ix)~No symmetry priors are imposed, and models are not conditioned on PDE coefficients. (x)~All computations are in single precision; drift was not measured in double precision or as a function of rollout length beyond the illustrations in Figure~\ref{fig:rollouts}.

### 21. Conclusion

Changing what a neural cellular automaton predicts, from a state increment to a flux whose discrete divergence updates the state, preserves every field's total in exact arithmetic, and to single-precision round-off in rollouts that no guard or clip modifies, and, on a matched backbone, changes accuracy in the direction predicted by whether the target conserves that total. With uncertainty estimated over independently trained seeds, the clearest benefit is on a coupled conservation law, shallow water, where compact flux models are the most accurate models tested at a per-cell cost similar to an FNO's. Elsewhere the picture is more qualified: the Cahn--Hilliard lead depends on ~~clipping,~~ **the bound, which lifts clipped convolutional baselines to the same accuracy, although flux models with a local flux limiter are the most accurate we trained there;**  heat shows ~~no consistent~~ **at most a small**  advantage over small convolutional ~~networks,~~ **networks;**  and reactive dynamics are harmed. The benefit belongs to the flux head rather than to the automaton, and **comes from updating by a divergence rather than from conserving the totals as such;**  a facewise finite-volume network is stronger at matched ~~size.~~ **size on Cahn--Hilliard but not on shallow water.**  Conservation by construction is therefore best viewed as a prior to be matched to the structure of the target, and cellular automata as a compact, strictly local setting in which that prior can be studied.

### 22. Supplementary results

**\begin{table}[!htbp]**

**\centering**

**\caption{\textbf{Guard-free stability of clipped and limited models on Cahn--Hilliard} (same stress group and settings as Table~\ref{tab:stability}). ``+ clip'': the model's output is clipped to the reference's measured range after every step; ``+ restore'': each field's total is then restored by the capacity-proportional rule of Section~\ref{sec:method}; ``+ limiter'': the local flux limiter of Section~\ref{sec:ablation}. ``Out-of-range cells'' is the share of cells outside that range over the training horizon.}**

**\label{tab:stress2}**

**\small**

**%%TABLE:review_stress%%**

**\end{table}**

**\begin{table}[!htbp]**

**\centering**

**\caption{\textbf{Recipe sensitivity} (recipe sweep: $48^2$, 1,200 steps, batch 32, seed 1, eight held-out ICs). Mean error of seed 1 under the shared recipe (constant learning rate $10^{-3}$, from the main matrix and, for heat, Cahn--Hilliard and Navier--Stokes, the ten-seed group), at $3\times10^{-3}$, and with $10^{-3}$ decayed to zero by a cosine schedule; bold is the best of the three. ``Best / paper'' below 1 means a change helps. The full ResNet uses batch 16 in every setting, as in the main matrix.}**

**\label{tab:sweep}**

**\small**

**%%TABLE:review_sweep%%**

**\end{table}**

**\begin{table}[!htbp]**

**\centering**

**\caption{\textbf{Recipe check at more seeds} ($48^2$, 1,200 steps, batch 32, seeds 0--4, eight held-out ICs each; Navier--Stokes seeds 0--9, all ICs as recorded). Rows marked $3\times10^{-3}$ use that learning rate; the reference runs use the shared recipe on the same seeds. Rows without a mark compare each model at its better setting (lower five-seed mean). Notation as in Table~\ref{tab:claims}.}**

**\label{tab:tuned}**

**\small**

**\resizebox{\linewidth}{!}{%**

**%%TABLE:review_tuned%%**

**}**

**\end{table}**

**\begin{table}[!htbp]**

**\centering**

**\caption{\textbf{Twenty seeds} on heat and Cahn--Hilliard: the ten seeds of the confirmation group and seeds 10--19 trained under the same protocol (160 held-out ICs). Notation as in Table~\ref{tab:claims}; the sign-flip test is exact.}**

**\label{tab:seeds}**

**\small**

**\resizebox{\linewidth}{!}{%**

**%%TABLE:review_seeds%%**

**}**

**\end{table}**

**\begin{table}[!htbp]**

**\centering**

**\caption{\textbf{Clipped baselines in the accuracy setting} (Cahn--Hilliard, main protocol, seeds 0--4, eight held-out ICs each). (a) Every unconstrained baseline with the clip and capacity-proportional total restoration of Section~\ref{sec:method}, and PI-NCA and MS-PI-NCA with the local flux limiter of Section~\ref{sec:ablation}. (b) Seed-level comparisons; reference models from seeds 0--4 of the ten-seed group, FINN-style from Table~\ref{tab:controls}. Notation as in Table~\ref{tab:claims}.}**

**\label{tab:bounds}**

**\small**

**(a)\par\smallskip**

**%%TABLE:review_bounds%%**

**\par\medskip(b)\par\smallskip**

**\resizebox{\linewidth}{!}{%**

**%%TABLE:review_bounds_cmp%%**

**}**

**\end{table}**

## Claims table (Table 4)

### 1. Start of file

~~Adv.--diff.~~ **Adv.--diff.$^{\dagger}$**  & PI-NCA & ~~0.00150\,$\pm$\,$6.8\!\times\!10^{-4}$~~ **0.00164\,$\pm$\,$6.5\!\times\!10^{-4}$**  & FNO & ~~0.00123\,$\pm$\,$1.2\!\times\!10^{-4}$~~ **0.00145\,$\pm$\,$3.8\!\times\!10^{-4}$**  & ~~0.82 [0.65, 1.19]~~ **0.88 [0.66, 1.18]**  & ~~1/5~~ **5/10**  & ~~0.438~~ **0.482**  \\

## New files (additions, not in the word diff)

- Figures in the main text: `paper/figures/fig_bounds.pdf` (Cahn–Hilliard bound handling), `paper/figures/fig_recipe.pdf` (recipe sensitivity).
- Tables (generated by `analysis/review_tables.py` into `paper/analysis/tables/`): `review_controls`, `review_stress`, `review_sweep`, `review_tuned`, `review_seeds`, `review_bounds`, `review_bounds_cmp`.
