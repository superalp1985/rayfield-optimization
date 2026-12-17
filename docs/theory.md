# Mathematical Program

## 1. Object of study

At a current state \(w\in\mathbb R^d\), a finite ray bundle is

\[
\gamma_i(s)=w+s d_i,\qquad d_i\in S^{d-1},\quad i=1,\ldots,N.
\]

The sensing operator is the collection of available directional observations

\[
\mathcal S_{D,R} f(w)=
\{f(w+s d_i),\ \partial_{d_i}f(w+s d_i),\ \partial^2_{d_i}f(w+s d_i):
s\in R,\ i=1,\ldots,N\}.
\]

The project combines four mathematical layers:

1. finite-direction geometry and spherical coverage;
2. reconstruction of first- and second-order directional jets;
3. multiscale allocation of finite sensing budget;
4. route selection, optimality gaps, and rare-event option value.

The exploit/explore mode distinction is an application-level corollary. It is
not the mathematical core.

## 2. First-order directional frame

Assume deterministic first-order observations

\[
y_i=\partial_{d_i}f(w)+\varepsilon_i
=d_i^\top g+\varepsilon_i,
\qquad
\mathbb E[\varepsilon]=0,\quad
\mathbb E[\varepsilon\varepsilon^\top]=\sigma^2 I_N.
\]

Define the frame operator

\[
S_D=\sum_{i=1}^N d_i d_i^\top\in\mathbb R^{d\times d}.
\]

The minimum-norm linear estimator is

\[
\widehat g=S_D^{+}\sum_{i=1}^N y_i d_i.
\]

If \(S_D\) is full rank,

\[
\mathbb E\|\widehat g-g\|_2^2=\sigma^2\operatorname{tr}(S_D^{-1}).
\]

Two immediate reference cases:

- **Orthonormal basis:** if \(d_1,\ldots,d_d\) is an orthonormal basis,
  \(S_D=I\), so the MSE is \(\sigma^2d\).
- **Orthogonal antipodal frame:** if \(D=[Q^\top,-Q^\top]\) with \(Q\)
  orthogonal and \(N=2d\), then \(S_D=2I\), so
  \[
  \mathbb E\|\widehat g-g\|_2^2=\frac{\sigma^2d}{2}.
  \]
  This is the minimum-MSE linear frame among equal-norm unit rows for fixed
  \(N=2d\), attained when all nonzero eigenvalues are equal.

For unnormalized Gaussian rows \(x_i\sim\mathcal N(0,I_d)\), the matrix
\(\sum_i x_i x_i^\top\) is Wishart and, for \(N>d+1\),

\[
\mathbb E[S_D^{-1}]=\frac{I}{N-d-1},
\qquad
\mathbb E\|\widehat g-g\|_2^2=\frac{\sigma^2d}{N-d-1}.
\]

This formula is a useful reference scale. Unit-normalized random directions
are not exactly Wishart distributed; the experiment therefore estimates
\(\operatorname{tr}(S_D^{-1})\) directly by Monte Carlo rather than relying on
the Gaussian formula.

Consequences:

- \(N<d\) cannot span the gradient from first-order directional derivatives.
- At \(N=d\), a random frame is full rank with probability one but can be
  arbitrarily ill-conditioned.
- More directions improve the noise average only after enough headroom above
  dimension.
- A structured orthogonal frame at \(N=2d\) can have dramatically lower
  estimation risk than a generic random frame with the same nominal count.

This is why angular coverage and estimation conditioning must be measured as
different quantities. Good shell coverage does not imply a good gradient
estimator.

## 3. Spherical coverage and blind spots

Define the projective covering radius

\[
\rho(D)=\max_{\|u\|_2=1}\min_{1\le i\le N}
\arccos |u^\top d_i|\in[0,\pi/2].
\]

Any direction \(u\) lies within angle \(\rho(D)\) of some measured direction.
At transverse radius \(s\), the worst-case unexplored angular gap has
transverse size at least proportional to \(s\rho(D)\). In a genuinely rugged
or route-bearing landscape, distant opportunities can remain unseen even when
the immediate local tangent is estimated accurately.

The dimension effect is severe. Typical covering angle of \(N\) well-spread
spherical points scales as \(N^{-1/(d-1)}\), up to dimension-dependent
constants. Holding angular resolution fixed therefore needs a number of
directions growing roughly exponentially with dimension. The exact constant
depends on the geometry and cannot be inferred from the two-dimensional
uniform-angle formula alone.

Required theoretical metrics for any direction design \(D\):

- frame eigenvalues and condition number;
- projective covering radius \(\rho(D)\);
- radial sample positions and interpolation error;
- pair \((\rho(D),\,\operatorname{tr}(S_D^{-1}))\), not \(N\) alone.

## 4. Curvature jet

Along a ray, second-order information is the directional curvature

\[
z_i=\partial_{d_i}^2 f(w)=d_i^\top H d_i.
\]

Recovering all entries of a symmetric Hessian requires the fourth-order design
tensor

\[
T_D=\sum_i d_i^{\otimes 4}
\]

to control the symmetric matrix space. There are \(d(d+1)/2\) independent
entries. Generic \(N\ll d^2\) measurements constrain only \(N\) quadratic
functionals of \(H\); they do not reconstruct a general Hessian.

Thus curvature information along rays must be modeled as:

- a directional sketch \(d_i^\top H d_i\), or
- a low-rank / subspace assumption on \(H\), or
- a nonparametric profile along each ray.

It is not generally a full local quadratic model.

## 5. Multiscale sample allocation

Let the total sensing budget be \(Q\). Split it into local and far scales:

\[
Q=\sum_{i=1}^N K_{\mathrm{near}}(i)
+\sum_{e=1}^{M_{\mathrm{refresh}}}\sum_{i=1}^N K_{\mathrm{far}}(i,e)
+Q_{\mathrm{verify}}.
\]

For a directional profile that is \(p\)-times differentiable, a radial grid
with spacing \(h\) has local interpolation error \(O(h^p)\). On a shell at
distance \(s\), however, transverse uncertainty also grows with the angular
covering radius:

\[
\Delta_{\mathrm{tangential}}(s)\approx s\,\rho(D).
\]

The general multiscale design problem is

\[
\min_{D,\{s_j\},\{q_j\}}
\mathbb E_{f\sim\mathcal F}
\left[
\mathrm{ApproxError}(f;D,\{s_j\})
+\lambda\,\mathrm{OracleGap}(f;D,\{s_j\})
\right]
\quad\text{s.t.}\quad \mathrm{Cost}(D,\{s_j\})\le Q.
\]

The near-real-time/far-cached architecture is one feasible solution class:
high radial resolution near \(w\), sparse or cached observations far away.
Whether it is optimal depends on the function class, dimension, query cost,
movement/commitment model, and required guarantee.

Open theoretical targets:

1. budgeted error bounds for piecewise directional profiles;
2. optimal radial allocation under a finite direction frame;
3. gain from cached far observations versus their staleness and refresh cost;
4. dimension regimes in which local frames or random subspaces dominate.

## 6. Routes, surrogate, and oracle gap

Let \(\Pi\) be the executable route set under the same action and resource
constraints. Let \(J(\pi)\) be the true total route cost. The full-information
oracle is

\[
\pi^\star\in\arg\min_{\pi\in\Pi}J(\pi),
\qquad J^\star=J(\pi^\star).
\]

Given sensing \(D\), a surrogate exposes a candidate set \(\Pi_D\subseteq\Pi\).
Define the best genuinely available candidate and the reported candidate:

\[
\pi_D^\star\in\arg\min_{\pi\in\Pi_D}J(\pi),
\qquad
\widehat\pi\in\Pi_D.
\]

Then the exact decomposition is

\[
\underbrace{J(\widehat\pi)-J^\star}_{\text{total oracle gap}}
=
\underbrace{J(\pi_D^\star)-J^\star}_{\text{coverage / representation gap}}
+\underbrace{J(\widehat\pi)-J(\pi_D^\star)}_{\text{selection / verification gap}}.
\]

This is algebraic, not an approximation. It is the right target for
experiments:

- first term: did sensing and route representation expose the good route?
- second term: did scoring, validation, and commitment select it?

Perception cost can be added to \(J\) when evaluating economic value. This
decomposition turns “exploration failed” into separately measurable claims.

## 7. Rare-hit option value and hard loss budgets

Let one exploration attempt produce a cost gain \(X=J_0-J_{\rm attempt}\)
relative to continuing the default route. A hit means \(X\ge\delta\).

For one attempt, let

\[
p=\Pr(X\ge\delta),
\qquad
G=\mathbb E[X\mid X\ge\delta],
\qquad
L=-\mathbb E[X\mid X<\delta].
\]

Under independent attempts, the probability of at least one hit in \(K\)
attempts is

\[
P_{\mathrm{hit}}(K)=1-(1-p)^K,
\]

and

\[
K_{\eta}=\left\lceil
\frac{\log(1-\eta)}{\log(1-p)}
\right\rceil
\]

attempts are needed for hit probability at least \(\eta\).

The expected additive gain after \(K\) attempts remains \(K\mathbb E[X]\).
It can be negative while \(P_{\mathrm{hit}}(K)\) is valuable. These are two
different objectives:

1. **Expected-cost objective:** maximize \(\mathbb E[X]\).
2. **Tail-option objective:** under a hard loss cap and resource constraint,
   maximize hit probability, conditional gain, or nonlinear utility.

If a discovered route is reusable for \(R\) uses and one campaign uses \(K\)
attempts, a simple additive model is

\[
U_{K,R}
=\sum_{t=1}^K X_t
+(R-1)\max_{t=1,\ldots,K}(X_t^{\mathrm{route}})_+.
\]

Here \(X_t\) includes all sensing and failure costs of the current attempt,
while \(X_t^{\mathrm{route}}\) is the path-quality gain of the discovered
route. Reuse can turn a negative one-shot campaign mean into a positive
long-run mean. The reuse horizon required for break-even is itself a key
empirical quantity.

This motivates the human exploration analogy without making it the theory:
default route as baseline, bounded-cost exploration as a lottery over
positive tail events, and successful discoveries as reusable capital.

## 8. Testable propositions

### P1: Frame conditioning

For equal nominal \(N=2d\), orthogonal antipodal directions have strictly
lower noisy-gradient MSE than generic random directions when \(\sigma>0\),
and the gap grows with \(d\).

### P2: Coverage–conditioning split

Two direction sets can have similar projective covering radius while very
different gradient estimation risk. Experiments must report both.

### P3: Oracle-gap decomposition

In sparse hidden-route terrains, much of the loss can be assigned to
representation/coverage gap or to selection/verification gap. Different
mechanisms require different remedies.

### P4: Tail-option regime

An exploration policy can have negative one-shot mean gain yet positive
utility under:

- a hard loss budget and tail objective; or
- sufficiently many repeated uses of a discovered route.

The empirical branching point between one-shot and reusable regimes should be
reported explicitly.

### P5: Dimension crossover

For fixed query cost and high \(d\), unstructured global ray exploration
cannot maintain constant angular resolution. If a low-dimensional route
manifold exists, random or learned subspaces may dominate full-sphere ray
bundles. This remains a hypothesis, not an established result.
