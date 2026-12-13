# A local rank-16 certificate and downstream routing

Consider one decoding decision with the same input prefix, fixed parameters
and deterministic greedy decoding. Distinguish the pre-softmax router gap,
a score gap observed at an intermediate layer and the final logit gap. The
three can differ.

## Two ways to lose the final token

1. Fix any raw router gap $M>0$ and any $\varepsilon>0$. Set the first
   sixteen raw scores to zero and all the others to $-M$. Break ties
   deterministically. The sixteenth coefficient is $1/16$ under top-16
   normalization, or $1/8$ with the top-eight denominator. Take its
   scalar output to be $32\varepsilon$ or $16\varepsilon$, respectively.
   All other first-layer contributions together equal $-\varepsilon$.
   The full state is $+\varepsilon$ and the muted state is $-\varepsilon$.
   A second router scores two experts by $(0,h)$ and takes the larger.
   Their constant score vectors are $(1,0)$ and $(0,1)$. The winners
   differ and both final margins are one. The first router can be
   arbitrarily far from its selection boundary in raw scores. A gap
   between probabilities would be bounded. This construction specifies
   an abstract model with two experts in the second layer.
2. First-layer scores may even have the same winner. Use masses
   $p_1=\ldots=p_{15}=0.066$ and $p_{16}=0.01$, with ordinary
   normalization. Add $(0.01,0)$ to $(0.495,0.400)$.
   The two margins $0.095$ and $0.105$ exceed $2(0.01)$.
   The next router compares $x_1$ and $1.25 x_2$. Its residual updates
   are $(0,0)$ and $(0,1)$. The full path ends at $(0.505,0.400)$.
   The muted path ends at $(0.495,1.400)$. This second example comes
   from the fourth Neon exchange. Both examples use strict comparisons
   at every boundary that changes.

The first example was proposed during the author's review. Neither example
establishes minimality over all architectures or a frequency of such
failures in deployed models.

## A conditional certificate

Let $x_\ell$ and $\tilde x_\ell$ denote the original and muted states.
Include all caches, hidden variables and routing controls that can affect
this decision in the state. Use the same norm to define the input radius
and each gain. For the intervention directly on the mixture,
$R_1=\|(p_{16}/D)v_{16}\|$ in exact arithmetic. If a later normalization
or residual transform belongs to the first block, propagate the bound
through it as well.

For each subsequent layer, assume bounds on a region containing both
states. A sufficient choice is the reference ball of radius $R_{\ell-1}$.
Require the following.

* Each router score changes by at most $E_\ell=G_\ell R_{\ell-1}+
  \rho_\ell$, including any extra numerical error $\rho_\ell$.
* The gap between positions $k$ and $k+1$ at the reference input exceeds
  $2E_\ell$. Thus every selected score remains above every excluded score.
* With this selection fixed, the entire layer has a bound
  $R_\ell=L_\ell R_{\ell-1}+\tau_\ell$. It must account for changing
  router weights, residuals, normalization and the expert calculations.
  The term $\tau_\ell$ covers additional arithmetic or state errors.
  If several sites or tokens can affect the result, enforce the selection
  test at each relevant site and include their joint state.

Induction gives the radius at the output. With a per-logit head bound
$G_{\rm head} R_L+\rho_{\rm head}$, a sufficient final gap is strictly
larger than twice that quantity. For an affine head and an infinity-norm
state radius, a sharper test compares the winning class $a$ against each
rival $j$ using $\|W_a-W_j\|_1 R_L$ plus the pairwise numerical error.
Equality can permit a tie. A route can change without changing the
answer, for example when both experts return identical scores. A certificate
failure is therefore inconclusive. Repeat the argument at each identical
prefix to certify a sequence. No per-layer gains have been measured here.

## The top-eight denominator within a fixed top sixteen

Let $p,q$ be nonnegative probability vectors of length $n\ge16$.
Write $d(p)=\max_{|A|=8}\sum_{i\in A}p_i$. The subsets attaining the
maximum can differ for $p$ and $q$. Comparing the maximizing subset in one
direction and then the other gives

$$
 |d(p)-d(q)|\le\min\{8\|p-q\|_\infty,\tfrac12\|p-q\|_1\}.
$$

The second term uses the equal totals. The sum of the positive
coordinate differences equals half the one-norm. Also $d(p)\ge 8/n$
by averaging. Assume the selected set $T$ of sixteen is the same for
both inputs. Write $A(p,v)=\sum_{i\in T}p_i v_i/d(p)$.
If $\max_i\|w_i\|\le B$ and $\max_i\|v_i-w_i\|\le b$ on $T$,
then $\|A(q,w)\|\le2B$. Subtract the two numerators over $d(p)$,
add the denominator change times $A(q,w)$, and apply the triangle
inequality to obtain

$$
 \|A(p,v)-A(q,w)\|
 \le 2 b+\frac{B}{d(p)}
 \left(\sum_{i\in T}|p_i-q_i|+2|d(p)-d(q)|\right)
 \le 2 b+\frac{nB}{4}\|p-q\|_1 .
$$

Thus the correction using the **sum** of the eight largest probabilities
can tolerate an internal swap between ranks eight and nine under these
bounds. A rank-dependent operation that changes which expert is muted, or
a proof using fixed identities for the first eight terms, needs its own
stability check. An approximate selector, a denominator clamp, an
unnormalized mass vector and floating-point reductions require separate
analysis. The proof above concerns the exact normalized formula. The
shared term must be bounded separately if it changes.

## Check the examples

Run `python -I -B routing_examples.py` in this directory. The script uses
exact fractions for the scalar examples and the residual example.
It also checks 900 assignments in which ranks eight and nine swap within
a fixed top sixteen. The finite checks illustrate the inequalities. They
do not establish floating-point bounds for a particular engine.
