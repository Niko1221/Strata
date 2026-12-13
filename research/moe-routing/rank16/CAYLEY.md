# Time vectors, Cayley frames and the scope of triality

## Contract for the directional QSA bound

The [decode kernel](../../../engine/include/strata/kernels/hp_lightcone_qsa_decode_v23.hpp)
uses a directional query difference. Its reference is the most recently
saved non-bypassed query. It need not be the immediately preceding token.
The [layer](../../../engine/src/core/layer.cpp) supplies a normalized,
position-rotated query. The
[bridge](../../../engine/src/kernels/cuda/hp_lightcone_bridge.cu)
requires four heads, dimension 128 and blocks of four tokens.

Consider one head, in real arithmetic. A block of keys lies in a ball
with center $c$ and radius $r$. Define $v=q_t-q_s$. The incremental
upper bound contains the term

$$
 [\langle v,c\rangle+r\|v\|_2]_+ .
$$

Both terms are unchanged by a common orthogonal change of coordinates.
This is a statement about the features. Causality of a time mask by
itself imposes no such transformation law. For a translation of positions
to reduce to this case, every relevant query, key, center and history
must transform consistently. Block membership, mask, cutoff, bias,
tie resolution and sequence identity must correspond. Neither bitwise
equality after quantization nor a statistical covariance follows.
When keys are appended, the enclosing ball and the previous score bound
must still cover the new keys.

## Time-dependent frames

For a real skew matrix $A_t$ let $O_t=(I+A_t)(I-A_t)^{-1}$.
The factors commute, $I-A_t$ has no null vector and $O_t^\top O_t=I$.
See [Gallier on the Cayley representation](https://www.cis.upenn.edu/~jean/invers.pdf).
This is one chart on the orthogonal group. A matrix with eigenvalue
$-1$ is outside this chart.

Use primes for the coordinates $q'_t=O_t q_t$. A passive change of basis
requires transport $P_{t\leftarrow s}=O_tO_s^\top$. Then

$$
 q'_t-P_{t\leftarrow s}q'_s=O_t(q_t-q_s),
 \qquad
 P_{u\leftarrow t}P_{t\leftarrow s}=P_{u\leftarrow s}.
$$

Apply the same transport to old keys and centers represented in frame
$s$. The directional vector transforms equivariantly. The directional
score is invariant. Raw subtraction in two different frames need not
satisfy this identity. The parameter of a Cayley chart is generally
not additive, so recomputing the chart from just the elapsed time
requires another argument.

**Negative control.** Take a physically fixed singleton key $e_2$,
$q_s=e_1$, $q_t=e_2$, and a quarter-turn $P$ sending $e_1$ to $e_2$.
The old score is zero. Replacing only the query difference with
$q_t-Pq_s=0$ leaves an erroneous bound zero and would prune the score one
at cutoff $1/2$. A physical change in the query must remain visible.
An exact decomposition with a fixed key uses

$$
 q_t-q_s=(q_t-Pq_s)+(P-I)q_s .
$$

The second term cannot simply be dropped. The current kernel uses
direct differences in its common frame. This note installs no rotation
in the engine.

## Distinct representations

[Triality](https://math.ucr.edu/home/baez/octonions/node7.html) supplies
three linked actions on eight-dimensional inner-product spaces. In the
octonion convention $T(x,y,z)=\langle xy,z\rangle$, take a unit octonion
$a$. The three actions $x\mapsto ax$, $y\mapsto ya$ and $z\mapsto(az)a$
preserve $T$ by the Moufang identity $(ax)(ya)=(a(xy))a$ and norm
multiplicativity. Each action is orthogonal. They may differ from
one another. At $a=e_1$ and $x=y=e_2$, the mixed dot product
$\langle ax,ya\rangle=-1$ although $\langle x,y\rangle=1$.
For the existing QSA score use the same orthogonal action on paired
features, or provide an explicit invariant pairing. Repeating such
blocks across 128 coordinates would be a new implementation choice.

For square real matrices $A,B$, preserving every dot product
$\langle Aq,Bk\rangle=\langle q,k\rangle$ is equivalent to
$A^\top B=I$. Test all pairs of basis vectors for necessity.
For orthogonal actions this gives $B=A$. A single query and key
can agree for other choices. Without orthogonality the general
square solution has invertible $A$ and $B=A^{-\top}$. That pairing
does not automatically preserve Euclidean radii in a pruning bound.

A Cayley rotation can have negative entries. Its entrywise squares
form a doubly stochastic matrix, but need not preserve inner products.
For example, squaring the entries of a rotation with cosine $3/5$ and
sine $4/5$ gives a row of squared norm $337/625$. A doubly stochastic
mHC mixing matrix therefore has a different contract.

## Optional spectral hypothesis

The [Riemann hypothesis](https://www.claymath.org/millennium/riemann-hypothesis/)
is assumed only in this paragraph when specializing to nontrivial zeta
zeros. For any complex number $\rho$ with $z=\rho-1/2=a+i\gamma\ne1$,

$$
 \left|\frac{1+z}{1-z}\right|^2-1
 = \frac{4a}{(1-a)^2+\gamma^2}.
$$

Thus this Cayley multiplier has unit modulus exactly when
$\operatorname{Re}\rho=1/2$. Assuming RH gives a conditional source of
unit phases for nontrivial zeros. Conversely, asserting unit modulus
for every such zero would already require the critical-line conclusion.
Taking only a real frequency $\gamma$ and starting with $i\gamma$
would discard $a$ in advance. The QSA invariance, the rank-16 bounds
and the triality check have no dependency on RH. There is no proof of
RH in these files and no use of zeta zeros in deployed decoding.

## Reproduction

Run both programs here with Python 3.12. They use the standard library.

```sh
python -I -B cayley_frames.py
python -I -B triality_examples.py
```

- Nine frames, five vectors for each query and five keys give 10,125
  exact comparisons. The transported dot product matched in all cases.
  With raw subtraction 5,580 comparisons differed.
- The [octonion orientation](../../inkling-bonsai2/spin8_clifford.py)
  is fixed. Seven axes and five rational parameters give 35 triples.
  All 512 tensor entries were checked per triple, for 17,920 equalities.
- The spectral identity was checked on 615 rational input pairs.
  These inputs are synthetic. None is offered as a zeta-zero measurement.

The counts describe deterministic checks. No random sampling, performance
measurement or validation of CUDA interval arithmetic is involved.
