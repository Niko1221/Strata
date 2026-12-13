# A sharp score-to-weight bound for the corrected top sixteen

Fix the identities of sixteen routed experts. On their logits $z\in\mathbb R^{16}$,
put $A(z)$ equal to any set of eight largest entries and define

$$
 b_i(z)=\frac{\exp z_i}{\sum_{j\in A(z)}\exp z_j},\qquad i=1,\ldots,16 .
$$

The denominator equals the maximum of all eight-term partial sums of
exponentials. It is continuous, including at ties. The identity of a
maximizing set may change. In exact real arithmetic the optimal global
Lipschitz constant of $b$ from $\ell_\infty$ to $\ell_1$ is **9/4**.

## Ordinary normalization

For ordinary softmax $w$ over a fixed set, its derivative in a direction $v$
has entries $w_i(v_i-\sum_j w_jv_j)$. The one-norm of this linear map
applied to $v$ is convex in $v$. Each point of the unit cube is a convex
combination of sign vectors, so a maximum occurs at a sign vector.
If the positive signs have mass $p$, the derivative norm is
$4p(1-p)\le1$. Integrating along the score segment gives the global bound.
For at least two experts, splitting the probability equally between two
nonempty sign classes attains one as a derivative norm.

For experts $E_i$ with Lipschitz bounds at most $L_E$, diameter at most
$D_E$ at each input, and router gain $G$ into the infinity norm, the
ordinary mixture therefore has gain at most $L_E+D_E G/2$. Indeed, the
positive and negative parts of a weight difference have the same mass,
half its one-norm. After division by that mass each part gives a convex
combination. Their difference has norm at most $D_E$ by averaging the
pairwise differences. Zero mass is trivial. This argument works in any
normed output space and requires no enclosing ball of radius $D_E/2$.

## Corrected normalization

Within a cell with fixed $A$, set $\mu=\sum_{i\in A}b_iv_i$.
The derivative is $b_i(v_i-\mu)$, and the first eight weights sum to one.
The tail mass $t=\sum_{i\notin A}b_i$ satisfies $0<t\le1$ by order.
Use the same sign-vector reduction. Let $p$ be the positive mass in
$A$ and let $u=\max(p,1-p)$. The first eight terms contribute
$4u(1-u)$ and each tail absolute deviation from $\mu$ is at most $2u$.
Consequently

$$
 \|Db(z)v\|_1\le 4u(1-u)+2tu
 =\tfrac94-4(u-\tfrac34)^2-2u(1-t)\le\tfrac94.
$$

A line segment in score space has finitely many pairwise ordering
crossings, apart from pairs tied along the whole segment. Choose one
consistent order for persistent ties, even on a segment lying entirely
in a boundary hyperplane. Partition the parameter interval into finitely
many closed subintervals. On each, the selected formula extends smoothly
to a neighborhood. All admissible formulas agree at their shared endpoints
because the maximizing sum is unique as a value. The restricted map is
therefore absolutely continuous. Integrate the bounds and sum the lengths
of the subsegments. This argument does not require a derivative of the
full map at a tie.

For sharpness start from equal logits. Increase six at unit speed and
decrease ten at unit speed. In the right-hand derivative the top eight
contain six positive signs and two negative signs. Each initial weight
is $1/8$ and $\mu=1/2$. The sum of absolute changes is
$6(1/8)(1/2)+10(1/8)(3/2)=9/4$. Thus no smaller uniform constant works.
This is a limiting difference quotient, with no claim of a finite
nonzero pair attaining equality.

For exactly $m$ positive signs at the tie, the one-norm of the
right directional derivative is

$$
 \|b'(0;v)\|_1 =
 \begin{cases}
 m(12-m)/16 & 0\le m\le8,\\
 (16-m)/4 & 8\le m\le16.
 \end{cases}
$$

In the first case the eight leading signs have mean $m/4-1$.
In the second they all equal one. Only $m=6$ maximizes the expression,
giving exactly $\binom{16}{6}=8{,}008$ maximizing sign vectors.
Reversing any one of them gives $m=10$ and norm $3/2$. Freezing one
tie-breaking subset for every direction would incorrectly force equal
norms for opposite directions. The different directional norms rule out
a single linear derivative at the tie.

## Layer gain and limits

With $\|E_i\|\le M_E$ and $G$ bounding changes of the original logits
in the infinity norm, the corrected mixture admits the bound
$2L_E+(9/4)M_E G$. The factor two bounds the total weight.
Adding an identity skip and a shared branch gives the sufficient gain

$$
 1+L_{\rm shared}+2L_E+\tfrac94 M_E G .
$$

For pre-normalization on all branches except the skip the corresponding
bound is

$$
 1+L_{\rm norm}\bigl(L_{\rm shared}+2L_E+\tfrac94 M_E G\bigr).
$$

Compute the branch constants on the normalized domain. These are upper
bounds. The sharpness
claim above concerns the weights. In particular, actual network weights,
gains, roundoff and variable state are outside the real-arithmetic result.

A diameter-only replacement can fail for the corrected mixture. Let all
sixteen scalar experts always return one. The diameter is zero. Hold
the eight largest logits at zero and change the remaining eight from
$-\log 2$ to $-\log 4$. The output changes from $3/2$ to $5/4$.
In the sharpness example the sum of the signed derivatives is
$6/16-30/16=-3/2$, so identical constant outputs also change along that ray.
An alternative when the diameter is small is to apply the diameter
argument to the derivative on the first eight terms, whose mass is fixed.
Apply the norm bound to the tail. On each cell the weight term then costs
at most $(D_E/2+2M_E)G$. Take the smaller of the two valid bounds.

For $N>16$ the bound applies locally on any region preserving the top
sixteen IDs, for example one certified by a strict 16th-to-17th gap.
The global constant on the fixed sixteen scores handles swaps at ranks
eight and nine. Changing the set of
sixteen experts can give a jump even when the denominator is continuous.
The [layerwise conditions](ROUTING.md) handle this separately. If scores
are divided by a temperature, include that scale in the router gain.
Approximate selection, clamping and arithmetic errors need explicit
additional bounds.

For an explicit selection failure take seventeen logits, sixteen zero
and the last equal to $x$. Only expert seventeen has a nonzero scalar
output, identically one. For $x<0$ the result is zero. For $x>0$ the
last expert enters and its coefficient is $\exp x/(7+\exp x)$.
The right limit is $1/8$ regardless of how the tie at zero is broken.
No universal Lipschitz bound extends across that boundary. Equal expert
outputs can instead leave a particular switch harmless.

For the mixture bound, an example with outputs already equal to
$\pm M_E$ and common positive slope can violate the stipulated norm
cap. Use $M_E>0$, signs $s_i$ with six positives and ten negatives,
and $0<\delta<M_E$. Set $z_i(x)=s_iGx$ and
$E_i(x)=s_i(M_E-\delta)+L_E x$ on $[-r,r]$ with $L_E r\le\delta$.
All outputs obey the cap. The right derivative of the corrected
mixture at zero is $2L_E+(9/4)(M_E-\delta)G$. Taking $\delta$
to zero gives a sharp uniform bound over this class of neighborhoods.
This argument does not assert simultaneous equality on a prescribed
neighborhood at a saturated norm cap.

## Reproduce the finite checks

Run `python -I -B sharp_weights.py` here. At equal logits the script
sorts tied entries by the direction of travel and checks all 65,536
sign vectors by exact fractions. It also checks the integer remainder
identity for denominators from 1 through 128. Neither finite check is a
proof over real score vectors.
