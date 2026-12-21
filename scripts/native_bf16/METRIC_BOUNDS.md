# Arithmetic bounds from distances between checkpoints

**Result.** A separated set of native BF16 checkpoint responses forces a
minimum total change along a forest of scalar computations. When a group
of $h$ binary arithmetic operations updates one primary scalar from at most
$h$ other inputs, each sensitive to at most one raw activation coordinate,
a neutral update rule converts that length into an arithmetic count.
The inputs may overlap. The operations may cancel, reverse order or be
nonmonotone. Each scalar can be reused arbitrarily often.

The distinction between **length** and **work** matters. The separation
test concerns the weights. The update rule and the number of coordinates
that can affect an input concern the evaluator. Section 4 gives an explicit
deduction when the latter conditions hold only in part.

## 1. Probes and the computation forest

Use the [native BF16 transcript and unit-response assumption](TRANSCRIPT_BOUNDS.md#1-definition-and-hardware-assumptions).
The activation matrix $X$ has $m$ rows of length $k$. The $n$ rows of $W$
are the fixed feature weights. One checkpoint specifies an activation
row $i$, feature $j$ and prefix endpoint $e$. The target is its exact
native FP32 state. We need the native target to preserve the one nonzero
product on a unit input through the remaining zero terms.

Allow arbitrary preprocessing and specialization to $W$. Use a fixed
scalar dataflow graph executed in full on the request being counted.
Require correctness on that request, on the all-zero activation matrix
and on each global unit input $E_u$ with one nonzero activation at
coordinate $u=(i,r)$. Fix any coins and prior state for these comparisons,
with prior state independent of the activations. The probes are inputs
to the mathematical function. They require no additional evaluations
during inference.

For every exposed scalar $v$ with finite numerical values on these probes,
form the vector

$$
z_v(u)=v(E_u)-v(0).
$$

The subtraction is in exact real arithmetic. Numerical zero includes both
signs of zero. Write $H(x,y)$ for the number of coordinates on which two
vectors differ and put

$$
d(x,y)=\min_{\sigma\in\{-1,1\}}H(x,\sigma y).
$$

This is Hamming distance after identifying each vector with its global
negation. The triangle inequality follows by multiplying the two signs
that realize the two shorter comparisons, since simultaneous negation
preserves Hamming distance. The sign in each comparison is common to
all coordinates.

A source is a constant or a function of one raw activation. Its response
has support of size at most one. Group the remaining graph into regions
with one exposed scalar result each. A region can be a single operation.
Cut at every required checkpoint and every result used outside its region.
Use a partition with an acyclic graph of regions. For each region $g$,
choose one earlier scalar input $p(g)$ as its primary input. Keep this
one edge, directed from $p(g)$ to $g$, with length

$$
\ell_g=d(z_g,z_{p(g)}).
$$

Retain the other inputs in the computation. The edge selection is only
for the proof. Since every nonsource has one earlier parent, the chosen
edges form a rooted forest. Root-to-vertex paths have a fixed orientation.
By the triangle inequality the length of any path is at least the distance
between its endpoint responses.

## 2. The length theorem

Let $b$ divide $k$. Assume dense, finite, nonzero weights satisfying
unit response. Select the checkpoints at $e_0,e_0+b,\ldots,k$ for every
row and feature, where $e_0$ is a multiple of $b$ and $3b\le e_0\le k$.
Suppose every two distinct features have different weight **magnitudes**
in at least $3b$ positions among the first $e_0$ coordinates. This is
a sufficient condition that can be checked on the fixed matrix.

**Theorem.** For every choice of the primary edges, with $R=3b/2$,

$$
\sum_g \min(\ell_g,R)\ \ge\ K,\qquad
K=mn(k-e_0+b).
$$

The bound allows branches of the forest to share arbitrarily long initial
paths. It requires no condition on the numerical functions inside a region
beyond the existence of the specified responses.

**Terminal distances.** Call a selected checkpoint a terminal and group
terminals by the same pair $(i,j)$. A group will be called a chain in order
of increasing $e$. Its terminals need not lie along one path in the forest.
By unit response the vector at a terminal equals the feature's first $e$
weights on row $i$ and zero elsewhere. Thus

* Two terminals of one chain have distance exactly the difference of
  their endpoints. In particular the distance is at least $b$ times
  the difference of their ranks in any ordered subset of the chain.
* Different features of one row have distance at least $3b=2R$ even
  at unequal selected endpoints. A magnitude disagreement survives
  either sign. Different activation rows have disjoint supports and
  distance equal to the sum of their endpoints.
* Each terminal is at distance at least $e_0-1\ge R$ from any source.

**Suffixes.** Regard edges as intervals, contracting zero-length edges
and subdividing at cut points as needed. For each terminal take the last
$R$ units of the path from its root. Suffixes belonging to distinct
chains cannot share a segment of positive length. An interior point of
that segment would have path distance strictly less than $R$ to both
terminals, contradicting their separation. Common endpoints cost zero.

Take the union of these suffixes separately for each chain. Every
connected component is a tree with a unique point nearest the original
root. This point is an ancestor of every point in the component. Each
terminal assigned to the component has its entire suffix in it and
hence is at distance at least $R$ from that top point.

### A sharp tree bound

Let such a component have total length $E$ and $L$ assigned terminals.
Order them by increasing checkpoint endpoint and give them local labels
$0,\ldots,L-1$. Their pairwise path distances are at least $b$ times
the absolute difference of their labels. We claim $E\ge Lb$.

For $L=1$, the one suffix has length $R\ge b$. Otherwise, prune unused
branches and represent terminals by zero-length leaf edges so that a
terminal internal to the tree can be visited as a leaf. Start at the
top point and follow the common stem to the first fork. Some consecutive
labels $a,a+1$ belong to different child subtrees there. If there were
no such transition all labels would be in one child subtree.

Use the [doubled-tree traversal in Kesselheim, Lecture 2, Lemma 2.2](https://www.thomas-kesselheim.de/lecturenotes/aau-21/lecturenotes02.pdf#page=2).
Choose the order of children at the fork and within its two designated
subtrees so that a depth-first traversal visits leaf $a$ first and leaf
$a+1$ last. A closed traversal from the top uses every retained edge
twice and costs at most $2E$. The initial and final legs cost at least
$R$ each. Between the first and last terminals it visits both extreme
labels. Total variation of the visited labels is at least $2(L-1)-1$,
since closing that label sequence into a cycle costs just one additional
unit and the cycle crosses the full label range twice. Therefore

$$
2E\ \ge\ 2R+(2L-3)b=2Lb .
$$

The choice of adjacent first and last labels supplies the constant in
this argument. For the tree statement the radius is sharp. With two
terminal branches of length $b/2$ and a common stem of length $R-b/2$,
the two root distances are $R$, the terminal separation is $b$ and
$E=R+b/2$. Equality with $2b$ occurs at $R=3b/2$.

### Summing without double counting

In every original edge, all suffixes run toward its child. A suffix
intersecting its interior continues to that child because each terminal
is an original vertex. Consequently even the union uses at most the last
$\min(\ell_g,R)$ units of that edge. Distinct chains share no positive
length, and within each chain the component lengths count each segment
once. Summing $E\ge Lb$ thus gives at least $b$ times the number
$mn((k-e_0)/b+1)$ of terminals. This proves the theorem, including
the clipping at $R$.

## 3. From length to arithmetic

Let $h_g$ count binary scalar arithmetic operations in region $g$ and
$G=\sum_g h_g$. Include every activation-dependent combination. An
operation combining two activation-dependent arguments with fixed
parameters has two relevant inputs. A wider instruction needs a justified
decomposition. Copies, storage, serialization and arbitrary preprocessing
of the weights contribute zero. A count in binary combinations does not
price a hardware instruction or identify a particular multiplication.

Assume each region has a single result, all its operations feed that
result and every internal node has at most two activation-dependent
inputs. Unary computations can be free for this count. If there are
$h_g$ binary and $u_g$ unary nodes, there are at most $2h_g+u_g$ input
slots and at least $h_g+u_g-1$ internal edges, since every node other
than the result has an outgoing edge. At most $h_g+1$ slots therefore
come from outside the region. Choose a primary slot and call the other
external slots $Q_g$. Thus $|Q_g|\le h_g$. Count repeated uses as
separate slots. Constants can be absorbed into the region function.

The following two conditions suffice for the full arithmetic bound.

1. **Neutral update.** With all slots in $Q_g$ fixed at their all-zero
   activation values, the numerical output change equals the numerical
   primary change up to a single sign $\sigma_g$ for that region. It
   suffices to require this on the primary values from the probes,
   including baseline. The region can be nonlinear and nonmonotone away
   from that restriction.
2. **One-coordinate side inputs.** Each slot in $Q_g$ changes from
   baseline on at most one unit probe. All state observable by the
   region counts when deciding if the slot changed, including any
   distinguishable encoding of zero. A function of one raw activation
   satisfies this condition. The coordinate can occur in other slots
   and in the primary input as well.

Outside the union of the changed-coordinate sets of the side slots, the
region transmits its primary response up to $\sigma_g$. Thus
$\ell_g\le |Q_g|\le h_g$. The length theorem gives

$$
G\ \ge\ mn(k-e_0+b).
$$

For example, a region can add a reduction of fixed weighted activations
to an incoming state, provided the reduction vanishes at baseline and
adding zero preserves that state numerically on the probes. The internal
reduction may reuse inputs, have overlapping subexpressions and use
signed differences. Another region may read the resulting state as its
primary input at no extra cost. Using a previously computed partial sum
as a side input requires checking its support or applying the deduction
below. The region conditions place no upper bound on primary fanout.

## 4. Explicit deductions for general interfaces

For an external slot $v$ let $A_v$ be the set of probes where its full
observable value differs from baseline. Put $U_g=\bigcup_{v\in Q_g}A_v$.
For any choice of one sign $\sigma_g$, let $F_g$ be the coordinates
outside $U_g$ where $z_g(u)\ne \sigma_g z_{p(g)}(u)$. These are exceptions
to the neutral rule on the actual probes. Write $(x)_+=\max(0,x)$ and set

$$
B_g=|F_g|+\sum_{v\in Q_g}(|A_v|-1)_+ .
$$

The distance on each primary edge satisfies

$$
\ell_g\le |U_g|+|F_g|\le h_g+B_g.
$$

If a scalar with support size $s$ occurs in $q$ nonprimary slots across
the graph, its contribution to the sum of slot excesses is
$q(s-1)_+$. Primary uses add no slot excess. This bound permits double
counting affected coordinates in overlapping side inputs. One can use
$|U_g|$ directly for a tighter estimate. A region whose neutral behavior
has not been established can always be charged at most $R$ length by
clipping, even without counting its exceptions.

With $R=3b/2$, the length theorem implies

$$
K\le\sum_g\min(R,h_g+B_g)
\le G+\sum_g\min\{B_g,(R-h_g)_+\}.
$$

Hence one can deduct the last sum from $K$ and take the positive part
to lower-bound $G$. An independently known budget on the total excess
can replace the detailed measurements. For instance, if each side slot
has support size at most $a\ge1$ and there are no neutral exceptions,
then $\ell_g\le a h_g$ and $G\ge\lceil K/a\rceil$.

A large excess can exhaust the arithmetic bound. The terminal distances
alone give no estimate of this excess. In particular, the statement
about arbitrarily chosen inputs applies to a graph that executes in full
and is correct on the required probe domain. Model-specific compilation
can choose the whole graph. Summing over multiple calls requires the
[joint correctness domain or fixed prior state](SHARED_TRANSCRIPTS.md#repeated-requests)
used in the earlier arguments.

## 5. Proof scope

[Metric.lean](Metric.lean) gives an alternative arithmetic check of the
component inequality in `BF16Metric.trunk_count`. Its trunk connects the
extreme terminals. Projecting each terminal and the root onto that path
gives the distances and heights used in the lemma. The slot inequalities
follow from the distances to the two extremes. Equal projection points
bound the corresponding path by the total length outside the trunk.
Distinct projection points give disjoint paths off the trunk. Lengths
may be doubled to use integer units.

The geometric construction, the traversal argument, the passage from
the numerical graph to those hypotheses and the interface deductions
are written proofs. The [prefix checker](prefix_bounds.py) evaluates
a sufficient condition on the weights. It cannot certify the graph of
a remote computation or establish the native instruction assumptions.
