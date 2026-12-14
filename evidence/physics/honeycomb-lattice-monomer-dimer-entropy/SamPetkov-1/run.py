"""An exact rational enclosure for the honeycomb monomer-dimer free energy."""
from fractions import Fraction as F
from math import lcm
from functools import lru_cache
import json

# Even matching moments mu_(2j) from Abert, Csikvari and Hubai,
# arXiv:1405.6740, printed p. 15, immediately above Table 1.
MOMENTS = [
    1, 3, 15, 87,
    543, 3543, 23817, 163551,
    1141119, 8060343, 57494385, 413383875,
    2991896721, 21774730539, 159227948055, 1169137211487,
    8615182401087, 63683991513351, 472072258519041, 3508080146139867,
    26127841824131313, 194991952493587371, 1457901080870060919, 10918612274039599755,
    81898043907874542705,
]



def moments(N):
    """Count length-2k returns in the honeycomb path tree, 0 <= k <= N."""
    assert N >= 2
    K = min(9,N-1)
    sites = [(x,y,c-x-y) for x in range(-N,N+1) for y in range(-N,N+1) for c in (0,1)
             if abs(x)+abs(y)+abs(c-x-y)<=N]
    sites.sort(key=lambda t:sum(map(abs,t)))
    index = {v:i for i,v in enumerate(sites)}
    large = len(sites)
    transform = []
    for i in [1,2]:
        A = []
        for v in sites:
            s = [-x for x in v]
            s[i] += 1
            s[0],s[i] = s[i],s[0]
            A.append(index.get(tuple(s),large))
        transform.append(A)
    refl = [index[(x,z,y)] for x,y,z in sites]
    e0,e1,e2 = index[(1,0,0)],index[(0,1,0)],index[(0,0,1)]
    graph = []
    for x,y,z in sites:
        t = 1-2*(x+y+z)
        graph.append([index[w] for w in ((x+t,y,z),(x,y+t,z),(x,y,z+t)) if w in index])
    # Store the most recent K vertices separately; older walls only matter
    # when reachable in the remaining budget without crossing that suffix.
    states = [(e0,)]
    lookup = {states[0]:0}
    moves,dist = [],[]
    # Growing the list during traversal visits each distinct suffix once.
    for wall in states:
        # D[v] is the distance to v with no suffix site in the interior.
        D = [N+1]*large
        blocked = set(wall)
        queue = [0]
        D[0] = 0
        for v in queue:
            if D[v] >= N: break
            for z in graph[v]:
                if D[z] == N+1:
                    D[z] = D[v]+1
                    if z not in blocked:
                        queue.append(z)
        dist.append(D+[N+1])
        edges = []
        for i,E in enumerate((e1,e2)):
            if E in wall: continue
            tr = transform[i]
            w = (e0,)+tuple(tr[v] for v in wall)
            ref = tuple(refl[v] for v in w)
            flip = ref < w
            if flip: w = ref
            # Canonicalize the nearest K sites, applying the same mirror to all older walls.
            target = w[:K]
            if target not in lookup:
                lookup[target] = len(states)
                states.append(target)
            edges.append((E,lookup[target],i+2*flip,w[K] if len(w)>K else large))
        moves.append(edges)
    trs = transform+[[refl[z] if z<large else large for z in a] for a in transform]
    # Mark duplicate histories for a given short horizon.
    alias = []
    for d in range(N):
        seen = {}
        alias.append([seen.setdefault(tuple(sorted(v for v in w if D[v]<=d)),i)
                      for i,(w,D) in enumerate(zip(states,dist))])

    def inv(S,d):
        a = [1]
        for j in range(1,d+1):
            a.append(sum(s*x for s,x in zip(S,a[::-1])))
        return tuple(a)

    # The series depends only on the two child series, counted with multiplicity.
    @lru_cache(maxsize=175000)
    def code(d,a,b):
        if not b: return (1,)+(0,)*d
        if not a: return inv(b,d)
        return inv([u+v for u,v in zip(a,b)],d)

    @lru_cache(maxsize=500000)
    def rec(d,s,wall):
        a = b = ()
        for E,t,which,drop in moves[s]:
            if E in wall: continue
            if d == 1: a,b = b,(1,); continue
            m = d-1
            tr = trs[which]
            D = dist[t]
            w = [z for x in wall if D[z:=tr[x]]<=m]
            # A site that just left the suffix is now an ordinary wall site.
            if D[drop]<=m: w.append(drop)
            w.sort()
            a,b = b,rec(m,alias[m][t],tuple(w))
        return code(d,a,b) if a<=b else code(d,b,a)

    ans = inv([3*x for x in rec(N-1,0,())],N)
    code.cache_clear()
    rec.cache_clear()
    return ans

def polynomial_bound(weighted):
    """Integer P orthogonal to lower degrees and the numerator of z B(z)/P(z)."""
    d = len(weighted) // 2
    assert len(weighted) == 2*d
    rows = [[F(x) for x in weighted[i:i+d+1]] for i in range(d)]
    for i, row in enumerate(rows):
        pivot = row[i]
        assert pivot > 0
        row[:] = [x/pivot for x in row]
        for j in range(d):
            if j != i:
                r = rows[j]
                q = r[i]
                rows[j] = [x-q*y for x,y in zip(r,row)]
    a = [-r[-1] for r in rows] + [F(1)]
    scale = lcm(*(x.denominator for x in a))
    p = [(scale*x).numerator for x in a]
    # The certificate needs these exact identities only.
    assert p[d] > 0
    for i in range(d):
        assert sum(x*y for x,y in zip(p,weighted[i:])) == 0
    b = [0] + [sum(p[j]*weighted[j-i] for j in range(i,d+1))
               for i in range(1,d+1)]
    return list(zip(p,b))


def ratio(coeffs, i, n):
    """Compute z B(z)/P(z) at z=-n/i by homogeneous Horner evaluation."""
    den, num = coeffs[0]
    power = 1
    for a,b in coeffs[1:]:
        power *= -n
        den = den*i + power*a
        num = num*i + power*b
    assert den != 0
    return (num,den) if den > 0 else (-num,-den)


def enclosure(moments):
    if not __debug__:
        raise RuntimeError("Enable assertions for the certificate.")
    assert moments[0] == 1
    left = polynomial_bound(moments[1:])
    right = polynomial_bound([8*x-y for x,y in zip(moments,moments[1:])])
    n, scale = 2**18, 10**23
    low, high = 0, 0
    for i in range(n+1):
        a,b = ratio(left,i,n)
        c,d = ratio(right,i,n)
        # Lower bound for E[Y/(1+tY)], upper via the weight 8-Y.
        lo = (scale*a)//b
        hi = -((-scale*(8*d-c)*n)//((n+8*i)*d))
        assert lo <= hi
        weight = 1 if i in (0,n) else (4 if i%2 else 2)
        low += weight*lo
        high += weight*hi
    # Composite Simpson applied to the true integrand. The extra 1/2
    # converts log(1+Y) to free energy per site.
    err = F(24*8**5,360*n**4)
    return F(low,6*n*scale)-err, F(high,6*n*scale)+err


if __name__ == "__main__":
    m = moments(36)
    assert list(m[:25]) == MOMENTS
    lo, hi = enclosure(m)
    print(json.dumps({"interval": [str(lo), str(hi)]}))
