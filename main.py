"""Exact minimum set cover for a batch of instances, least CPU time.

Decision search: dedupe and drop dominated subsets, relabel elements by
degree/conflict size, water-filling fractional-packing dual bound with
chunk tables, randomized greedy upper bound, rarest-element branching
with dominated-candidate pruning, dynamic packing bound per node, and
failed-state memoisation. Deterministic output.
"""
import os
import random
import sys

sys.setrecursionlimit(10000)

def solve_small(U,sets):
    if U==0: return 0,0
    full=(1<<U)-1
    sets=list({m for m in sets if m})
    sets.sort(key=lambda m:-m.bit_count())
    keep=[]
    for m in sets:
        for k in keep:
            if m|k==k: break
        else: keep.append(m)
    sets=keep
    cov=0
    for m in sets: cov|=m
    if cov!=full: return -1,0
    deg=[0]*U
    for m in sets:
        mm=m
        while mm:
            lsb=mm&-mm; deg[lsb.bit_length()-1]+=1; mm^=lsb
    conf0=[0]*U
    for m in sets:
        mm=m
        while mm:
            lsb=mm&-mm; conf0[lsb.bit_length()-1]|=m; mm^=lsb
    order=sorted(range(U),key=lambda e:deg[e]*conf0[e].bit_count())
    pos=[0]*U
    for i,e in enumerate(order): pos[e]=i
    nsets=[]
    for m in sets:
        nm=0; mm=m
        while mm:
            lsb=mm&-mm; nm|=1<<pos[lsb.bit_length()-1]; mm^=lsb
        nsets.append(nm)
    sets=nsets
    conf=[0]*U; by_elem=[[] for _ in range(U)]
    for m in sets:
        mm=m
        while mm:
            lsb=mm&-mm; e=lsb.bit_length()-1; conf[e]|=m; by_elem[e].append(m); mm^=lsb
    unc=full; ub=0
    while unc:
        b=max(sets,key=lambda m:(m&unc).bit_count()); ub+=1; unc&=~b
    maxsz=sets[0].bit_count(); failed={}
    def dfs(unc,k,conf=conf,by_elem=by_elem,maxsz=maxsz,failed=failed):
        if not unc: return True
        if k==0: return False
        if failed.get(unc,-1)>=k: return False
        if unc.bit_count()>k*maxsz:
            failed[unc]=k; return False
        rem=unc; pack=0
        while rem:
            pack+=1
            if pack>k:
                failed[unc]=k; return False
            rem&=~conf[(rem&-rem).bit_length()-1]
        e=(unc&-unc).bit_length()-1
        rest=unc^(1<<e)
        if rest:
            f=(rest&-rest).bit_length()-1
            if len(by_elem[f])*(conf[f]&unc).bit_count() < len(by_elem[e])*(conf[e]&unc).bit_count():
                e=f
        gains=[]
        for m in by_elem[e]:
            g=m&unc
            for h in gains:
                if g|h==h: break
            else: gains.append(g)
        gains.sort(key=int.bit_count,reverse=True)
        for g in gains:
            if dfs(unc&~g,k-1): return True
        failed[unc]=k; return False
    best=ub
    for k in range(ub-1,-1,-1):
        if dfs(full,k): best=k
        else: break
    return best,0


def solve(U,sets):
    if U<=26: return solve_small(U,sets)
    full=(1<<U)-1
    sets=list({m for m in sets if m})
    sets.sort(key=lambda m:-m.bit_count())
    keep=[]
    for m in sets:
        for k in keep:
            if m|k==k: break
        else: keep.append(m)
    sets=keep
    cov=0
    for m in sets: cov|=m
    if cov!=full: return -1,0
    deg=[0]*U
    for m in sets:
        mm=m
        while mm:
            lsb=mm&-mm; deg[lsb.bit_length()-1]+=1; mm^=lsb
    conf0=[0]*U
    for m in sets:
        mm=m
        while mm:
            lsb=mm&-mm; conf0[lsb.bit_length()-1]|=m; mm^=lsb
    order=sorted(range(U),key=lambda e:deg[e]*conf0[e].bit_count())
    pos=[0]*U
    for i,e in enumerate(order): pos[e]=i
    nsets=[]
    for m in sets:
        nm=0; mm=m
        while mm:
            lsb=mm&-mm; nm|=1<<pos[lsb.bit_length()-1]; mm^=lsb
        nsets.append(nm)
    sets=nsets
    # water-filling dual, rate=1/deg (deg in relabeled space = order degree)
    rate=[1.0/max(1,deg[e]) for e in order]
    conf=[0]*U; by_elem=[[] for _ in range(U)]; byset=[[] for _ in range(U)]
    for i,m in enumerate(sets):
        mm=m
        while mm:
            lsb=mm&-mm; e=lsb.bit_length()-1; conf[e]|=m; by_elem[e].append(m); byset[e].append(i); mm^=lsb
    price=[0.0]*U; active=full; loads=[0.0]*len(sets); rsum=[]
    for m in sets:
        sm=0.0; mm=m
        while mm:
            lsb=mm&-mm; sm+=rate[lsb.bit_length()-1]; mm^=lsb
        rsum.append(sm)
    while active:
        dt=None; tight=-1
        for i in range(len(sets)):
            if rsum[i]>1e-15:
                t=max(0.0,1.0-loads[i])/rsum[i]
                if dt is None or t<dt: dt=t; tight=i
        mm=active
        while mm:
            lsb=mm&-mm; e=lsb.bit_length()-1; price[e]+=dt*rate[e]; mm^=lsb
        loads=[l+dt*r for l,r in zip(loads,rsum)]
        freeze=sets[tight]&active
        if not freeze:
            rsum[tight]=0.0; continue
        mm=freeze
        while mm:
            lsb=mm&-mm; e=lsb.bit_length()-1
            for i in byset[e]: rsum[i]-=rate[e]
            mm^=lsb
        active&=~freeze
    w=[int(p*1024) for p in price]
    tables=[]
    for c in range(4):
        tab=[0]
        for wi in w[c*10:(c+1)*10]:
            tab+=[x+wi for x in tab]
        tab+=[tab[-1]]*(1024-len(tab))
        tables.append(tab)
    t0,t1,t2,t3=tables
    maxsz0=sets[0].bit_count()
    wsum0=t0[full&1023]+t1[(full>>10)&1023]+t2[(full>>20)&1023]+t3[full>>30]
    lb0=max((wsum0+1023)//1024,(U+maxsz0-1)//maxsz0)
    rng=random.Random(987654321)
    ub=10**9
    for _ in range(12):
        unc=full; n=0
        while unc:
            best=0; bs=-1.0
            for m in sets:
                g=(m&unc).bit_count()
                if g:
                    sc=g*(0.85+0.3*rng.random())
                    if sc>bs: bs=sc; best=m
            unc&=~best; n+=1
            if n>=ub: break
        if n<ub: ub=n
        if ub<=lb0: break
    maxsz=sets[0].bit_count()
    nodes=0; failed={}
    def dfs(unc,k,conf=conf,by_elem=by_elem,t0=t0,t1=t1,t2=t2,t3=t3,maxsz=maxsz,failed=failed):
        if not unc: return True
        if k==0: return False
        if failed.get(unc,-1)>=k: return False
        if unc.bit_count()>k*maxsz or t0[unc&1023]+t1[(unc>>10)&1023]+t2[(unc>>20)&1023]+t3[unc>>30]>k*1024:
            if failed.get(unc,-1)<k: failed[unc]=k
            return False
        rem=unc; pack=0; confu=0
        while rem:
            pack+=1
            if pack>k:
                if failed.get(unc,-1)<k: failed[unc]=k
                return False
            c=conf[(rem&-rem).bit_length()-1]; confu|=c; rem&=~c
        resid=unc&~confu
        if resid and pack*1024+t0[resid&1023]+t1[(resid>>10)&1023]+t2[(resid>>20)&1023]+t3[resid>>30]>k*1024:
            if failed.get(unc,-1)<k: failed[unc]=k
            return False
        e=(unc&-unc).bit_length()-1
        rest=unc^(1<<e)
        if rest:
            f=(rest&-rest).bit_length()-1
            if len(by_elem[f])*(conf[f]&unc).bit_count() < len(by_elem[e])*(conf[e]&unc).bit_count():
                e=f
        gains=[]
        for m in by_elem[e]:
            g=m&unc
            for h in gains:
                if g|h==h: break
            else: gains.append(g)
        gains.sort(key=int.bit_count,reverse=True)
        k1=k-1
        for g in gains:
            child=unc&~g
            if not child: return True
            if k1==0: continue
            if child.bit_count()>k1*maxsz or t0[child&1023]+t1[(child>>10)&1023]+t2[(child>>20)&1023]+t3[child>>30]>k1*1024:
                continue
            if dfs(child,k1): return True
        if failed.get(unc,-1)<k: failed[unc]=k
        return False
    wsum=t0[full&1023]+t1[(full>>10)&1023]+t2[(full>>20)&1023]+t3[full>>30]
    lb=max((wsum+1023)//1024,(U+maxsz-1)//maxsz)
    rem=full; pack=0
    while rem:
        pack+=1; rem&=~conf[(rem&-rem).bit_length()-1]
    if pack>lb: lb=pack
    best=ub
    for k in range(lb,ub):
        if dfs(full,k):
            best=k; break
    return best,nodes


def solve_batch(data):
    if not data:
        return []
    i = 1
    out = []
    for _ in range(data[0]):
        U, M = data[i], data[i + 1]
        i += 2
        sets = []
        for _ in range(M):
            k = data[i]
            i += 1
            m = 0
            for e in data[i:i + k]:
                m |= 1 << e
            i += k
            sets.append(m)
        out.append(str(solve(U, sets)[0]))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                data = list(map(int, f.read().split()))
            out = solve_batch(data)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
                f.write("\n".join(out) + ("\n" if out else ""))
    else:
        data = list(map(int, sys.stdin.buffer.read().split()))
        out = solve_batch(data)
        if out:
            sys.stdout.write("\n".join(out) + "\n")


main()
