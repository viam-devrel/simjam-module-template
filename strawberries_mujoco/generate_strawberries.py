#!/usr/bin/env python3
"""Generate distinct strawberry meshes as binary STL, in meters, for MuJoCo."""
import argparse
import csv
import math
import random
import struct
from collections import Counter
from pathlib import Path


def sub(a, b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def strawberry(rng, segments=16, rings=12):
    # Nominal bounding box, meters. Tip points down along Z.
    width = rng.uniform(.025, .045)
    depth = width * rng.uniform(.85, 1.0)
    height = width * rng.uniform(1.05, 1.35)
    taper = rng.uniform(.65, 1.2)
    exponent = rng.uniform(.48, .72)
    asym = rng.uniform(.008, .035)
    phase = rng.uniform(0, 2*math.pi)
    bend = rng.uniform(-.045, .045)
    v = [(0., 0., 0.)]
    for i in range(1, rings):
        t = i/rings
        r = math.sin(math.pi*t)**exponent * (.35+taper*t)
        for j in range(segments):
            a = 2*math.pi*j/segments
            rr = r*(1+asym*math.cos(3*a+phase+.5*t))
            v.append((rr*math.cos(a)+bend*math.sin(math.pi*t), rr*math.sin(a), t))
    top = len(v)
    v.append((0., 0., 1.))
    # Normalize each axis to the desired bounding box, centered at origin.
    lo = [min(p[k] for p in v) for k in range(3)]
    hi = [max(p[k] for p in v) for k in range(3)]
    dims = (width, depth, height)
    v = [tuple((p[k]-(lo[k]+hi[k])/2)*dims[k]/(hi[k]-lo[k]) for k in range(3)) for p in v]
    f = []
    for j in range(segments):
        k = (j+1)%segments
        f.append((0,1+k,1+j))
    for i in range(rings-2):
        a = 1+i*segments
        b = a+segments
        for j in range(segments):
            k = (j+1)%segments
            f.extend([(a+j,a+k,b+k),(a+j,b+k,b+j)])
    last = 1+(rings-2)*segments
    for j in range(segments):
        f.append((last+j,last+(j+1)%segments,top))
    return v, f, dims


def validate(v, f):
    edges = Counter()
    directed = Counter()
    volume = 0.0
    for a,b,c in f:
        for u,w in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted((u,w)))] += 1
            directed[(u,w)] += 1
        n = cross(sub(v[b],v[a]),sub(v[c],v[a]))
        assert dot(n,n)>0, 'degenerate triangle'
        volume += dot(v[a],cross(v[b],v[c]))/6
    assert all(n==2 for n in edges.values()), 'nonmanifold mesh'
    assert all(n==1 and directed[(w,u)]==1 for (u,w),n in directed.items()), 'inconsistent winding'
    assert volume>0, 'nonpositive signed volume'
    return volume


def write_stl(path, v, f):
    with path.open('wb') as out:
        out.write(b'Strawberry mesh; coordinates in meters'.ljust(80,b'\0'))
        out.write(struct.pack('<I',len(f)))
        for a,b,c in f:
            p,q,r = v[a],v[b],v[c]
            n = cross(sub(q,p),sub(r,p))
            norm = math.sqrt(dot(n,n))
            n = tuple(x/norm for x in n)
            out.write(struct.pack('<12fH',*n,*p,*q,*r,0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--segments', type=int, default=16)
    parser.add_argument('--rings', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path('strawberries'))
    args = parser.parse_args()
    if args.count<1 or args.segments<3 or args.rings<3:
        parser.error('count >= 1, segments >= 3, rings >= 3 required')
    args.out.mkdir(parents=True,exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    assets = ['<mujocoinclude>', '  <asset>']
    for i in range(args.count):
        name = f'berry_{i:02d}'
        v,f,dims = strawberry(rng,args.segments,args.rings)
        volume = validate(v,f)
        path = args.out / (name+'.stl')
        write_stl(path,v,f)
        assert path.stat().st_size==84+50*len(f)
        rows.append([name+'.stl',*(round(d*1000,3) for d in dims),len(v),len(f),round(volume*1e6,4)])
        assets.append(f'    <mesh name="{name}" file="{name}.stl"/>')
    assets.extend(['  </asset>','</mujocoinclude>'])
    (args.out/'berry_assets.xml').write_text('\n'.join(assets)+'\n')
    with (args.out/'manifest.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['file','width_mm','depth_mm','height_mm','vertices','triangles','volume_cm3'])
        writer.writerows(rows)
    print(f'Generated {args.count} validated binary STL meshes in {args.out}')


if __name__=='__main__':
    main()
