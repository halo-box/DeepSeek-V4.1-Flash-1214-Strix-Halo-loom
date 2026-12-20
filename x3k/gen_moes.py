"""Grouped EXL3 MoE matvecs for small epochs (2 <= t < 64): an expert's trellis is read and decoded once for up to ROWS[-1] member pairs
(gen_moert decodes it once per pair). Technique from Gufo (gufo-org/gufo, MIT, PRs #1985 and #1991: cross-token expert bucketing
with single-slot peeling) as in loom-fun's ds41_dspark_moe_vbucket, and TensorFold's exl3_experts.cu. Pair p = token * S1 + slot;
pruned slots (idx -1) and the shared expert's slot own nothing. The partials keep gen_moert's layout (part [S][J][n], J = 2P or P).

An item is (expert, member count, member pairs); its workgroups run the tile loop for the smallest row count of ROWS that holds it
(one member: gen_moert's loop), so all items are one launch. Its grid has a row per routed slot; the rows past the last item hold
expert -1 and their workgroups return at once.
  x3ms_group(t)(idx [t][KU], items [t * KU][STRIDE] i32, t)
  x3ms_gmv_{gu|dn}_s{S}(t)(xr, items, blob, table, part, t)
  x3mr_rot13_ns_q, x3mr_act_ns_q_s{S}            gen_moert's rotations storing x in the tile loops' order
"""
import gen_exl3 as gx
import gen_gmv3 as g3
from gen_moert import JMAX, _wave_sum32, act, rot13
from gen_moe_x3 import _red4, NBW, H, I, E, KU

S1 = KU + 1
TMAX = 63
ROWS = (1, 2, 4)
STRIDE = ROWS[-1] + 2
NPAIR = 512
RATES = (2, 3, 4, 5)


def group():
    """Lane = pair token * KU + slot. A pair's rank r among the expert's n pairs picks its item: chunks of
    ROWS[-1], then the rest; the chunk's first pair writes the item."""
    top = ROWS[-1]
    return f"""
kernel.def target(@x3_w32) export("x3ms_group") @x3ms_group(%t: index) {{
  %c1 = index.constant 1 : index %cw = index.constant {NPAIR} : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%cw, %c1, %c1) : index
}} launch(%idx_arg: buffer, %items_arg: buffer, %t_arg: index) {{
  %idx, %items = buffer.assume.noalias %idx_arg, %items_arg : buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, {TMAX})] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %cku = index.constant {KU} : index %cs1 = index.constant {S1} : index
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %im1 = scalar.constant -1 : i32 %itop = scalar.constant {top} : i32 %o0 = index.constant 0 : offset
  %lid = kernel.workitem.id<x> : index %lane = index.assume %lid [range(%lid, 0, {NPAIR - 1})] : index
  %n = index.mul %t, %cku : index
  %iv = buffer.view %items[%o0] : buffer -> view<[%n]x{STRIDE}xi32>
  %cb = index.constant {4 * NPAIR} : offset
  %lds = buffer.alloca<workgroup> align(16) %cb : buffer
  %ev = buffer.view %lds[%o0] : buffer -> view<{NPAIR}xi32>
  %mine = index.cmp ult, %lane, %n : index
  %idv = buffer.view %idx[%o0] : buffer -> view<[%n]xi32>
  %e = scf.if %mine -> (i32) {{
    %lb = index.assume %lane [lt(%lane, %n)] : index
    %e_r = view.load %idv[%lb] : view<[%n]xi32> -> i32
    scf.yield %e_r : i32
  }} else {{
    scf.yield %im1 : i32
  }}
  view.store %e, %ev[%lane] : i32, view<{NPAIR}xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %rank, %same = scf.for %j = [%c0 to %n step %c1](%ra = %i0 : i32, %sa = %i0 : i32) -> (i32, i32) {{
    %jb = index.assume %j [range(%j, 0, {NPAIR - 1})] : index
    %o = view.load %ev[%jb] : view<{NPAIR}xi32> -> i32
    %eq = scalar.cmpi eq, %o, %e : i32 %before = index.cmp ult, %j, %lane : index %eqb = scalar.andi %eq, %before : i1
    %a1 = scf.select %eq, %i1, %i0 : i32 %a0 = scf.select %eqb, %i1, %i0 : i32
    %rn = scalar.addi %ra, %a0 : i32 %sn = scalar.addi %sa, %a1 : i32
    scf.yield %rn, %sn : i32, i32
  }}
  %live = scalar.cmpi sge, %e, %i0 : i32
  %rankb = scalar.assume %rank [range(%rank, 0, {NPAIR - 1})] : i32
  %chunk = scalar.remui %rankb, %itop : i32 %first = scalar.cmpi eq, %chunk, %i0 : i32 %lead = scalar.andi %live, %first : i1
  %left = scalar.subi %same, %rankb : i32 %size = scalar.minsi %left, %itop : i32
  %on = scf.select %lead, %i1, %i0 : i32
  %at = kernel.workgroup.scan<addi> %on {{direction = forward, mode = exclusive}} : i32
  %total = kernel.workgroup.reduce<addi> %on : i32
  scf.if %lead {{
    %atb = scalar.assume %at [range(%at, 0, {NPAIR - 1})] : i32 %ati = index.cast %atb : i32 to index
    %row = index.assume %ati [lt(%ati, %n)] : index
    view.store %e, %iv[%row, %c0] : i32, view<[%n]x{STRIDE}xi32>
    view.store %size, %iv[%row, %c1] : i32, view<[%n]x{STRIDE}xi32>
    %sizei = scalar.assume %size [range(%size, 1, {top})] : i32
    %end = scf.for %j = [%lane to %n step %c1](%k = %i0 : i32) -> (i32) {{
      %jb = index.assume %j [range(%j, 0, {NPAIR - 1})] : index
      %o = view.load %ev[%jb] : view<{NPAIR}xi32> -> i32
      %eq = scalar.cmpi eq, %o, %e : i32 %room = scalar.cmpi slt, %k, %sizei : i32 %take = scalar.andi %eq, %room : i1
      scf.if %take {{
        %kb = scalar.assume %k [range(%k, 0, {top - 1})] : i32 %ki = index.cast %kb : i32 to index %kc = index.add %ki, %c2 : index
        %tok = index.div %jb, %cku : index %slot = index.rem %jb, %cku : index %pair = index.madd %tok, %cs1, %slot : index
        %p32 = index.cast %pair : index to i32
        view.store %p32, %iv[%row, %kc] : i32, view<[%n]x{STRIDE}xi32>
      }}
      %inc = scf.select %take, %i1, %i0 : i32 %kn = scalar.addi %k, %inc : i32
      scf.yield %kn : i32
    }}
    %ctop = index.constant {top} : index %endb = scalar.assume %end [range(%end, 0, {top})] : i32 %endi = index.cast %endb : i32 to index
    scf.for %k = [%endi to %ctop step %c1] {{
      %kb = index.assume %k [range(%k, 0, {top - 1})] : index %kc = index.add %kb, %c2 : index
      view.store %im1, %iv[%row, %kc] : i32, view<[%n]x{STRIDE}xi32>
    }}
  }}
  %lane32 = index.cast %lane : index to i32 %past = scalar.cmpi sge, %lane32, %total : i32 %unused = scalar.andi %past, %mine : i1
  scf.if %unused {{
    %row = index.assume %lane [lt(%lane, %n)] : index
    view.store %im1, %iv[%row, %c0] : i32, view<[%n]x{STRIDE}xi32>
  }}
  kernel.return
}}
"""


def _rows(stage, splits, m, rates, member=None, store=None, j=JMAX, quads=True):
    """The tile loops of an item on m rows, a region of gmv. member(q), store(q): other sources of row q (%jrow, %pl) and places of its two
    columns (%y0, %y1) than the item's pairs and the split partials (gen_moeq.small)."""
    n, k = (I, H) if stage == "gu" else (H, I)
    tk, tn = k // 16, n // 16
    gu = stage == "gu"
    # unrolled, the read-ahead passes its values on without copies, which also waited for the loads just issued: 7% faster
    loops = [(r, g3._loop(r, tk, tn, j, m, "      ", f16x=True, quads=quads).replace("pipeline(%c2)", "pipeline(%c2) unroll(%c2)")) for r in rates]
    tys = ", ".join(["vector<4xf32>"] * (2 * m))

    def names(r):
        return [x for q in range(m) for x in (f"%af{q}_{r}", f"%sf{q}_{r}")]

    def chain(i, ind):
        r, body = loops[i]
        if i == len(loops) - 1:
            return body, names(r)
        res = [f"%R{i}_{q}" for q in range(2 * m)]
        inner, inn = chain(i + 1, ind + "  ")
        return (f"{ind}%is{r} = scalar.cmpi eq, %k2v, %ir{r} : i32\n"
                f"{ind}{', '.join(res)} = scf.if %is{r} -> ({tys}) {{\n{body}{ind}  scf.yield {', '.join(names(r))} : {tys}\n"
                f"{ind}}} else {{\n{inner}{ind}  scf.yield {', '.join(inn)} : {tys}\n{ind}}}\n"), res

    ch, outs = chain(0, "    ")
    job = "%pb{q}x = index.mul %pb{q}, %c2 : index %jr{q} = index.add %pb{q}x, %wsel : index" if gu else "%jr{q} = index.add %pb{q}, %c0 : index"
    mem = "".join(member(q) for q in range(m)) if member else "".join(f"""    %cm{q} = index.constant {q + 2} : index %p32_{q} = view.load %iv[%item, %cm{q}] : view<[%n]x{STRIDE}xi32> -> i32
    %pl{q} = scalar.cmpi sge, %p32_{q}, %i0 : i32 %pq{q} = scalar.maxsi %p32_{q}, %i0 : i32 %pi{q} = index.cast %pq{q} : i32 to index
    %pb{q} = index.assume %pi{q} [range(%pi{q}, 0, {TMAX * S1 - 1}), lt(%pi{q}, %P)] : index
    {job.format(q=q)}
    %jrow{q} = index.assume %jr{q} [range(%jr{q}, 0, {2 * TMAX * S1 - 1}), lt(%jr{q}, %J)] : index
    %xo{q} = index.scale %jrow{q}, %rowbytes : index, offset -> offset
""" for q in range(m))
    sx_ty = ", ".join(["f32"] * m)
    sx = "".join(f"""      %sxh{q} = vector.load %xv[%jrow{q}, %sk, %c0] : view<{j}x{tk}x16xf16> -> vector<16xf16>
      %sxf{q} = vector.extf %sxh{q} : vector<16xf16> to vector<16xf32>
      %sxs{q} = vector.reduce<addf> %sxf{q}, %zf1 : vector<16xf32>, f32
      %sna{q} = scalar.addf %sa{q}, %sxs{q} : f32
""" for q in range(m))
    def pairs(q):
        return "".join(f"      view.store %y{c}_{q}, %pv[%ks, %jrow{q}, %pc{c}] : f32, view<{splits}x[%J]x{n}xf32>\n" for c in range(2))
    fin = ""
    for q in range(m):
        A = outs[2 * q]
        fin += f"""    %A{q} = vector.addf {A}, %z4 : vector<4xf32>
    %Ac0a{q} = vector.extract %A{q}[%c0] : vector<4xf32> -> f32 %Ac0b{q} = vector.extract %A{q}[%c1] : vector<4xf32> -> f32
    %Ac1a{q} = vector.extract %A{q}[%c2] : vector<4xf32> -> f32 %Ac1b{q} = vector.extract %A{q}[%c3] : vector<4xf32> -> f32
    %c0s{q} = scalar.addf %Ac0a{q}, %Ac0b{q} : f32 %c1s{q} = scalar.addf %Ac1a{q}, %Ac1b{q} : f32
{_red4(f"%c0s{q}", f"r0s{q}")}{_red4(f"%c1s{q}", f"r1s{q}")}    %corr{q} = scalar.mulf %sxw{q}, %f1534 : f32
    %d0_{q} = scalar.subf %r0s{q}, %corr{q} : f32 %d1_{q} = scalar.subf %r1s{q}, %corr{q} : f32
    %y0_{q} = scalar.mulf %d0_{q}, %fkinv : f32 %y1_{q} = scalar.mulf %d1_{q}, %fkinv : f32
    %st{q} = scalar.andi %w0l, %pl{q} : i1
    scf.if %st{q} {{
{store(q) if store else pairs(q)}    }}
"""
    return f"""{mem}    %sxk0 = index.add %kt0, %lane : index
    {", ".join(f"%sxacc{q}" for q in range(m))} = scf.for %sk_r = [%sxk0 to %kt1 step %c32]({", ".join(f"%sa{q} = %zf1" for q in range(m))} : {sx_ty}) -> ({sx_ty}) {{
      %sk = index.assume %sk_r [range(%sk_r, 0, {tk - 1})] : index
{sx}      scf.yield {", ".join(f"%sna{q}" for q in range(m))} : {sx_ty}
    }}
{"".join(_wave_sum32(f"%sxacc{q}", f"sxw{q}") for q in range(m))}{ch}
{fin}"""


def gmv(stage, splits, rates=RATES):
    """One item per (y), 128-column block per (x), K split per (z): gen_moert's tile loop for the item's row count."""
    n, k = (I, H) if stage == "gu" else (H, I)
    tk, tn = k // 16, n // 16
    per = (tk + splits - 1) // splits
    gu = stage == "gu"
    body = _rows(stage, splits, ROWS[-1], rates)
    for m in reversed(ROWS[:-1]):
        body = (f"    %fits{m}c = scalar.constant {m} : i32 %fits{m} = scalar.cmpi sle, %size, %fits{m}c : i32\n"
                f"    scf.if %fits{m} {{\n{_rows(stage, splits, m, rates)}    }} else {{\n{body}    }}\n")
    return gx.to_w64(f"""
kernel.def target(@x3_w32) export("x3ms_gmv_{stage}_s{splits}") @x3ms_gmv_{stage}_s{splits}(%t: index) {{
  %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c256 = index.constant 256 : index
  %cn = index.constant {n // 128} : index %cs = index.constant {splits} : index %cj = index.constant {2 * KU if gu else KU} : index %jn = index.mul %t, %cj : index
  kernel.launch.config workgroups(%cn, %jn, %cs) workgroup_size(%c256, %c1, %c1) : index
}} launch(%xr_arg: buffer, %items_arg: buffer, %blob_arg: buffer, %table_arg: buffer, %part_arg: buffer, %t_arg: index) {{
  %xr, %items, %blob, %table, %part = buffer.assume.noalias %xr_arg, %items_arg, %blob_arg, %table_arg, %part_arg : buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, {TMAX})] : index
{gx.CONSTS}  %cs1 = index.constant {S1} : index
  %P = index.mul %t, %cs1 : index %J = index.mul %P, {"%c2" if gu else "%c1"} : index
  %iffff = scalar.constant 65535 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  {g3._shift_consts()}
  {" ".join(f"%ik{4 * r} = scalar.constant {4 * r} : i32 %if{r} = scalar.constant {r // 2 - 16 + 128 * r} : i32 %ir{r} = scalar.constant {r} : i32" for r in rates)}
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32>
  %z4 = vector.splatf 0.0 : vector<4xf32>
  %f1534 = scalar.constant 1534.0 : f32 %fkinv = scalar.constant {gx.KINV!r} : f32 %zf1 = scalar.constant 0.0 : f32
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %gy = kernel.workgroup.id<y> : index
  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
  %it_r = index.div %gy, {"%c2" if gu else "%c1"} : index %wsel = index.rem %gy, {"%c2" if gu else "%c1"} : index
  %cku = index.constant {KU} : index %n = index.mul %t, %cku : index
  %item = index.assume %it_r [lt(%it_r, %n)] : index
  %iv = buffer.view %items[%o0] : buffer -> view<[%n]x{STRIDE}xi32>
  %e32 = view.load %iv[%item, %c0] : view<[%n]x{STRIDE}xi32> -> i32 %keep = scalar.cmpi sge, %e32, %i0 : i32
  scf.if %keep {{
    %e32c = scalar.maxsi %e32, %i0 : i32 %eid_r = index.cast %e32c : i32 to index %eid = index.assume %eid_r [range(%eid_r, 0, {E - 1})] : index
    %size = view.load %iv[%item, %c1] : view<[%n]x{STRIDE}xi32> -> i32
{"    %col_off = index.mul %wsel, %c2 : index" if gu else "    %col_off = index.constant 4 : index"}
    %col_k2 = index.add %col_off, %c1 : index
    %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
    %of32 = view.load %tbv[%eid, %col_off] : view<{E + 1}x8xi32> -> i32 %k2v = view.load %tbv[%eid, %col_k2] : view<{E + 1}x8xi32> -> i32
    %of32b = scalar.assume %of32 [range(%of32, 0, {NBW - 1})] : i32 %ofs = index.cast %of32b : i32 to index
    %c4b = index.constant 4 : offset %ofso = index.scale %ofs, %c4b : index, offset -> offset
    %li = index.cast %lane : index to i32
    %nbw = index.constant {NBW} : index
    %wbuf = buffer.assume.noalias %blob : buffer %c4o = index.constant 4 : offset %i65536 = scalar.constant 65536 : i32
    %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
    %rq = index.mul %l4, %c4 : index
    %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
    %nt = index.madd %nb, %c8, %wave : index
    %ctn = index.constant {tn} : index %ctk = index.constant {tk} : index %cper = index.constant {per} : index
    %rowbytes = index.constant {2 * k} : offset %xv = buffer.view %xr[%o0] : buffer -> view<{JMAX}x{tk}x16xf16>
    %kt0 = index.mul %ks, %cper : index
    %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
    %w0l = index.cmp eq, %l4, %c0 : index
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[%J]x{n}xf32>
    %cb = index.mul %nb, %c128 : index
    %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
{body}  }}
  kernel.return
}}
""")


def library(s1=4, s2=2):
    """The small-epoch routed MoE but for gen_moert's x3mr_out_ns_s{S2}; needs gen_exl3.target64()."""
    return (rot13(shared=False, quads=True) + act(s1, shared=False, quads=True)
            + g3.hash_fn() + group() + gmv("gu", s1) + gmv("dn", s2))
