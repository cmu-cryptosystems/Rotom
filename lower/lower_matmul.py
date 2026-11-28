from ir.dim import DimType
from ir.he import HEOp, HETerm
from ir.kernel import KernelOp
from ir.layout import Layout
from lower.layout_cts import LayoutCiphertexts, create_layout_without_dims
from lower.lower_util import bsgs, find_sum_dim, rotate_and_sum
from util.layout_util import (
    convert_layout_to_mask,
    get_cts_by_dim,
    get_dim_indices,
    get_segment,
)
from util.util import prod


def lower_matmul(env, kernel):
    a_cts = env[kernel.cs[0]]
    b_cts = env[kernel.cs[1]]
    assert a_cts.keys() == b_cts.keys()

    # create cs pointers
    a_cs = [HETerm(HEOp.CS, [ct], ct.secret) for ct in a_cts.values()]
    b_cs = [HETerm(HEOp.CS, [ct], ct.secret) for ct in b_cts.values()]

    # calculate the multiplications between ct
    cts = {}
    for i, (a, b) in enumerate(zip(a_cs, b_cs)):
        mul_term = a * b
        cts[i] = mul_term

    # Create initial layout_cts with input layout
    layout_cts = LayoutCiphertexts(layout=kernel.cs[0].layout, cts=cts)

    # find summing dimension
    sum_dim = max(
        dim.dim for dim in kernel.cs[0].layout.get_dims() if dim.dim is not None
    )
    ct_sum_dims, slot_sum_dims = find_sum_dim(kernel.cs[0].layout, sum_dim)

    # sum together ciphertexts
    for ct_sum_dim in ct_sum_dims:
        ct_groups = get_cts_by_dim(layout_cts, ct_sum_dim)

        # sum within group
        sum_cts = {}
        for i, group in enumerate(ct_groups):
            base = group[0]
            for j in range(1, len(group)):
                base = base + group[j]
            sum_cts[i] = base

        # Create new layout without the summed dimension
        new_layout = create_layout_without_dims(layout_cts.layout, [ct_sum_dim])
        layout_cts = LayoutCiphertexts(layout=new_layout, cts=sum_cts)

    # sum together slot dimensions per ciphertext
    for slot_sum_dim in slot_sum_dims:
        segment = get_segment(slot_sum_dim, layout_cts.layout.slot_dims)
        extent = segment[1]
        mul_offset = segment[2]
        summed_cts = {}
        for index, term in layout_cts.cts.items():
            summed_cts[index] = rotate_and_sum(term, extent, mul_offset)

        # Create new layout without the summed dimension
        new_layout = create_layout_without_dims(layout_cts.layout, [slot_sum_dim])
        layout_cts = LayoutCiphertexts(layout=new_layout, cts=summed_cts)

    # mask out gap dimensions
    needs_mask = False
    for dim in kernel.layout.slot_dims:
        if dim.dim_type == DimType.EMPTY:
            needs_mask = True
            break

    if needs_mask:
        mask = HETerm.mask([convert_layout_to_mask(kernel.layout)])
        masked_cts = {}
        for index, term in layout_cts.cts.items():
            mask_term = term * mask
            masked_cts[index] = mask_term
        layout_cts = LayoutCiphertexts(layout=kernel.layout, cts=masked_cts)
    else:
        # Update layout to output layout if no mask needed
        layout_cts = LayoutCiphertexts(layout=kernel.layout, cts=layout_cts.cts)

    return layout_cts


def lower_bsgs_matmul(env, kernel):
    if kernel.cs[1].op == KernelOp.BSGS_ROT_ROLL:
        replicated_kernel = kernel.cs[1].cs[1]
        rot_rolled_kernel = kernel.cs[1]
        rolled_kernel = kernel.cs[2]
    else:
        replicated_kernel = kernel.cs[2].cs[1]
        rot_rolled_kernel = kernel.cs[2]
        rolled_kernel = kernel.cs[1]

    replicated_cts = env[replicated_kernel]
    rolled_cts = env[rolled_kernel]
    assert replicated_cts.keys() == rolled_cts.keys()

    repeated_ct_dims = [d for d in replicated_kernel.layout.ct_dims if d.dim is None]
    assert len(repeated_ct_dims) == 1

    dims = rot_rolled_kernel.layout.get_dims()
    roll = kernel.cs[0]
    dim_size = dims[roll[0]].extent
    stride = prod(dim.extent for dim in rot_rolled_kernel.layout.slot_dims[1:])

    # The two operands hold the same ciphertexts in the same order, and the
    # product of ciphertext `f` is rot(replicated, d) * rolled[f], where `d`
    # is the value of the rolled piece (the diagonal) at `f`. Each ciphertext
    # piece is read off the lhs, which holds the summed dim last:
    #   - the diagonal: the baby and giant steps run over it
    #   - another piece of the summed dim: an inner chunk, accumulated
    #   - any other piece: it tells output ciphertexts apart (a batch dim, or
    #     an output dim the plaintext holds across ciphertexts)
    lhs_ct_dims = kernel.cs[1].layout.ct_dims
    sum_dim = max(
        dim.dim for dim in kernel.cs[1].layout.get_dims() if dim.dim is not None
    )
    diag = roll[0]
    assert diag < len(lhs_ct_dims), "the rolled piece is held across ciphertexts"
    lhs_indices = get_dim_indices(lhs_ct_dims)
    inner_pieces = [
        p for p, d in enumerate(lhs_ct_dims) if d.dim == sum_dim and p != diag
    ]
    output_pieces = [p for p, d in enumerate(lhs_ct_dims) if d.dim != sum_dim]

    # The replicated operand's ciphertexts differ in the pieces that hold a
    # dim. The roll only swapped its rolled piece with a replicated one, so
    # the other pieces are those of the rot-rolled layout, in order.
    rep_ct_dims = replicated_kernel.layout.ct_dims
    rep_indices = get_dim_indices(rep_ct_dims)
    rep_pieces = [p for p, d in enumerate(rep_ct_dims) if d.dim is not None]
    rep_lookup = {}
    for i in range(len(replicated_cts)):
        rep_lookup.setdefault(tuple(rep_indices[p][i] for p in rep_pieces), i)
    rot_ct_dims = rot_rolled_kernel.layout.ct_dims
    rot_indices = get_dim_indices(rot_ct_dims)
    rot_pieces = [
        p for p, d in enumerate(rot_ct_dims) if d.dim is not None and p != diag
    ]

    # (output group, inner chunk) -> the ciphertext of each diagonal
    groups = {}
    for f in range(len(rolled_cts)):
        group = tuple(lhs_indices[p][f] for p in output_pieces)
        inner = tuple(lhs_indices[p][f] for p in inner_pieces)
        groups.setdefault(group, {}).setdefault(inner, {})[lhs_indices[diag][f]] = f
    assert len(groups) == kernel.layout.num_ct()

    # Run BSGS for each output ciphertext, accumulating over inner chunks.
    cts = {}
    for g, group in enumerate(sorted(groups)):
        accumulated = None
        for inner in sorted(groups[group]):
            by_diag = groups[group][inner]
            rep_key = tuple(rot_indices[p][by_diag[0]] for p in rot_pieces)
            rep_ct = replicated_cts[rep_lookup[rep_key]]
            pts = {d: rolled_cts[by_diag[d]] for d in range(dim_size)}
            partial = bsgs(rep_ct, pts, dim_size, stride, True)
            if accumulated is None:
                accumulated = partial
            else:
                accumulated = accumulated + partial
        cts[g] = accumulated

    # When the shared dimension spans both ct_dims (handled by BSGS rotation)
    # and slot_dims, apply rotate_and_sum for the remaining slot-level portion.
    # A dim both operands hold is summed only if it is the summed dim: a
    # batch dim of both is carried to the output.
    slot_sum_dims = []
    for a_dim, b_dim in zip(
        kernel.cs[1].layout.slot_dims, kernel.cs[2].layout.slot_dims
    ):
        if a_dim.dim == sum_dim and b_dim.dim is not None:
            slot_sum_dims.append(a_dim)

    if slot_sum_dims:
        intermediate_dims = []
        for ct_dim in kernel.cs[1].layout.ct_dims:
            if ct_dim.dim != sum_dim:
                intermediate_dims.append(ct_dim)
        intermediate_dims.extend(kernel.cs[1].layout.slot_dims)
        intermediate_layout = Layout(
            kernel.layout.term,
            [],
            intermediate_dims,
            kernel.layout.n,
            kernel.layout.secret,
        )
        layout_cts = LayoutCiphertexts(layout=intermediate_layout, cts=cts)

        for slot_sum_dim in slot_sum_dims:
            segment = get_segment(slot_sum_dim, layout_cts.layout.slot_dims)
            extent = segment[1]
            mul_offset = segment[2]
            summed_cts = {}
            for index, term in layout_cts.cts.items():
                summed_cts[index] = rotate_and_sum(term, extent, mul_offset)
            new_layout = create_layout_without_dims(layout_cts.layout, [slot_sum_dim])
            layout_cts = LayoutCiphertexts(layout=new_layout, cts=summed_cts)

        layout_cts = LayoutCiphertexts(layout=kernel.layout, cts=layout_cts.cts)
    else:
        layout_cts = LayoutCiphertexts(layout=kernel.layout, cts=cts)

    # mask out gap dimensions
    needs_mask = False
    for dim in layout_cts.layout.slot_dims:
        if dim.dim_type == DimType.EMPTY:
            needs_mask = True
            break

    if needs_mask:
        mask = HETerm.mask([convert_layout_to_mask(layout_cts.layout)])
        masked_cts = {}
        for index, term in layout_cts.cts.items():
            mask_term = term * mask
            masked_cts[index] = mask_term
        layout_cts = LayoutCiphertexts(layout=layout_cts.layout, cts=masked_cts)

    return layout_cts
