"""mlsurr: neural surrogates of the M7 runs of folded CRC modules (plan items L2 and L3 of the GPU workflow plan of the thesis).

    fe_data  wbpipe run folder -> one cached record per design (design, F-w curve, mesh, nodal and roving fields per step,
             flat textile coordinates of every node and roving piece)
    unfold   the flat <-> folded map of the textile layer (one affine map per facet, mirrored to the full module)
    grid     the unfolded textile grid: input image, mask, fields of a design moved from the mesh onto the cells (L3)
    graph    the graph of the TET10 mesh with the rovings as nodes of their own and roving-host embedding edges (L2)
    models   the graph network (encode-process-decode) and the U-Net with its mirror-group averaging and mechanism head
    train    split by design, normalisation, training, metrics, the GP baseline (wbpipe.curve_gp, L1)

Data: M7 runs of the in-house solver only (no ATENA, no linear-elastic or beam models).
"""
__version__ = "0.1.0"
