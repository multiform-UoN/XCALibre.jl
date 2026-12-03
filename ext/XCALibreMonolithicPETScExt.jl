module XCALibreMonolithicPETScExt

# PETSc calls of the monolithic solves on distributed meshes (Distribute_10_monolithic.jl)
using XCALibre, PETSc, MPI
using PETSc: LibPETSc
import XCALibre.Distribute: preconditioned_residual_test!, set_schur!, product_matrix!, product_mul!, set_operator!,
    zero_product_rows!

_sym(petsclib, f) = Base.Libc.Libdl.dlsym(Base.Libc.Libdl.dlopen(petsclib.petsc_library), f)
_ok(err, f) = err == 0 || error("PETSc: $f failed")

# the serial solvers' rule, ‖M⁻¹(b - Ax)‖ ≤ max(atol, rtol ‖M⁻¹b‖) with M on the left. PETScSolver's own test
# divides by the diagonal, which is zero in the constraint rows of a saddle-point system
function preconditioned_residual_test!(s)
    (; petsclib, ksp) = s
    LibPETSc.KSPSetPCSide(petsclib, ksp, LibPETSc.PC_LEFT)
    LibPETSc.KSPSetNormType(petsclib, ksp, LibPETSc.KSP_NORM_PRECONDITIONED)
    ctx = Ref(C_NULL)
    _ok(ccall(_sym(petsclib, :KSPConvergedDefaultCreate), Cint, (Ptr{Ptr{Cvoid}},), ctx), :KSPConvergedDefaultCreate)
    _ok(ccall(_sym(petsclib, :KSPSetConvergenceTest), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
        ksp.ptr, _sym(petsclib, :KSPConvergedDefault), ctx[], C_NULL), :KSPSetConvergenceTest)
    return s
end

# S = C - B D⁻¹ Bᵀ, or C ± mass with the sign of that product, as the Schur preconditioner of a fieldsplit PC.
# `primary` and `schur` are the owned global rows (from 0); `ainv` (D⁻¹) and `mass` hold one value per row
function set_schur!(s, primary, schur, ainv, mass, comm)
    (; petsclib) = s
    TF = petsclib.PetscScalar
    rows(r) = LibPETSc.ISCreateGeneral(petsclib, comm, petsclib.PetscInt(length(r)), petsclib.PetscInt.(r),
        LibPETSc.PETSC_COPY_VALUES)
    sub(r, c) = LibPETSc.MatCreateSubMatrix(petsclib, s.A, r, c, LibPETSc.MAT_INITIAL_MATRIX)
    isp, iss = rows(primary), rows(schur)
    Bt, B, S = sub(isp, iss), sub(iss, isp), sub(iss, iss)
    d = _vec(petsclib, comm, TF.(ainv))
    LibPETSc.MatDiagonalScale(petsclib, Bt, d, C_NULL)
    P = _matmult(petsclib, B, Bt)
    if isnothing(mass)
        LibPETSc.MatAXPY(petsclib, S, -one(TF), P, LibPETSc.DIFFERENT_NONZERO_PATTERN)
    else
        m = _vec(petsclib, comm, TF.(mass .* (LibPETSc.MatGetTrace(petsclib, P) > 0 ? -1 : 1)))
        LibPETSc.MatDiagonalSet(petsclib, S, m, LibPETSc.ADD_VALUES)
        LibPETSc.VecDestroy(petsclib, m)
    end
    pc = Ref(C_NULL)
    _ok(ccall(_sym(petsclib, :KSPGetPC), Cint, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), s.ksp.ptr, pc), :KSPGetPC)
    _ok(ccall(_sym(petsclib, :PCFieldSplitSetSchurPre), Cint, (Ptr{Cvoid}, Cint, Ptr{Cvoid}), pc[],
        Cint(LibPETSc.PC_FIELDSPLIT_SCHUR_PRE_USER), S.ptr), :PCFieldSplitSetSchurPre) # the PC keeps a reference
    LibPETSc.VecDestroy(petsclib, d)
    foreach(M -> LibPETSc.MatDestroy(petsclib, M), (Bt, B, P, S))
    foreach(is -> LibPETSc.ISDestroy(petsclib, is), (isp, iss))
    return s
end

# vector with its own storage
function _vec(petsclib, comm, values)
    PI = petsclib.PetscInt
    v = LibPETSc.VecCreateMPI(petsclib, comm, PI(length(values)), PI(-1))
    array = LibPETSc.VecGetArray(petsclib, v)
    copyto!(array, values)
    LibPETSc.VecRestoreArray(petsclib, v, array)
    return v
end

function _matmult(petsclib, B, C)
    P = Ref(C_NULL)
    f = _sym(petsclib, :MatMatMult)
    err = real(petsclib.PetscScalar) === Float64 ?
        ccall(f, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Cdouble, Ptr{Ptr{Cvoid}}), B.ptr, C.ptr, 0, 2.0, P) :
        ccall(f, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Cfloat, Ptr{Ptr{Cvoid}}), B.ptr, C.ptr, 0, 2f0, P)
    _ok(err, :MatMatMult) # 0 = MAT_INITIAL_MATRIX, 2 = fill estimate
    return LibPETSc.PetscMat(P[], petsclib)
end

# NEW SECTION: operator products

# the PETSc library of the monolithic solves (that of PETScSolver for these sizes), initialised if no solve
# has run yet: Newton assembles before it builds its solver
function _product_lib(TF)
    petsclib = first(filter(l -> l.PetscScalar == TF, PETSc.petsclibs))
    PETSc.initialize(petsclib) # once per process; later calls return
    return petsclib
end

# owned rows of a local CSR matrix as a PETSc matrix: rows and columns numbered as the cells, times `nv`
# plus the field (`nv` = 1: the cells), given `l2g` of the cells
function _owned_matrix(petsclib, comm, rowptr, colval, nzval, l2g, n, N; nv=1, i=1, j=1)
    PI, TF = petsclib.PetscInt, petsclib.PetscScalar
    ptr = zeros(PI, nv*n + 1)
    cols, vals = PI[], TF[]
    for c in 1:n, f in 1:nv
        if f == i
            for k in rowptr[c]:(rowptr[c + 1] - 1)
                push!(cols, PI(nv*(l2g[colval[k]] - 1) + j - 1))
                push!(vals, TF(nzval[k]))
            end
        end
        ptr[nv*(c - 1) + f + 1] = length(cols)
    end
    LibPETSc.MatCreateMPIAIJWithArrays(petsclib, comm, PI(nv*n), PI(nv*n), PI(nv*N), PI(nv*N), ptr, cols, vals)
end

_host_csr(A) = Array(XCALibre._rowptr(A)), Array(XCALibre._colval(A)), Array(XCALibre._nzval(A))

# A_outer V⁻¹ A_inner of the owned rows, in block (i, j) of a monolithic matrix with nv fields; adds
# A_outer V⁻¹ b_inner + b_outer to the owned rows of b and frees the matrix of the previous assembly
function product_matrix!(old, dm, inner, outer, b, nv, i, j)
    p = getfield(dm, :partition)
    comm = getfield(dm, :comm)
    n = p.n_owned
    N = MPI.Allreduce(n, +, comm)
    TF = eltype(b)
    petsclib = _product_lib(TF)
    isnothing(old) || LibPETSc.MatDestroy(petsclib, old)
    l2g = Array(p.local_to_global)
    Ao = _owned_matrix(petsclib, comm, _host_csr(XCALibre._A(outer))..., l2g, n, N)
    Ai = _owned_matrix(petsclib, comm, _host_csr(XCALibre._A(inner))..., l2g, n, N)
    vinv = _vec(petsclib, comm, inv.(Array(dm.cell_volume)[1:n]))
    LibPETSc.MatDiagonalScale(petsclib, Ao, C_NULL, vinv)
    P = _matmult(petsclib, Ao, Ai)
    # source of the owned cells
    b_in = _vec(petsclib, comm, Array(XCALibre._b(inner))[1:n])
    b_p = _vec(petsclib, comm, Array(XCALibre._b(outer))[1:n])
    LibPETSc.MatMultAdd(petsclib, Ao, b_in, b_p, b_p)
    array = LibPETSc.VecGetArray(petsclib, b_p)
    rows = (0:(n - 1)) .* nv .+ i
    b[rows] .+= array[1:n]
    LibPETSc.VecRestoreArray(petsclib, b_p, array)
    foreach(v -> LibPETSc.VecDestroy(petsclib, v), (vinv, b_in, b_p))
    foreach(M -> LibPETSc.MatDestroy(petsclib, M), (Ao, Ai))
    nv == 1 && return P
    # rows and columns of the block
    PI = petsclib.PetscInt
    start = first(LibPETSc.MatGetOwnershipRange(petsclib, P))
    ptr, cols, vals = PI[1], PI[], TF[]
    for c in 1:n
        ncols, cs, vs = LibPETSc.MatGetRow(petsclib, P, PI(start + c - 1))
        append!(cols, cs .+ 1) # one-based cell ids, as the local CSR
        append!(vals, vs)
        LibPETSc.MatRestoreRow(petsclib, P, PI(start + c - 1), ncols, cs, vs)
        push!(ptr, length(cols) + 1)
    end
    LibPETSc.MatDestroy(petsclib, P)
    return _owned_matrix(petsclib, comm, ptr, cols, vals, 1:N, n, N; nv, i, j)
end

# r[owned] += Σ P x[owned]
function product_mul!(r, mats, x, n, comm)
    petsclib = _product_lib(eltype(r))
    xv = _vec(petsclib, comm, Array(x)[1:n])
    y = _vec(petsclib, comm, zeros(eltype(r), n))
    for P in mats
        LibPETSc.MatMultAdd(petsclib, P, xv, y, y)
    end
    array = LibPETSc.VecGetArray(petsclib, y)
    r[1:n] .+= array[1:n]
    LibPETSc.VecRestoreArray(petsclib, y, array)
    foreach(v -> LibPETSc.VecDestroy(petsclib, v), (xv, y))
    return r
end

# the KSP's operator and preconditioning matrix become A + Σ P; A keeps its pattern for the next assembly
function set_operator!(s, mats)
    (; petsclib) = s
    M = LibPETSc.MatDuplicate(petsclib, s.A, LibPETSc.MAT_COPY_VALUES)
    for P in mats
        LibPETSc.MatAXPY(petsclib, M, one(petsclib.PetscScalar), P, LibPETSc.DIFFERENT_NONZERO_PATTERN)
    end
    LibPETSc.KSPSetOperators(petsclib, s.ksp, M, M)
    LibPETSc.MatDestroy(petsclib, M) # the KSP holds a reference
    return s
end

# zero `rows` (owned, from 0) of each product matrix; collective, `rows` may be empty
function zero_product_rows!(mats, rows, TF)
    petsclib = _product_lib(TF)
    PI = petsclib.PetscInt
    for P in mats
        start = first(LibPETSc.MatGetOwnershipRange(petsclib, P))
        none = LibPETSc.PetscVec(petsclib, LibPETSc.CVec(C_NULL))
        LibPETSc.MatZeroRows(petsclib, P, PI(length(rows)), PI.(start .+ rows), zero(TF), none, none)
    end
    return nothing
end

end # module
