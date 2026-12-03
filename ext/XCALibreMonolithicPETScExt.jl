module XCALibreMonolithicPETScExt

# PETSc calls of the monolithic solves on distributed meshes (Distribute_10_monolithic.jl)
using XCALibre, PETSc, MPI
using PETSc: LibPETSc
import XCALibre.Distribute: preconditioned_residual_test!, set_schur!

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

end # module
