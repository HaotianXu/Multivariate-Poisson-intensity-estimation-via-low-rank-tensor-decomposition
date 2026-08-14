import numpy as np
from scipy.linalg import eigh, svd

from tensor_intensity_repro.regional.local_basis import generate_basis_mat, polynomial
from tensor_intensity_repro.regional.sampling_local import Legendre_Sampler


# =========================================================
# Canonical groups
# =========================================================

def canonical_groups(dim, s):
    if dim != 4:
        raise ValueError("canonical_groups is currently written for dim=4 only.")

    if s == 2:
        return [[0, 1], [2, 3]]
    elif s == 3:
        return [[0, 1], [2], [3]]
    elif s == 4:
        return [[0], [1], [2], [3]]
    else:
        raise ValueError("s must be 2, 3, or 4.")


# =========================================================
# s=4 singleton-group implementations
# =========================================================

class LegacySuffixMatrixBuilder:
    def __init__(self, dim):
        self.dim = dim

    def compute(self, basis_mat):
        if self.dim < 2:
            raise ValueError("This version assumes dim >= 2.")

        suffix_mat = basis_mat[self.dim - 1] @ basis_mat[self.dim - 1].T
        for j in range(self.dim - 2, 0, -1):
            suffix_mat *= (basis_mat[j] @ basis_mat[j].T)
        return suffix_mat


class LegacyModeFactorEstimatorThreshold:
    def __init__(self, N, dim, n, basis_mat, k, threshold):
        self.N = N
        self.dim = dim
        self.n = n
        self.k = k
        self.threshold = threshold

        order = [k] + [j for j in range(dim) if j != k]
        self.basis_mat = [np.asarray(basis_mat[j]) for j in order]
        self.suffix_mat = LegacySuffixMatrixBuilder(dim).compute(self.basis_mat)

    def compute(self):
        B0 = self.basis_mat[0]
        target_mat = B0.T @ self.suffix_mat @ B0
        target_mat = 0.5 * (target_mat + target_mat.T)

        values, G_cur = eigh(target_mat, check_finite=False)

        idx = np.argsort(values)[::-1]
        values = values[idx]
        G_cur = G_cur[:, idx]

        svals = np.abs(values)
        keep = svals >= self.threshold

        rank_k = np.sum(keep)
        G_cur = G_cur[:, keep]

        return rank_k, G_cur


class LegacyModeFactorEstimatorRanks:
    def __init__(self, N, dim, n, basis_mat, k, ranks):
        self.ranks = ranks
        self.k = k

        order = [k] + [j for j in range(dim) if j != k]
        self.basis_mat = [np.asarray(basis_mat[j]) for j in order]
        self.suffix_mat = LegacySuffixMatrixBuilder(dim).compute(self.basis_mat)

    def compute(self):
        B0 = self.basis_mat[0]
        target_mat = B0.T @ self.suffix_mat @ B0
        target_mat = 0.5 * (target_mat + target_mat.T)

        values, G_cur = eigh(target_mat, check_finite=False)

        idx = np.argsort(values)[::-1]
        G_cur = G_cur[:, idx]
        G_cur = G_cur[:, :self.ranks[self.k]]
        return G_cur


class LegacyDomain:
    def __init__(self, dim, X_train):
        factor = 10 ** (-5)
        self.X_train = X_train
        self.dim = dim

        self.upper = []
        self.lower = []
        for dd in range(dim):
            self.upper.append(np.quantile(X_train[:, dd], 1 - factor))
            self.lower.append(np.quantile(X_train[:, dd], factor))

        self.upper = np.array(self.upper)
        self.lower = np.array(self.lower)

        self.difference = self.upper - self.lower
        self.difference = np.maximum(self.difference, 1e-12)
        self.density_factor = np.prod(self.difference)

    def transform_density_val(self, val):
        return val / self.density_factor

    def transform_data(self, XX):
        X_transform = (XX - self.lower) / self.difference
        return X_transform

    def inverse_compute_data(self, UU):
        UU = np.asarray(UU)
        return UU * self.difference + self.lower


class LegacyTuckerPrediction:
    def predict(self, dim, core, mat_list, mat_test):
        W_list = [mat_test[:, j, :] @ mat_list[j] for j in range(dim)]

        sample_label = "t"
        rank_labels = "abcdefghijklmnopqrsuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if dim > len(rank_labels):
            raise ValueError("dim is too large for this einsum construction.")

        core_term = "".join(rank_labels[j] for j in range(dim))
        input_terms = [core_term]
        for j in range(dim):
            input_terms.append(sample_label + rank_labels[j])

        einsum_str = ",".join(input_terms) + "->" + sample_label
        y_pred = np.einsum(einsum_str, core, *W_list)
        return y_pred


class LegacyTuckerThreshold:
    """
    Threshold-based s=4 Tucker estimator.
    """
    def __init__(self, n, X_train, max_iterate, threshold=10):
        self.n = n
        self.threshold = threshold

        self.N, self.dim = X_train.shape

        self.new_domain = LegacyDomain(self.dim, X_train)
        self.X_train_transform = self.new_domain.transform_data(X_train)
        self.X_train_transform = np.clip(self.X_train_transform, 0, 1)

        self.basis_mat = generate_basis_mat(
            n, self.dim, 1, self.X_train_transform
        ).compute().transpose(1, 0, 2)

        self.mat_list = []
        self.ranks = []

        for k in range(self.dim):
            rank_k, G_cur = LegacyModeFactorEstimatorThreshold(
                self.N, self.dim, self.n, self.basis_mat, k, self.threshold
            ).compute()
            self.mat_list.append(G_cur)
            self.ranks.append(rank_k)

        print(self.ranks)

        self.polynomial = polynomial(n, 1)
        self.sampler = Legendre_Sampler(n, self.polynomial.Linvt)

        for _ in range(max_iterate):
            self.iterate()
            print(self.ranks)

        self.compute_core()

    def compute_core(self):
        projected_basis = [self.basis_mat[j] @ self.mat_list[j] for j in range(self.dim)]
        rank_labels = "abcdefghijklmopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        input_terms = [f"n{rank_labels[j]}" for j in range(self.dim)]
        output_term = "".join(rank_labels[j] for j in range(self.dim))
        einsum_str = ",".join(input_terms) + "->" + output_term
        self.core = np.einsum(einsum_str, *projected_basis) / self.N

    def iterate(self):
        projected_basis = [self.basis_mat[k] @ self.mat_list[k] for k in range(self.dim)]
        new_mat_list = []
        new_ranks = []

        for mode in range(self.dim):
            current_basis = projected_basis.copy()
            current_basis[mode] = self.basis_mat[mode]

            rank_k, G_cur = LegacyModeFactorEstimatorThreshold(
                self.N, self.dim, self.n, current_basis, mode, self.threshold
            ).compute()

            new_mat_list.append(G_cur)
            new_ranks.append(rank_k)

        self.mat_list = new_mat_list
        self.ranks = new_ranks

    def predict(self, X_test):
        X_test_transform = self.new_domain.transform_data(X_test)
        X_test_transform = np.clip(X_test_transform, 0, 1)

        mat_test = generate_basis_mat(
            self.n, self.dim, 1, X_test_transform
        ).compute()

        y_pred = LegacyTuckerPrediction().predict(self.dim, self.core, self.mat_list, mat_test)
        y_pred = self.new_domain.transform_density_val(y_pred)
        return np.clip(y_pred, 1e-14, np.inf)

    def compute_marginal(self, cur_tensor, first_mode):
        temp_tensor = cur_tensor
        for mode in range(self.dim - 1, first_mode, -1):
            temp_tensor = np.tensordot(
                temp_tensor,
                self.mat_list[mode][0, :],
                axes=([-1], [0])
            )
        return temp_tensor

    def sample_one(self):
        result = np.zeros(self.dim)
        condition_mat = self.core

        for d in range(self.dim - 1):
            tail_vec = self.compute_marginal(condition_mat, first_mode=d)
            cur_vec = self.mat_list[d] @ tail_vec

            result[d] = self.sampler.sample(cur_vec)
            if result[d] == -np.inf:
                return False, []

            cur_basis_val = self.polynomial.scalar_all_basis_alpha(result[d])
            cur_basis_val_r = cur_basis_val @ self.mat_list[d]

            condition_mat = np.tensordot(condition_mat, cur_basis_val_r, axes=([0], [0]))

        cur_vec = self.mat_list[-1] @ condition_mat
        result[-1] = self.sampler.sample(cur_vec)
        if result[-1] == -np.inf:
            return False, []

        return True, result

    def sample(self, N_sample):
        result = np.zeros((N_sample, self.dim))
        for i in range(N_sample):
            if i % 1000 == 0:
                print(i)
            ok, sample_point = self.sample_one()
            while not ok:
                ok, sample_point = self.sample_one()
            result[i] = sample_point
        return self.new_domain.inverse_compute_data(result)


class LegacyTuckerRanks:
    """
    Fixed-rank s=4 Tucker estimator.
    """
    def __init__(self, n, X_train, max_iterate, ranks):
        self.n = n
        self.ranks = ranks

        self.N, self.dim = X_train.shape

        self.new_domain = LegacyDomain(self.dim, X_train)
        self.X_train_transform = self.new_domain.transform_data(X_train)
        self.X_train_transform = np.clip(self.X_train_transform, 0, 1)

        self.basis_mat = generate_basis_mat(
            n, self.dim, 1, self.X_train_transform
        ).compute().transpose(1, 0, 2)

        self.mat_list = []
        for k in range(self.dim):
            G_cur = LegacyModeFactorEstimatorRanks(
                self.N, self.dim, self.n, self.basis_mat, k, ranks
            ).compute()
            self.mat_list.append(G_cur)

        print(self.ranks)

        self.polynomial = polynomial(n, 1)
        self.sampler = Legendre_Sampler(n, self.polynomial.Linvt)

        for _ in range(max_iterate):
            self.iterate()
            print(self.ranks)

        self.compute_core()

    def compute_core(self):
        projected_basis = [self.basis_mat[j] @ self.mat_list[j] for j in range(self.dim)]
        rank_labels = "abcdefghijklmopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        input_terms = [f"n{rank_labels[j]}" for j in range(self.dim)]
        output_term = "".join(rank_labels[j] for j in range(self.dim))
        einsum_str = ",".join(input_terms) + "->" + output_term
        self.core = np.einsum(einsum_str, *projected_basis) / self.N

    def iterate(self):
        projected_basis = [self.basis_mat[k] @ self.mat_list[k] for k in range(self.dim)]
        new_mat_list = []

        for mode in range(self.dim):
            current_basis = projected_basis.copy()
            current_basis[mode] = self.basis_mat[mode]

            G_cur = LegacyModeFactorEstimatorRanks(
                self.N, self.dim, self.n, current_basis, mode, self.ranks
            ).compute()

            new_mat_list.append(G_cur)

        self.mat_list = new_mat_list

    def predict(self, X_test):
        X_test_transform = self.new_domain.transform_data(X_test)
        X_test_transform = np.clip(X_test_transform, 0, 1)

        mat_test = generate_basis_mat(
            self.n, self.dim, 1, X_test_transform
        ).compute()

        y_pred = LegacyTuckerPrediction().predict(self.dim, self.core, self.mat_list, mat_test)
        y_pred = self.new_domain.transform_density_val(y_pred)
        return np.clip(y_pred, 1e-14, np.inf)

    def compute_marginal(self, cur_tensor, first_mode):
        temp_tensor = cur_tensor
        for mode in range(self.dim - 1, first_mode, -1):
            temp_tensor = np.tensordot(
                temp_tensor,
                self.mat_list[mode][0, :],
                axes=([-1], [0])
            )
        return temp_tensor

    def sample_one(self):
        result = np.zeros(self.dim)
        condition_mat = self.core

        for d in range(self.dim - 1):
            tail_vec = self.compute_marginal(condition_mat, first_mode=d)
            cur_vec = self.mat_list[d] @ tail_vec

            result[d] = self.sampler.sample(cur_vec)
            if result[d] == -np.inf:
                return False, []

            cur_basis_val = self.polynomial.scalar_all_basis_alpha(result[d])
            cur_basis_val_r = cur_basis_val @ self.mat_list[d]
            condition_mat = np.tensordot(condition_mat, cur_basis_val_r, axes=([0], [0]))

        cur_vec = self.mat_list[-1] @ condition_mat
        result[-1] = self.sampler.sample(cur_vec)
        if result[-1] == -np.inf:
            return False, []

        return True, result

    def sample(self, N_sample):
        result = np.zeros((N_sample, self.dim))
        for i in range(N_sample):
            if i % 1000 == 0:
                print(i)
            ok, sample_point = self.sample_one()
            while not ok:
                ok, sample_point = self.sample_one()
            result[i] = sample_point
        return self.new_domain.inverse_compute_data(result)


# =========================================================
# Shared grouped helpers
# =========================================================

def rowwise_kron(A, B):
    A = np.asarray(A)
    B = np.asarray(B)
    if A.shape[0] != B.shape[0]:
        raise ValueError("A and B must have the same number of rows.")
    return (A[:, :, None] * B[:, None, :]).reshape(A.shape[0], -1)


def build_grouped_basis_mat(n, X_transform, groups):
    base_basis = generate_basis_mat(
        n=n,
        dim=X_transform.shape[1],
        alpha=1,
        data=X_transform
    ).compute()  # (N, dim, n)

    grouped_basis = []
    for g in groups:
        M = base_basis[:, g[0], :]
        for j in g[1:]:
            M = rowwise_kron(M, base_basis[:, j, :])
        grouped_basis.append(M)
    return grouped_basis


def build_empirical_grouped_coefficient(X_transform, n, groups):
    """
    Build the empirical grouped coefficient tensor:
        b_hat = (1/N) sum_i basis_group1(x_i) \otimes ... \otimes basis_groups(x_i)
    """
    grouped_basis = build_grouped_basis_mat(n, X_transform, groups)
    s = len(groups)

    labels = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if s > len(labels):
        raise ValueError("Too many grouped modes for einsum.")

    input_terms = [f"n{labels[j]}" for j in range(s)]
    output_term = "".join(labels[j] for j in range(s))
    einsum_str = ",".join(input_terms) + "->" + output_term

    b_hat = np.einsum(einsum_str, *grouped_basis) / X_transform.shape[0]
    return b_hat, grouped_basis


def unfold(tensor, mode):
    order = [mode] + [j for j in range(tensor.ndim) if j != mode]
    T = np.transpose(tensor, axes=order)
    return T.reshape(tensor.shape[mode], -1)


def mode_product(tensor, U, mode):
    """
    tensor x_mode U
    U shape: (r, dim_mode) or (dim_new, dim_old)
    returns tensor with that mode transformed
    """
    out = np.tensordot(U, tensor, axes=([1], [mode]))
    axes = list(range(1, mode + 1)) + [0] + list(range(mode + 1, out.ndim))
    return np.transpose(out, axes=axes)


def project_tensor_modes(tensor, U_list):
    out = tensor
    for mode, U in enumerate(U_list):
        P = U @ U.T
        out = mode_product(out, P, mode)
    return out


# =========================================================
# s=2 MATRIX SOFT-SVT
# =========================================================

class MatrixSoftSVT:
    """
    s=2 paper method:
    - build grouped empirical coefficient matrix
    - SVD
    - soft-threshold by gamma

    This implementation supports arbitrary two-block groupings such as:
        [[0, 1], [2, 3]]
        [[0, 1, 2], [3]]
        [[0], [1, 2, 3]]
    provided the block sizes are small enough for grid-based sampling.
    """
    def __init__(self, n, X_train, groups, gamma):
        if len(groups) != 2:
            raise ValueError("MatrixSoftSVT requires exactly 2 groups.")

        self.n = int(n)
        self.groups = [list(g) for g in groups]
        self.gamma = float(gamma)

        self.N, self.dim = X_train.shape
        self.new_domain = LegacyDomain(self.dim, X_train)

        self.X_train_transform = self.new_domain.transform_data(X_train)
        self.X_train_transform = np.clip(self.X_train_transform, 0.0, 1.0)

        self.b_hat, _ = build_empirical_grouped_coefficient(
            self.X_train_transform, self.n, self.groups
        )

        U, s, Vt = svd(self.b_hat, full_matrices=False)
        s_thr = np.maximum(0.0, s - self.gamma)
        self.b_tilde = (U * s_thr[None, :]) @ Vt

        self.polynomial = polynomial(self.n, 1)

    def predict(self, X_test):
        X_test_transform = self.new_domain.transform_data(X_test)
        X_test_transform = np.clip(X_test_transform, 0.0, 1.0)

        grouped_basis = build_grouped_basis_mat(
            self.n,
            X_test_transform,
            self.groups
        )

        B1, B2 = grouped_basis

        y_pred = np.einsum("ni,ij,nj->n", B1, self.b_tilde, B2)
        y_pred = self.new_domain.transform_density_val(y_pred)

        return np.clip(y_pred, 1e-14, np.inf)

    def _basis_vec_1d(self, x):
        return self.polynomial.scalar_all_basis_alpha(x)

    def _basis_vec_group(self, vals):
        """
        Tensor-product basis vector for a grouped block.

        If vals has length k, returns a vector of length n^k.
        """
        vals = np.asarray(vals, dtype=float).reshape(-1)

        phi = self._basis_vec_1d(vals[0])
        for x in vals[1:]:
            phi = np.kron(phi, self._basis_vec_1d(x))

        return phi

    def _basis_grid_1d(self, grid):
        return np.vstack([self._basis_vec_1d(x) for x in grid])

    def _evaluate_block_density_on_grid(self, coeff_vec, block_size, grid):
        """
        Evaluate a block density represented by coeff_vec on a tensor-product grid.

        coeff_vec has length n^block_size.
        """
        coeff_vec = np.asarray(coeff_vec, dtype=float).reshape(-1)

        expected_len = self.n ** block_size
        if coeff_vec.shape[0] != expected_len:
            raise ValueError(
                f"Coefficient vector has length {coeff_vec.shape[0]}, "
                f"but expected n^{block_size} = {expected_len}."
            )

        B = self._basis_grid_1d(grid)

        if block_size == 1:
            vals = B @ coeff_vec
            return vals

        if block_size == 2:
            C = coeff_vec.reshape(self.n, self.n)
            vals = np.einsum("ia,ab,jb->ij", B, C, B)
            return vals

        if block_size == 3:
            C = coeff_vec.reshape(self.n, self.n, self.n)
            vals = np.einsum("ia,abc,jb,kc->ijk", B, C, B, B)
            return vals

        raise NotImplementedError(
            "Grid-based MatrixSoftSVT sampling currently supports "
            "block sizes 1, 2, and 3."
        )

    def _sample_block_from_coeff_vec(self, coeff_vec, block_size, grid_size, rng):
        """
        Approximate sample from a grouped block density.

        Supports block sizes 1, 2, and 3.
        """
        G = int(grid_size)
        grid = (np.arange(G) + 0.5) / G

        vals = self._evaluate_block_density_on_grid(
            coeff_vec=coeff_vec,
            block_size=block_size,
            grid=grid,
        )

        vals = np.clip(vals, 0.0, np.inf)

        total = vals.sum()
        if not np.isfinite(total) or total <= 1e-14:
            return False, None

        p = vals.ravel() / total
        flat_idx = rng.choice(vals.size, p=p)

        multi_idx = np.unravel_index(flat_idx, vals.shape)

        sample_vals = np.array(
            [(idx + rng.random()) / G for idx in multi_idx],
            dtype=float,
        )

        return True, sample_vals

    def sample(self, N_sample, grid_size_2d=60, random_seed=123):
        """
        Approximate sampling for the s=2 matrix soft-SVT model.

        The first-block marginal grid is cached, followed by conditional
        sampling of the second block.
        """
        rng = np.random.default_rng(random_seed)
        out = np.zeros((N_sample, self.dim))

        g1 = self.groups[0]
        g2 = self.groups[1]

        block_size_1 = len(g1)
        block_size_2 = len(g2)

        if block_size_1 > 3 or block_size_2 > 3:
            raise NotImplementedError(
                "MatrixSoftSVT.sample currently supports grouped block sizes "
                "up to 3."
            )

        G = int(grid_size_2d)
        grid = (np.arange(G) + 0.5) / G

        # --------------------------------------------------
        # Precompute first-block marginal only once
        # --------------------------------------------------
        coeff_vec1 = self.b_tilde.sum(axis=1)

        vals1_grid = self._evaluate_block_density_on_grid(
            coeff_vec=coeff_vec1,
            block_size=block_size_1,
            grid=grid,
        )

        vals1_grid = np.clip(vals1_grid, 0.0, np.inf)
        total1 = vals1_grid.sum()

        if not np.isfinite(total1) or total1 <= 1e-14:
            raise RuntimeError("First-block marginal grid has zero or invalid mass.")

        p1 = vals1_grid.ravel() / total1

        for i in range(N_sample):
            # --------------------------------------------------
            # Sample first block from cached marginal
            # --------------------------------------------------
            flat_idx1 = rng.choice(vals1_grid.size, p=p1)
            multi_idx1 = np.unravel_index(flat_idx1, vals1_grid.shape)

            vals1 = np.array(
                [(idx + rng.random()) / G for idx in multi_idx1],
                dtype=float,
            )

            phi1 = self._basis_vec_group(vals1)

            # --------------------------------------------------
            # Conditional coefficients for second block
            # --------------------------------------------------
            coeff_vec2 = phi1 @ self.b_tilde

            ok2, vals2 = self._sample_block_from_coeff_vec(
                coeff_vec=coeff_vec2,
                block_size=block_size_2,
                grid_size=grid_size_2d,
                rng=rng,
            )

            if not ok2:
                raise RuntimeError("Failed sampling second block in MatrixSoftSVT.")

            for local_j, global_j in enumerate(g1):
                out[i, global_j] = vals1[local_j]

            for local_j, global_j in enumerate(g2):
                out[i, global_j] = vals2[local_j]

        return self.new_domain.inverse_compute_data(out)
# =========================================================
# s=3 TENSOR HOSVD / PROJECTION
# =========================================================

class TensorHOSVDGrouped:
    """
    Grouped s=3 tensor method:
    - build grouped empirical coefficient tensor
    - HOSVD initialize via mode-wise SVD of matricizations
    - project tensor onto mode subspaces
    - map back to function space
    - approximate grouped sampling for 2D block if present
    """
    def __init__(self, n, X_train, groups, ranks):
        if len(groups) < 3:
            raise ValueError("TensorHOSVDGrouped is intended for s>=3.")

        self.n = int(n)
        self.groups = groups
        self.ranks = list(ranks)

        self.N, self.dim = X_train.shape
        self.new_domain = LegacyDomain(self.dim, X_train)

        self.X_train_transform = self.new_domain.transform_data(X_train)
        self.X_train_transform = np.clip(self.X_train_transform, 0.0, 1.0)

        self.b_hat, _ = build_empirical_grouped_coefficient(
            self.X_train_transform, self.n, self.groups
        )

        self.U_list = []
        for mode in range(len(self.groups)):
            M = unfold(self.b_hat, mode)
            U, s, Vt = svd(M, full_matrices=False)
            self.U_list.append(U[:, :self.ranks[mode]])

        self.b_tilde = project_tensor_modes(self.b_hat, self.U_list)
        self.polynomial = polynomial(self.n, 1)

    def predict(self, X_test):
        X_test_transform = self.new_domain.transform_data(X_test)
        X_test_transform = np.clip(X_test_transform, 0.0, 1.0)

        grouped_basis = build_grouped_basis_mat(self.n, X_test_transform, self.groups)

        labels = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        s = len(grouped_basis)
        input_terms = [labels[:s]]
        raise_terms = []
        # build einsum: tensor + n-mode basis rows
        # e.g. abc,na,nb,nc->n
        tensor_term = "".join(labels[j] for j in range(s))
        terms = [tensor_term]
        for j in range(s):
            terms.append("n" + labels[j])
        einsum_str = ",".join(terms) + "->n"

        y_pred = np.einsum(einsum_str, self.b_tilde, *grouped_basis)
        y_pred = self.new_domain.transform_density_val(y_pred)
        return np.clip(y_pred, 1e-14, np.inf)

    def _basis_vec_1d(self, x):
        return self.polynomial.scalar_all_basis_alpha(x)

    def _basis_vec_2d(self, u, v):
        return np.kron(self._basis_vec_1d(u), self._basis_vec_1d(v))

    def _sample_coeff_block(self, coeff_vec, block_size, grid_size_2d, rng):
        if block_size == 1:
            sampler = Legendre_Sampler(self.n, self.polynomial.Linvt, seed=None)
            x = sampler.sample(coeff_vec)
            if x == -np.inf:
                return False, None
            return True, np.array([x])

        if block_size == 2:
            coeff_mat = coeff_vec.reshape(self.n, self.n)
            G = grid_size_2d
            grid = (np.arange(G) + 0.5) / G

            Bu = np.vstack([self._basis_vec_1d(x) for x in grid])
            Bv = np.vstack([self._basis_vec_1d(x) for x in grid])

            vals = Bu @ coeff_mat @ Bv.T
            vals = np.clip(vals, 0.0, np.inf)
            total = vals.sum()
            if not np.isfinite(total) or total <= 1e-14:
                return False, None

            p = vals.ravel() / total
            idx = rng.choice(G * G, p=p)
            i, j = divmod(idx, G)

            u = (i + rng.random()) / G
            v = (j + rng.random()) / G
            return True, np.array([u, v])

        raise NotImplementedError("Only block sizes 1 and 2 are supported.")

    def sample(self, N_sample, grid_size_2d=60, random_seed=123):
        rng = np.random.default_rng(random_seed)
        out = np.zeros((N_sample, self.dim))
        s = len(self.groups)

        for i in range(N_sample):
            cur = self.b_tilde.copy()
            sampled_basis = []

            for mode, group in enumerate(self.groups):
                # marginalize remaining modes with first basis coordinate as proxy
                temp = cur
                for m in range(s - 1, mode, -1):
                    e0 = np.zeros(temp.shape[-1])
                    e0[0] = 1.0
                    temp = np.tensordot(temp, e0, axes=([-1], [0]))

                coeff_vec = temp
                ok, vals = self._sample_coeff_block(coeff_vec, len(group), grid_size_2d, rng)
                if not ok:
                    raise RuntimeError("Sampling failed in TensorHOSVDGrouped.")

                if len(group) == 1:
                    out[i, group[0]] = vals[0]
                    phi = self._basis_vec_1d(vals[0])
                else:
                    out[i, group[0]] = vals[0]
                    out[i, group[1]] = vals[1]
                    phi = self._basis_vec_2d(vals[0], vals[1])

                if mode < s - 1:
                    cur = np.tensordot(cur, phi, axes=([0], [0]))

        return self.new_domain.inverse_compute_data(out)


# =========================================================
# PUBLIC WRAPPER
# =========================================================

class Tucker:
    """
    Wrapper:
    - s=4 singleton groups -> threshold-based or fixed-rank Tucker estimator
    - s=2 -> matrix soft-SVT
    - s=3 -> grouped tensor HOSVD
    """
    def __init__(
        self,
        n,
        X_train,
        max_iterate,
        ranks=None,
        groups=None,
        threshold=10,
        s4_mode="threshold",
        grid_size_2d=40,
        random_seed=123,
        gamma_s2=5.0
    ):
        dim = X_train.shape[1]

        if groups is None:
            groups = [[j] for j in range(dim)]

        self.groups = groups
        self.grid_size_2d = grid_size_2d
        self.random_seed = random_seed

        if groups == [[j] for j in range(dim)]:
            # s=4 singleton-group estimator
            if s4_mode == "threshold":
                self.model = LegacyTuckerThreshold(
                    n=n,
                    X_train=X_train,
                    max_iterate=max_iterate,
                    threshold=threshold
                )
            elif s4_mode == "ranks":
                if ranks is None:
                    raise ValueError("For s4_mode='ranks', you must provide ranks.")
                self.model = LegacyTuckerRanks(
                    n=n,
                    X_train=X_train,
                    max_iterate=max_iterate,
                    ranks=ranks
                )
            else:
                raise ValueError("s4_mode must be 'threshold' or 'ranks'.")

        elif len(groups) == 2:
            self.model = MatrixSoftSVT(
                n=n,
                X_train=X_train,
                groups=groups,
                gamma=gamma_s2
            )

        elif len(groups) >= 3:
            if ranks is None:
                raise ValueError("For s>=3 grouped tensor method, provide ranks.")
            self.model = TensorHOSVDGrouped(
                n=n,
                X_train=X_train,
                groups=groups,
                ranks=ranks
            )

        else:
            raise ValueError("Invalid grouping.")

    def predict(self, X_test):
        return self.model.predict(X_test)

    def sample(self, N_sample):
        if isinstance(self.model, MatrixSoftSVT):
            return self.model.sample(
                N_sample,
                grid_size_2d=self.grid_size_2d,
                random_seed=self.random_seed
            )
        if isinstance(self.model, TensorHOSVDGrouped):
            return self.model.sample(
                N_sample,
                grid_size_2d=self.grid_size_2d,
                random_seed=self.random_seed
            )
        return self.model.sample(N_sample)
