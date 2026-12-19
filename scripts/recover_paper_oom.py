"""Run rendering BA, coalescing large SH0 systems in bounded blocks."""
import sys
from pathlib import Path


def bounded_system(base, threshold=100_000_000, block_rows=16384):
    """Coalesce complete ray rows in blocks; retain one global matrix and CG solve."""
    import torch
    from scipy.sparse import csr_matrix

    class BoundedSystem(base):
        def __init__(self, rows, keys, coef, n, ridge):
            if rows.numel() < threshold or not len(rows):
                return super().__init__(rows, keys, coef, n, ridge)
            # DetailPhoto appends fine coefficients after coarse ones for each
            # 8192-ray batch. Rows can restart within a block, but a block must
            # never reappear after the next one has begun.
            drops = torch.nonzero(rows[1:] < rows[:-1]).flatten()
            if drops.numel() and not torch.equal(
                rows[drops] // block_rows, rows[drops + 1] // block_rows
            ):
                return super().__init__(rows, keys, coef, n, ridge)
            counts = torch.bincount(rows, minlength=n)
            cuts = [0] + counts.cumsum(0)[block_rows - 1 : n - 1 : block_rows].tolist() + [len(rows)]
            del drops, counts
            self.ridge = ridge
            # Flat SH0 keys are compact corner IDs. Sorting every ray entry to
            # get the inverse map can exceed GPU memory before blocking starts.
            # Enumerate the used IDs in ascending order and map one block at
            # a time, preserving the column numbering of torch.unique.
            keys = keys.reshape(-1)
            low, high = torch.aminmax(keys)
            if low.item() >= 0 and high.item() < 64_000_000:
                used = torch.zeros(int(high) + 1, dtype=torch.bool, device=keys.device)
                used.index_fill_(0, keys, True)
                self.keys = torch.nonzero(used).flatten()
                lookup = torch.empty(len(used), dtype=torch.long, device=keys.device)
                lookup[self.keys] = torch.arange(len(self.keys), device=keys.device)
                del used
            else:
                # Sparse external IDs can have a large range. Merge sorted
                # block dictionaries instead of allocating by the largest ID.
                lookup = None
                self.keys = keys[:0]
                for chunk in keys.split(4_000_000):
                    self.keys = torch.unique(torch.cat((self.keys, chunk)))
            m = len(self.keys)
            print("Row-block sparse assembly", n, m, len(rows), flush=True)
            cols, values, pointers = [], [], [torch.zeros(1, dtype=torch.long)]
            nnz = 0
            for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                start = i * block_rows
                shape = (min(block_rows, n - start), m)
                idx = (
                    lookup[keys[lo:hi]]
                    if lookup is not None
                    else torch.searchsorted(self.keys, keys[lo:hi])
                )
                indices = torch.stack((rows[lo:hi] - start, idx))
                del idx
                block = torch.sparse_coo_tensor(indices, coef[lo:hi], shape).coalesce().to_sparse_csr()
                cols.append(block.col_indices().cpu())
                values.append(block.values().cpu())
                pointers.append(block.crow_indices()[1:].cpu() + nnz)
                nnz += block._nnz()
                del block, indices
            del lookup
            ptr, col, val = map(torch.cat, [pointers, cols, values])
            del pointers, cols, values
            device = coef.device
            a = csr_matrix((val.numpy(), col.numpy(), ptr.numpy()), shape=(n, m))
            at = a.transpose().tocsr()
            self.a = torch.sparse_csr_tensor(
                ptr.to(device), col.to(device), val.to(device), size=(n, m)
            )
            self.diag = coef.new_full((m,), ridge).index_add_(
                0, self.a.col_indices(), self.a.values().square()
            )
            self.at = torch.sparse_csr_tensor(
                torch.as_tensor(at.indptr, dtype=torch.long, device=device),
                torch.as_tensor(at.indices, dtype=torch.long, device=device),
                torch.as_tensor(at.data, device=device),
                size=(m, n),
            )

    return BoundedSystem


def worker(out):
    import src.corner_variable_projection as projection

    projection.CornerSystem = bounded_system(projection.CornerSystem)
    from src.corner_pipeline import main

    main(out)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("Expected --worker RUN")
    worker(Path(sys.argv[2]))
