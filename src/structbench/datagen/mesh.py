"""Structured meshes a dataset's ``mesh`` hook returns, for any solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class MeshLike(Protocol):
    """What the stages read from a mesh: labels, coordinates, connectivity."""

    @property
    def node_labels(self) -> NDArray[np.int64]: ...

    @property
    def coords(self) -> NDArray[np.float64]: ...

    @property
    def element_labels(self) -> NDArray[np.int64]: ...

    @property
    def connectivity(self) -> NDArray[np.int64]: ...


@dataclass(frozen=True)
class QuadMesh:
    """A structured ``nx`` x ``ny`` grid of 4-node quads, labels from 1.

    Node ``(i, j)`` is ``1 + i + j (nx + 1)``; element ``(i, j)`` is
    ``1 + i + j nx``; connectivity is counterclockwise from the lower-left
    node, so face S1 is the element's lower edge and S2 its right edge.
    """

    nx: int
    ny: int
    node_labels: NDArray[np.int64]
    coords: NDArray[np.float64]
    element_labels: NDArray[np.int64]
    connectivity: NDArray[np.int64]

    def node(self, i: int, j: int) -> int:
        return 1 + i + j * (self.nx + 1)

    def element(self, i: int, j: int) -> int:
        return 1 + i + j * self.nx

    def centroids(self) -> NDArray[np.float64]:
        """``(n_elements, 2)`` element centroids."""
        return self.coords[self.connectivity - 1].mean(axis=1)


def structured_quad_mesh(
    nx: int, ny: int, x0: float, x1: float, y0: float, y1: float
) -> QuadMesh:
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny)))
    row = nx + 1
    connectivity = np.column_stack(
        [1 + i + j * row, 2 + i + j * row, 2 + i + (j + 1) * row, 1 + i + (j + 1) * row]
    ).astype(np.int64)
    return QuadMesh(
        nx,
        ny,
        np.arange(1, row * (ny + 1) + 1, dtype=np.int64),
        coords.astype(np.float64),
        np.arange(1, nx * ny + 1, dtype=np.int64),
        connectivity,
    )
