"""OpenCourant solid animation frames from the centred copper wedge."""

from pathlib import Path
from struct import pack

import numpy as np
import pytest
from tests.solver.opencourant.fixtures import unpack_fixture

from structbench.solver.opencourant._files import animation_paths
from structbench.solver.opencourant.anim import _Reader, read_animation


@pytest.fixture
def wedge(tmp_path: Path) -> Path:
    return unpack_fixture("tied_wedge", tmp_path)


def test_animation_paths_only_regular_numbered_files(wedge: Path) -> None:
    expected = tuple(wedge / f"tied_wedgeA{i:03}" for i in range(1, 6))
    (wedge / "tied_wedgeA٠٠١").touch()
    extra = wedge / "tied_wedgeA099"
    extra.mkdir()
    assert animation_paths(wedge, "tied_wedge") == expected
    extra.rmdir()
    extra.symlink_to(expected[0])
    assert animation_paths(wedge, "tied_wedge") == expected


def test_animation_paths_literal_root_and_numeric_order(tmp_path: Path) -> None:
    for name in ("rod[1]A10", "rod[1]A2", "rod1A1", "rod[1]A", "rod[1]A3.txt"):
        (tmp_path / name).touch()
    assert animation_paths(tmp_path, "rod[1]") == (
        tmp_path / "rod[1]A2",
        tmp_path / "rod[1]A10",
    )


def test_negative_read_size() -> None:
    reader = _Reader(b"abc")
    with pytest.raises(ValueError):
        reader.take(-1)
    assert reader.take(3) == b"abc"


def test_field_name_padding(wedge: Path) -> None:
    path = wedge / "tied_wedgeA001"
    data = bytearray(path.read_bytes())
    data[6138:6219] = b"Speed ~\0".ljust(81, b" ")
    path.write_bytes(data)
    assert "Speed ~" in read_animation(path).vectors


def test_invalid_unused_nodal_field_name(wedge: Path) -> None:
    path = wedge / "tied_wedgeA001"
    data = bytearray(path.read_bytes())
    data[303:307] = pack(">i", 1)
    data[6138:6138] = b"Temperature\t".ljust(81, b"\0") + bytes(302 * 4)
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_animation(path)


@pytest.mark.parametrize("number", range(1, 6))
def test_solid_frame(wedge: Path, number: int) -> None:
    path = wedge / f"tied_wedgeA{number:03}"
    frame = read_animation(path)
    assert frame.time == (number - 1) * 2**-10
    assert (frame.node_id > 0).all()
    np.testing.assert_array_equal(np.sort(frame.node_id), np.arange(1, 298))
    assert frame.coords.shape == (297, 3)
    assert frame.vectors.keys() == {"Velocity", "Displacement", "Acceleration"}
    assert all(v.shape == frame.coords.shape for v in frame.vectors.values())

    np.testing.assert_array_equal(frame.element_id, np.arange(1, 129))
    assert frame.connectivity.shape == (128, 8)
    assert (
        0 <= frame.connectivity.min() <= frame.connectivity.max() < len(frame.node_id)
    )
    np.testing.assert_array_equal(
        frame.node_id[frame.connectivity[0]], [1, 2, 6, 1, 10, 11, 15, 10]
    )
    assert frame.alive.dtype == np.bool_
    assert frame.alive.shape == (128,) and frame.alive.all()
    assert frame.scalars.keys() == {"Plastic Strain", "Pressure", "Von Mises"}
    assert all(s.shape == (128,) for s in frame.scalars.values())
    assert frame.tensors.keys() == {"Stress"}
    assert frame.tensors["Stress"].shape == (128, 6)

    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError):
        read_animation(path)


def test_deformed_coordinates_and_fields(wedge: Path) -> None:
    frame = read_animation(wedge / "tied_wedgeA005")
    assert frame.coords[1, 0] == pytest.approx(1.4163527)
    assert frame.vectors["Displacement"][1, 0] == pytest.approx(0.16654311)
    assert frame.vectors["Velocity"][1, 0] == pytest.approx(50.340851)
    assert frame.vectors["Acceleration"][1, 0] == pytest.approx(-155558.34)
    assert frame.scalars["Plastic Strain"][0] == pytest.approx(0.23199128)
    assert frame.scalars["Pressure"][0] == pytest.approx(-1223.4730)
    assert frame.scalars["Von Mises"][0] == pytest.approx(315.99564)

    stress = frame.tensors["Stress"]
    # At mid-angle zero y is the hoop direction. Only zx carries large shear.
    assert np.abs(stress[:, 3:5]).max() < 1e-6
    assert np.abs(stress[:, 5]).max() == pytest.approx(129.6494)
    np.testing.assert_allclose(stress[0, :3], [1320.240, 1321.850, 1028.329], rtol=1e-6)


def test_display_node_before_model_nodes(wedge: Path) -> None:
    path = wedge / "tied_wedgeA005"
    original = read_animation(path)
    data = bytearray(path.read_bytes())
    # Move the last wall node to row zero in each node array and renumber both
    # the wall faces and the solids. The filtered model must be unchanged.
    for offset, width in [
        (347, 12),
        (4059, 6),
        (6381, 12),
        (10005, 12),
        (13629, 12),
        (17253, 4),
    ]:
        rows = np.frombuffer(data, f"V{width}", 302, offset)
        rows[:] = np.roll(rows, 1)
    for offset, count in [(3971, 8), (18497, 128 * 8)]:
        indices = np.frombuffer(data, ">i4", count, offset)
        indices[:] = (indices + 1) % 302
    path.write_bytes(data)

    frame = read_animation(path)
    np.testing.assert_array_equal(frame.node_id, original.node_id)
    np.testing.assert_array_equal(frame.coords, original.coords)
    np.testing.assert_array_equal(frame.connectivity, original.connectivity)
    for name, values in original.vectors.items():
        np.testing.assert_array_equal(frame.vectors[name], values)


@pytest.mark.parametrize("end", [0, 3, 320, 4000, 11000, 19000, 24500, -434, -300, -1])
def test_truncated_frame(wedge: Path, end: int) -> None:
    path = wedge / "tied_wedgeA001"
    path.write_bytes(path.read_bytes()[:end])
    with pytest.raises(ValueError):
        read_animation(path)


@pytest.mark.parametrize(
    ("offset", "replacement"),
    [
        (0, pack(">i", 21549)),  # wrong magic
        (4, pack(">f", -1.0)),  # negative time
        (4, pack(">f", np.nan)),
        (263, pack(">i", 1)),  # 1D elements
        (291, pack(">i", -1)),  # negative node count
        (347, pack(">f", np.nan)),  # coordinate
        (6138, b"\xff\xfe"),  # non-ASCII vector name
        (6139, b"\x00"),  # embedded NUL
        (6381, pack(">f", np.inf)),  # vector
        (17253, pack(">i", 2)),  # duplicate positive node id
        (18461, pack(">i", 1)),  # shell instead of display face
        (18497, pack(">i", -1)),  # negative index
        (18497, pack(">i", 302)),  # past last node
        (18497, pack(">i", 297)),  # display node
        (22775, b"\x01"),  # control character in scalar name
        (23018, pack(">f", -np.inf)),  # solid scalar
        (24554, b"\x7f"),  # DEL in tensor name
        (24635, pack(">f", np.nan)),  # solid tensor
        (27707, pack(">i", -1)),  # negative element id
        (27707, pack(">i", 0)),  # zero element id
        (27707, pack(">i", 2)),  # duplicate element id
        (28231, pack(">i", 0)),  # inconsistent hierarchy length
    ],
)
def test_corrupt_frame(wedge: Path, offset: int, replacement: bytes) -> None:
    path = wedge / "tied_wedgeA001"
    data = bytearray(path.read_bytes())
    data[offset : offset + len(replacement)] = replacement
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_animation(path)
