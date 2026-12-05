"""Generate the printable Deckhand stand and optional microphone saddle, in mm."""

import argparse
from math import cos, radians, sin, tan
from pathlib import Path

from manifold3d import CrossSection, Manifold
import numpy as np
import trimesh


def plate(x, y, width, depth, radius=0):
    """XY rounded rectangle, lower-left origin."""
    if radius:
        return (CrossSection.square((width - 2 * radius, depth - 2 * radius))
                .offset(radius, circular_segments=32).translate((x + radius, y + radius)))
    return CrossSection.square((width, depth)).translate((x, y))


def strap_passages(part, left, right, y, height):
    """Make two 2.8 x 5 mm slots and relieve the underside for a 4 mm cable tie."""
    for x in (left, right):
        slot = plate(x - 1.4, y - 2.5, 2.8, 5.0, 0.5)
        part -= slot.extrude(height + 2).translate((0, 0, -1))
    tunnel = plate(left - 1.4, y - 2.8, right - left + 2.8, 5.6)
    return part - tunnel.extrude(2.6).translate((0, 0, -0.8))


def cradle(width, depth, clearance, angle, rail, stop):
    tilt = radians(angle)
    margin = 7
    wing = 18
    inside_w = width + 2 * clearance
    inside_d = (depth + 2 * clearance) * cos(tilt)
    outer_w = inside_w + 2 * margin
    outer_d = inside_d + 2 * margin
    front_height = 4.8
    high = front_height + outer_d * tan(tilt) + stop + 2

    def wedge(outline, extra_height=0):
        normal = (0.0, sin(tilt), -cos(tilt))
        offset = -(front_height + extra_height) * cos(tilt)
        return outline.extrude(high).trim_by_plane(normal, offset)

    outside = plate(0, 0, outer_w + wing, outer_d, 4)
    vent = plate(margin + rail, margin + rail,
                 inside_w - 2 * rail, inside_d - 2 * rail, 5)
    part = wedge(outside - vent)

    lip = 3
    stop_run = 11
    for x in (margin, margin + inside_w):
        left = x - lip if x == margin else x
        for y in (margin, margin + inside_d):
            front = y - lip if y == margin else y
            along_x = x - lip if x == margin else x - stop_run
            along_y = y - lip if y == margin else y - stop_run
            stops = (plate(along_x, front, stop_run + lip, lip, 0.6)
                     + plate(left, along_y, lip, stop_run + lip, 0.6))
            part += wedge(stops, stop)

    for y in (0.25 * outer_d, 0.75 * outer_d):
        part = strap_passages(part, outer_w + 4, outer_w + wing - 4, y, high)
    return part


def mic_saddle(diameter):
    radius = diameter / 2 + 0.6
    width = 2 * radius + 22
    depth = 38
    height = 0.62 * radius + 5
    seat_center_z = radius + 5
    base = plate(0, 0, width, depth, 3).extrude(height)
    bore = (Manifold.cylinder(depth + 2, radius, circular_segments=72)
            .rotate((-90, 0, 0)).translate((width / 2, -1, seat_center_z)))
    return strap_passages(base - bore, 5, width - 5, depth / 2, height)


def export(part, target):
    if part.status().name != "NoError" or len(part.decompose()) != 1:
        raise RuntimeError(f"{target.name} is not one printable solid")
    mesh = part.to_mesh()
    mesh = trimesh.Trimesh(vertices=mesh.vert_properties[:, :3], faces=mesh.tri_verts)
    mesh.export(target)
    checked = trimesh.load_mesh(target, process=True)
    if not checked.is_volume or checked.body_count != 1 or not checked.is_watertight:
        raise RuntimeError(f"{target.name} failed the saved-mesh geometry checks")
    if not np.isclose(checked.bounds[0, 2], 0.0, atol=1e-5):
        raise RuntimeError(f"{target.name} has no flat-bed origin")
    dims = " × ".join(f"{n:.2f}" for n in checked.extents)
    print(f"{target.name}  |  {dims} mm  |  {checked.volume / 1000:.2f} cm³  |  "
          f"{len(checked.faces)} faces  |  one closed oriented solid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=float, default=103, help="device envelope across its port face (mm)")
    parser.add_argument("--depth", type=float, default=90.5, help="device envelope front to back (mm)")
    parser.add_argument("--gap", type=float, default=1.5, help="horizontal clearance per side (mm)")
    parser.add_argument("--angle", type=float, default=6, help="device pitch above the table (degrees)")
    parser.add_argument("--rail", type=float, default=18, help="width of support inside pocket edges (mm)")
    parser.add_argument("--stop", type=float, default=4, help="corner stop height above the seat (mm)")
    parser.add_argument("--mic-diameter", type=float, default=24, help="round microphone body diameter (mm)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if not (45 <= args.width <= 250 and 45 <= args.depth <= 250
            and 0.4 <= args.gap <= 5 and 0 <= args.angle <= 15
            and 5 <= args.rail <= (min(args.width, args.depth * cos(radians(args.angle))) - 12) / 2
            and 2 <= args.stop <= 10 and 8 <= args.mic_diameter <= 45):
        parser.error("Check the device, clearance, pitch, rail width, stop, and microphone dimensions.")
    args.out.mkdir(parents=True, exist_ok=True)
    export(cradle(args.width, args.depth, args.gap, args.angle, args.rail, args.stop),
           args.out / "jetson-cradle.stl")
    export(mic_saddle(args.mic_diameter), args.out / "microphone-saddle.stl")


if __name__ == "__main__":
    main()
