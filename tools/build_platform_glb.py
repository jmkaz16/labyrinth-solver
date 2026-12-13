"""Builds the 3D model of the GUI (solver/ui/web/models/platform.glb) from the CAD files.

    pip install trimesh scipy
    python tools/build_platform_glb.py --maze LABERYNTH.stl --stewart "6DOF Stewart Platform/files"

The printed parts (foot, base, plate, maze) are the real STL files. There is no CAD of the servos,
horns and rods, so they are modelled here with simple shapes. Only needed if the CAD changes.

Scene axes (glTF, metres): X = right of the camera image, Y = up, Z = bottom of the image (door d).
Nodes moved by the GUI (js/scene.js): platform, horn_1..6, rod_1..6.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import box, cylinder, icosphere
from trimesh.transformations import rotation_matrix as rot, translation_matrix as tr

OUT = Path(__file__).resolve().parents[1] / "solver" / "ui" / "web" / "models" / "platform.glb"
CAD_Z0, CAD_Y0 = -47.57, 78.9        # axis and ground of the Stewart CAD (mm)
JOINT_Y, HORN_Y = 195.0, 95.0        # plate ball joints and servo shafts, platform at home (mm)
HORN_R, HORN_L = 62.0, 16.0          # radius of the horn plane and horn length (js/scene.js too)
SERVO_DEG = [300, 0, 60, 120, 180, 240]      # servo 1..6 around the base, see horn_frame()
SIDE = [-1, 1, -1, 1, -1, 1]                 # side of the horn
RED, DEEP, INK, ROSE = (210, 48, 30), (166, 36, 26), (58, 40, 35), (235, 180, 170)
WHITE, BLUE, STEEL, CREAM = (250, 246, 240), (45, 52, 110), (200, 192, 186), (239, 225, 211)


def paint(mesh, rgb, metal=0.0, rough=0.6, angle=0.5):
    mesh = trimesh.graph.smooth_shade(mesh, angle=angle)
    linear = [int(round(255 * (c / 255) ** 2.2)) for c in rgb]
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*linear, 255], metallicFactor=metal, roughnessFactor=rough, doubleSided=True))
    return mesh


def horn_frame(i):
    """Servo i: X = side of the horn at home, Y = up, origin at the servo shaft. Returns also the
    mirror for the parts drawn with Z = outwards (Z is inwards in half of the servos)."""
    a = np.radians(SERVO_DEG[i])
    out = np.array([-np.cos(a), 0, np.sin(a)])
    side = SIDE[i] * np.array([np.sin(a), 0, np.cos(a)])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = side, [0, 1, 0], np.cross(side, [0, 1, 0])
    T[:3, 3] = out * HORN_R + [0, HORN_Y, 0]
    return T, np.diag([1, 1, 1 if T[:3, 2] @ out > 0 else -1, 1.0])


def stewart_part(folder, name, turn_deg):
    m = trimesh.load(Path(folder) / name)
    m.apply_transform(tr([0, CAD_Y0, -CAD_Z0]))
    m.apply_transform(rot(np.radians(-turn_deg), [0, 1, 0]))
    return m


def maze_parts(path):
    """White body, red tops of the maze walls and blue tops of the outer wall."""
    m = trimesh.load(path)
    m.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]))
    (x0, y0, z0), (x1, y1, z1) = m.bounds
    c, up = m.triangles_center, m.face_normals[:, 1] > 0.9
    m.apply_translation([-(x0 + x1) / 2, -y0, -(z0 + z1) / 2])
    top = up & (c[:, 1] > 5)                                    # not the floor
    maze = (c[:, 0] > x1 - 201.5) & (c[:, 2] > -95.5) & (c[:, 2] < 92.5)
    return {"maze_body": (m.submesh([~top], append=True), WHITE),
            "maze_red": (m.submesh([top & maze], append=True), RED),
            "maze_blue": (m.submesh([top & ~maze], append=True), BLUE)}


def main():
    ap = argparse.ArgumentParser(description="CAD -> platform.glb")
    ap.add_argument("--maze", required=True, help="LABERYNTH.stl")
    ap.add_argument("--stewart", required=True, help="folder with the MDN.SP_*.stl files")
    args = ap.parse_args()
    scene = trimesh.Scene()

    def add(name, mesh, T=None, parent=None, scale=0.001):
        mesh = mesh.copy()
        mesh.apply_scale(scale)
        T = np.eye(4) if T is None else np.array(T, dtype=float)
        T[:3, 3] *= scale
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=T, parent_node_name=parent)

    add("foot", paint(stewart_part(args.stewart, "MDN.SP_Foot.stl", 0), RED))
    add("foot_cap", paint(stewart_part(args.stewart, "MDN.SP_Foot_Cap.stl", 0), INK))
    add("base", paint(stewart_part(args.stewart, "MDN.SP_Base.stl", 30), INK))
    for i in range(6):
        T, mirror = horn_frame(i)
        body = trimesh.util.concatenate([
            box((20, 41, 34), tr([0, -13, -29])), box((19, 54, 2.6), tr([0, -13, -19])),
            cylinder(6, 5, transform=tr([0, 0, -10]))])
        body.apply_transform(mirror)
        add(f"servo_{i + 1}", paint(body, (43, 27, 23), rough=0.45), T)
        horn = trimesh.util.concatenate([
            cylinder(4.5, 8, transform=tr([0, 0, -4])),
            box((HORN_L, 5, 2.4), tr([HORN_L / 2, 0, 0])),
            cylinder(2.6, 2.4, transform=tr([HORN_L, 0, 0]))])
        horn.apply_transform(mirror)
        add(f"horn_{i + 1}", paint(horn, CREAM, rough=0.4), T)
        # unit rod along +Y (scaled to its length in the GUI), with fixed-size ends
        T[:3, :3] = np.eye(3)
        rod = cylinder(2.0, 1000, transform=tr([0, 500, 0]) @ rot(np.pi / 2, [1, 0, 0]))
        add(f"rod_{i + 1}", paint(rod, STEEL, metal=0.7, rough=0.3), T)
        for end in ("a", "b"):
            add(f"ball_{i + 1}{end}", paint(icosphere(2, 4.2), DEEP, metal=0.2, rough=0.35), T)

    scene.graph.update(frame_to="platform", frame_from=scene.graph.base_frame,
                       matrix=tr([0, JOINT_Y / 1000, 0]))
    plate = stewart_part(args.stewart, "MDN.SP_Platform_Plate.stl", 83)
    plate.apply_translation([0, -JOINT_Y, 0])
    top = plate.bounds[1][1]
    add("plate", paint(plate, ROSE), parent="platform")
    for name, (mesh, rgb) in maze_parts(args.maze).items():
        mesh.apply_translation([0, top, 0])
        add(name, paint(mesh, rgb, angle=0.2), parent="platform")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(scene.export(file_type="glb"))
    print(f"{OUT}  {OUT.stat().st_size / 1e6:.2f} MB, plate top {top + JOINT_Y:.1f} mm")


if __name__ == "__main__":
    main()
