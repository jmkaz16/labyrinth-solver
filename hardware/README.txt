HARDWARE - 3D models of the labyrinth solver
============================================

hardware/
|-- README.txt
|-- maze/                            Designed by the team
|   `-- LABERYNTH.stl                Maze board, 223 x 231 x 25 mm
|-- stewart_platform/                By JorgeMDN, see "Credits"
|   |-- MDN.SP_Foot.stl              Foot
|   |-- MDN.SP_Foot_Cap.stl          Cap of the foot
|   |-- MDN.SP_Base.stl              Base that holds the six servos
|   |-- MDN.SP_Platform_Plate.stl    Moving plate, with openings
|   `-- MDN.SP_Platform_Plate_SOLID.stl  Moving plate, solid version
`-- assembly/
    `-- platform.glb                 Full platform with the maze, as shown in the GUI

STL units are millimetres. The GLB is in metres.

platform.glb
------------
Copy of solver/ui/web/models/platform.glb, which is the file the GUI loads (do not move that one).
It is made from the STL files of this folder; servos, horns and rods are simplified shapes.
If an STL changes, run from the root of the repository:

    python tools/build_platform_glb.py --maze hardware/maze/LABERYNTH.stl --stewart hardware/stewart_platform

and copy the new file here.

Credits
-------
stewart_platform/: "6DOF Stewart Platform [MDN.SP]" by JorgeMDN
    https://www.thingiverse.com/thing:4806642
    Licence: Creative Commons Attribution - NonCommercial - ShareAlike 4.0 (CC BY-NC-SA 4.0)
    https://creativecommons.org/licenses/by-nc-sa/4.0/
    The models are not modified. Only the file of the solid plate was renamed. The manual
    controller of the original design is not included because it is not used.
assembly/platform.glb includes those parts, recoloured and assembled with our maze, so it is
shared under the same licence.
