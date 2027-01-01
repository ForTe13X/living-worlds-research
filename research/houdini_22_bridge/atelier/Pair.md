# Le sourire · exchange model

Load `Le-Sourire.glb`, choose the Sitting camera and repeat the **Le sourire** clip. At 24 fps the two women trade a smile over 96 frames. The key at four seconds returns to the opening pose. Exclude that duplicate endpoint when rendering a loop.

The Reader wears her hair loose. The Conjuror wears a fedora. Each has her own 104 joints and facial weights. They share the same skinned face and wardrobe mesh buffers. To move one player, transform her named armature parent. Leave the skinned mesh nodes at the scene root. Duplicate a shared mesh before editing the shape of only one character.

The Hero version uses the film topology and 8K complexion maps. Stage uses lighter geometry and 2K maps. Both are portable material approximations with tessellated curves. Provide your own lights and surroundings. The Houdini stage carries the studio wall, physical lights and shutter.

The camera opens on the native composition. Its fixed glTF field of view corresponds to frame 1. For the film's gentle push, interpolate the 97 values in the camera's `extras.focalLength` at 24 fps. Multiply the initial camera zoom by each value divided by the first. The native shot carries this animation directly.

## Rehearse the shot

Build the player next to the shoot directory. Point `--modules` at a local node_modules containing Three and esbuild. Choose the Stage export for a smaller player. Before the print is ready this writes a self-contained Layout.html. A completed take opens on a wipe between the film and the rig.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Rehearsal" continuity --take "E:/Takes/Smile" --ensemble "E:/Takes/Pair" --modules "E:/Takes/node_modules"
```

Open the player at `#frame=32` to inspect the second blink. The role menu isolates a face. Select a point and use **Follow** to track an iris, cheek, lip corner or front tooth as the smile moves. **Orbit 3D** restores both players. The reported pixel error compares the projected GLB features with their posed USD vertices at that frame.

Keep the included license and notices with the model.
