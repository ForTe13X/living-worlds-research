"""Procedural weathering in metres. Use only on stationary set geometry."""

from __future__ import annotations

from pxr import Sdf, UsdShade

T = Sdf.ValueTypeNames


class Network:
    """MaterialX operations inside an existing OpenPBR material."""

    def __init__(self, stage, finish):
        self.stage = stage
        self.path = (finish if finish.startswith("/") else "/Looks/" + finish) + "/"
        self.surface = UsdShade.Shader.Get(stage, self.path + "surface")
        self.pigment = UsdShade.Shader.Get(stage, self.path + "pigment").GetOutput("out")

    def node(self, name, op, kind, **args):
        node = UsdShade.Shader.Define(self.stage, self.path + name)
        node.CreateIdAttr("ND_" + op)
        for param, value in args.items():
            if isinstance(value, UsdShade.Output):
                port = node.CreateInput(param, value.GetTypeName())
                if not port.ConnectToSource(value):
                    raise ValueError(f"Cannot connect {port.GetFullName()}")
            else:
                dtype = {int: T.Int, str: T.String, float: T.Float}[type(value)]
                node.CreateInput(param, dtype).Set(value)
        return node.CreateOutput("out", kind)

    def grain(self, scale, stain, scatter):
        """Fractal variation of the vertex paint and abrasion of the polish."""
        node = self.node
        world = node("Place", "position_vector3", T.Vector3f, space="world")
        pos = node("Grain", "multiply_vector3FA", T.Vector3f, in1=world, in2=float(scale))
        f = node(
            "Fleck", "fractal3d_float", T.Float, position=pos, amplitude=stain, octaves=3, diminish=0.48
        )
        value = node("Value", "add_float", T.Float, in1=f, in2=1.0)
        value = node("Range", "clamp_float", T.Float, **{"in": value}, low=0.24, high=2.05)
        patina = node("Veins", "multiply_color3FA", T.Color3f, in1=self.pigment, in2=value)
        self.surface.GetInput("base_color").ConnectToSource(patina)
        emission = self.surface.GetInput("emission_color")
        if emission:
            emission.ConnectToSource(patina)
        if not scatter:
            return
        n = node("Normal", "normal_vector3", T.Vector3f, space="world")
        grain = node("Tooth", "noise3d_vector3FA", T.Vector3f, position=pos, amplitude=scatter)
        total = node("Chip", "add_vector3", T.Vector3f, in1=n, in2=grain)
        normal = node("Polish", "normalize_vector3", T.Vector3f, **{"in": total})
        self.surface.CreateInput("geometry_normal", T.Vector3f).ConnectToSource(normal)


def weather(stage):
    for name, size, amount, surface in (
        ("WetBasalt", 63, 1.31, 0.093),
        ("RimStone", 86, 1.41, 0.52),
        ("Granite", 37, 1.02, 0.24),
        ("Clay", 26, 0.66, 0.15),
        ("Plaster", 4, 0.284, 0.035),
        ("Lacquer", 43, 0.36, 0.083),
        ("Cedar", 19, 0.67, 0.14),
        ("Bark", 51, 1.28, 0.39),
        ("Andon", 45, 0.54, 0.0),
        ("Lattice", 21, 0.41, 0.0),
        ("Needles", 8, 1.25, 0.0),
    ):
        Network(stage, name).grain(size, amount, surface)
