"""Small USD writer shared by the live Solaris layers and the batch renderer."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from .forms import gradient_normals, quad_grid, tint

T = Sdf.ValueTypeNames


def _vec(data):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data, np.float32).reshape(-1, 3))


def _integers(data):
    return Vt.IntArray.FromNumpy(np.ascontiguousarray(data, np.int32).ravel())


def surface(
    stage, name, color=None, roughness=0.6, specular=0.32, metal=0.0, glow=0.0, coat=0.0, weight=1.0
):
    """A MaterialX OpenPBR finish, optionally reading painted geometric pigment."""
    path = "/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    bsdf = UsdShade.Shader.Define(stage, path + "/surface")
    bsdf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    for key, val in (
        ("base_weight", weight),
        ("base_metalness", metal),
        ("specular_weight", specular),
        ("specular_roughness", roughness),
        ("coat_weight", coat),
        ("coat_roughness", 0.2),
        ("emission_luminance", glow),
    ):
        bsdf.CreateInput(key, T.Float).Set(float(val))
    if color is None:
        paint = UsdShade.Shader.Define(stage, path + "/pigment")
        paint.CreateIdAttr("ND_geompropvalue_color3")
        paint.CreateInput("geomprop", T.String).Set("displayColor")
        paint.CreateInput("default", T.Color3f).Set(Gf.Vec3f(1.0, 0.0, 1.0))
        paint.CreateOutput("out", T.Color3f)
    for prop in ["base_color", "emission_color"] if glow else ["base_color"]:
        port = bsdf.CreateInput(prop, T.Color3f)
        if color is None:
            port.ConnectToSource(paint.ConnectableAPI(), "out")
        else:
            port.Set(Gf.Vec3f(*tint(color)))
    bsdf.CreateOutput("out", T.Token)
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(bsdf.ConnectableAPI(), "out")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def light(stage, name, position, target, radius, intensity, color):
    source = UsdLux.DiskLight.Define(stage, "/Lights/" + name)
    source.CreateRadiusAttr(radius)
    source.CreateIntensityAttr(intensity)
    source.CreateColorAttr(Gf.Vec3f(*color))
    xf = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 1, 0))
    source.AddTransformOp().Set(xf.GetInverse())
    return source


def skylight(stage, rgb, intensity):
    dome = UsdLux.DomeLight.Define(stage, "/Lights/Sky")
    dome.CreateColorAttr(Gf.Vec3f(*rgb))
    dome.CreateIntensityAttr(intensity)
    return dome


def camera(
    stage,
    name,
    position,
    target,
    lens=65.0,
    aperture=36.0,
    aspect=16 / 9,
    focus=3.0,
    fstop=0.0,
    frame=None,
    *,
    up=(0, 1, 0),
):
    """USD focal length and aperture use tenths of a scene unit. All stages use metres."""
    path = "/Cameras/" + name
    c = UsdGeom.Camera.Define(stage, path)
    t = Usd.TimeCode.Default() if frame is None else Usd.TimeCode(frame)
    c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 200.0))
    c.GetHorizontalApertureAttr().Set(aperture * 0.01)
    c.GetVerticalApertureAttr().Set(aperture * 0.01 / aspect)
    c.GetFocalLengthAttr().Set(lens * 0.01, t)
    c.GetFocusDistanceAttr().Set(float(focus), t)
    c.GetFStopAttr().Set(float(fstop), t)
    xf = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(*up))
    ops = c.GetOrderedXformOps()
    (ops[0] if ops else c.AddTransformOp()).Set(xf.GetInverse(), t)
    return c


class Drawing:
    """One local frame for a collection of surfaces and tapered curves."""

    def __init__(self, stage, root, scale=1.0, matrix=None, offset=None, deformation=None):
        self.stage = stage
        self.root = root
        self.scale = scale
        self.deformation = deformation
        self.matrix = np.eye(3) if matrix is None else matrix
        self.offset = np.zeros(3) if offset is None else offset

    def rigid(self):
        """The same local frame for bones unaffected by skin deformation."""
        return Drawing(self.stage, self.root, self.scale, self.matrix, self.offset)

    def world(self, p):
        p = np.asarray(p)
        if self.deformation:
            p = self.deformation[0](p)
        return (p @ self.matrix.T + self.offset) * self.scale

    def _paint(self, obj, p, material, colors, interpolation="vertex", pad=0.0):
        obj.CreatePointsAttr(_vec(p))
        pts = p.reshape(-1, 3)
        obj.CreateExtentAttr(_vec([pts.min(axis=0) - pad, pts.max(axis=0) + pad]))
        if colors is not None:
            colors = np.asarray(colors)
            if colors.ndim == 1:
                interpolation = "constant"
            elif interpolation == "vertex":
                colors = np.broadcast_to(colors, p.shape)
            obj.CreateDisplayColorPrimvar(interpolation).Set(_vec(np.maximum(0.0, colors)))
        mat = UsdShade.Material.Get(self.stage, "/Looks/" + material)
        if not mat:
            raise KeyError(material)
        bind(obj.GetPrim(), mat)
        return obj

    def mesh(self, name, points, faces, material, colors=None, normals=None, interpolation="vertex"):
        geom = UsdGeom.Mesh.Define(self.stage, self.root + "/" + name)
        geom.CreateSubdivisionSchemeAttr("none")
        geom.CreateDoubleSidedAttr(True)
        geom.CreateFaceVertexCountsAttr(_integers(np.full(len(faces), faces.shape[1], np.int32)))
        geom.CreateFaceVertexIndicesAttr(_integers(faces))
        if normals is not None:
            if self.deformation:
                normals = self.deformation[1](points, normals)
            geom.CreateNormalsAttr(_vec(normals @ self.matrix.T))
            geom.SetNormalsInterpolation("vertex")
        return self._paint(geom, self.world(points), material, colors, interpolation)

    def grid(self, name, points, material, colors=None, wrap=False, flip=False, smooth=True, keep=None):
        faces = quad_grid(points.shape[:2], wrap)
        if keep is not None:
            faces = faces[keep.ravel()]
        normals = gradient_normals(points, wrap) if smooth else None
        if flip:
            faces = faces[:, ::-1]
            if normals is not None:
                normals *= -1.0
        return self.mesh(name, points, faces, material, colors, normals)

    def lines(self, name, strokes, widths, material, colors=None):
        curves = UsdGeom.BasisCurves.Define(self.stage, self.root + "/" + name)
        curves.CreateTypeAttr("linear")
        curves.CreateWrapAttr("nonperiodic")
        curves.CreateCurveVertexCountsAttr(_integers(np.full(len(strokes), strokes.shape[1])))
        widths = np.asarray(widths) * self.scale
        if widths.ndim == 0:
            interp = "constant"
        else:
            widths = np.broadcast_to(widths, strokes.shape[:2])
            interp = "vertex"
        curves.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(widths, np.float32).ravel()))
        curves.SetWidthsInterpolation(interp)
        return self._paint(curves, self.world(strokes), material, colors, pad=float(np.max(widths)))
