"""Build editable, self-contained Houdini studies. Invoke using ordinary Python."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from atelier import take
from env_and_lock import (
    DEFAULT_GPU_LOCK_PATH,
    acquire_rtx4090_lock,
    build_off_c_env,
    discover_hfs,
    houdini_bin,
)


def arguments(argv=None):
    from showcases.muse_cut import SURFACES

    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--hfs", type=Path)
    root.add_argument("--out-dir", type=Path, required=True)
    root.add_argument("--temp-root", type=Path, help="Reusable local Houdini caches")
    studies = root.add_subparsers(required=True, dest="study")
    avatar = studies.add_parser(
        "avatar", help="Publish Rebel Muse as a reusable Solaris and KineFX character"
    )
    actor = avatar.add_mutually_exclusive_group(required=True)
    actor.add_argument("--rig", type=Path, help="Solved anny_loco_v5_skeleton.npz or its parent")
    actor.add_argument("--refit", type=Path, help="Rebuild a character from an existing Muse component")
    exchange = avatar.add_mutually_exclusive_group()
    exchange.add_argument("--no-glb", action="store_true", help="Skip the two standalone glTF exports")
    exchange.add_argument(
        "--hero-glb",
        action="store_true",
        help="Export both standalone glTFs with the Hero geometry. The fitting room keeps Stage.",
    )
    avatar.add_argument(
        "--skin-size",
        type=int,
        choices=(2048, 4096, 8192),
        default=2048,
        help="Width and height of the standalone glTF skin maps. The interactive viewer keeps 2K.",
    )
    avatar.add_argument(
        "--modules",
        type=Path,
        help="Include an offline viewer using a node_modules containing Three and esbuild",
    )
    avatar.add_argument(
        "--painting", type=Path, help="Optional 1024 by 1536 standing and stride study for the viewer"
    )
    repertoire = studies.add_parser("repertoire", help="Collect six reusable Hero performances on one rig")
    repertoire.add_argument("--avatar", required=True, type=Path, help="Same release as all four shots")
    repertoire.add_argument(
        "--prints", action="store_true", help="Render six 1536 × 1920 character studies"
    )
    repertoire.add_argument(
        "--optix-only", action="store_true", help="Use only OptiX when printing the studies"
    )
    for key in ("poste", "signet", "passante", "miroir"):
        repertoire.add_argument(
            f"--{key}", required=True, type=Path, help="Houdini shoot folder or its release"
        )
    component = studies.add_parser(
        "component", help="Pack the fitted character and performances into one USDZ"
    )
    component.add_argument("--repertoire", required=True, type=Path, help="Published Studio performances")
    component.add_argument(
        "--doublure", type=Path, help="Recast the optional La doublure stage with this one character"
    )
    component.add_argument(
        "--close-up", action="store_true", help="Offer the close-up sculpt alongside the filmed finish"
    )
    component.add_argument(
        "--tailored",
        action="store_true",
        help="Include the close-up sculpt, combed Hero hair and the fitted tie",
    )
    passage = studies.add_parser(
        "passage", help="Carry L'heure bleue, its arcade and tracking camera into one GLB"
    )
    passage.add_argument("--bleue", type=Path, required=True, help="Sealed L'heure bleue shot or delivery")
    passage.add_argument("--stage", action="store_true", help="Use the Stage body and 2K skin maps")
    pair = studies.add_parser("pair", help="Export Le sourire with both animated characters in one GLB")
    pair.add_argument("--smile", type=Path, required=True, help="Sealed Le sourire shot or delivery")
    pair.add_argument("--stage", action="store_true", help="Use the lighter Stage bodies and 2K skin maps")
    players = studies.add_parser("cast", help="Fit a v3 role sheet to one portable Studio ensemble")
    players.add_argument(
        "--component", type=Path, required=True, help="Tailored component with the fitted silk"
    )
    draw = players.add_mutually_exclusive_group(required=True)
    draw.add_argument("--roles", type=Path, help="Visual role sheet or v3 generator JSON")
    draw.add_argument("--generate", type=int, metavar="N", help="Draw N new fictional players")
    players.add_argument(
        "--modules", type=Path, help="Package an offline casting room with Three and esbuild"
    )
    players.add_argument("--reuse", type=Path, help="Reuse unchanged fittings from a published cast")
    players.add_argument("--select", nargs="+", metavar="ID", help="Fit just these role IDs, in order")
    players.add_argument("--seed", type=int, help="Reproduce a generated company (default 1974)")
    players.add_argument(
        "--glb",
        choices=("Stage", "Hero", "none"),
        default="Stage",
        help="Standalone walking character for each player",
    )
    players.add_argument(
        "--skin-size",
        type=int,
        choices=(2048, 4096, 8192),
        default=2048,
        help="Square complexion atlas for each glTF",
    )
    models = studies.add_parser(
        "cast-models", help="Export a verified company's existing performance without refitting it"
    )
    models.add_argument("--company", type=Path, required=True, help="Published native casting room")
    models.add_argument(
        "--stage",
        action="store_true",
        help="Use Stage geometry and default to 4K skin. Otherwise use Hero and 8K.",
    )
    models.add_argument("--reuse", type=Path, help="Reuse matching skin maps from an earlier export")
    models.add_argument("--skin-size", type=int, choices=(2048, 4096, 8192))
    models.add_argument("--modules", type=Path, help="Add offline viewing with Three.js and esbuild")
    theatre = studies.add_parser(
        "theatre", help="Export a set and one uncut camera move per fitted actor"
    )
    theatre.add_argument("--take", type=Path, required=True, help="Promenade take with shoot.json")
    theatre.add_argument(
        "--company", type=Path, nargs="+", required=True, help="One or more fitted companies"
    )
    retake = studies.add_parser("retake", help="Direct the packaged actor on the original 360-frame set")
    retake.add_argument(
        "--component", type=Path, required=True, help="Close-up component with La-Doublure.usdc"
    )
    ensemble = studies.add_parser("ensemble", help="Carry the Studio performances into animated Hero GLBs")
    models = ensemble.add_mutually_exclusive_group(required=True)
    models.add_argument("--avatar", type=Path, help="Original walking avatar with both GLBs")
    models.add_argument(
        "--component", type=Path, help="Packaged USDZ character with its performance library"
    )
    ensemble.add_argument("--repertoire", type=Path, help="Six roles on the original walking avatar")
    sculpture = studies.add_parser("sculpture", help="Inspect both turns with the full Hero model")
    sculpture.add_argument(
        "--avatar", required=True, type=Path, help="Fitted character used for both turns"
    )
    sculpture.add_argument(
        "--component", type=Path, help="Use a close-up or tailored edition of the same body"
    )
    sculpture.add_argument("--figure", required=True, type=Path, help="Full figure turntable")
    sculpture.add_argument("--hair", required=True, type=Path, help="Close-up turntable")
    sculpture.add_argument("--modules", required=True, type=Path, help="Node modules for the local viewer")
    sculpture.add_argument("--painting", type=Path, help="Optional figure painting for the comparison")
    fittings = studies.add_parser("fittings", help="Photograph two independent poses of the published Muse")
    measure = studies.add_parser("measure", help="Trace the dressed Muse in her camera without a render")
    measure.add_argument("--source", type=Path, required=True, help="Avatar, fitting or La passante take")
    measure.add_argument(
        "--view",
        choices=["full", "front", "turn"],
        help="Studio framing, defaulting to the selected fitting camera",
    )
    measure.add_argument("--masks", type=Path, help="Full-figure or selected portrait survey masks (.npz)")
    measure.add_argument("--stage", action="store_true", help="Use stage detail on an avatar")
    measure.add_argument("--frame", type=float, help="Time in La passante (1 to 144)")
    for studio in (avatar, fittings, measure):
        studio.add_argument(
            "--fit",
            nargs="+",
            metavar="DIAL=VALUE",
            help="Presets study or original, with overrides for headsize, rise, waist, back and longhem",
        )
    fittings.add_argument("--avatar", type=Path, required=True, help="Released Rebel Muse directory")
    fittings.add_argument("--painting", type=Path, help="Optional 1024 by 1536 study from that release")
    fittings.add_argument(
        "--view",
        choices=["full", "front", "turn"],
        default="full",
        help="Full figures or a head camera matched to the 3:4 portrait study",
    )
    fittings.add_argument("--width", type=int, default=1536, help="Width of the selected print")
    fittings.add_argument("--samples", type=int, default=176)
    fittings.add_argument("--threads", type=int, help="Maximum husk threads")
    fittings.add_argument("--stage", action="store_true", help="Use the lighter cast for blocking")
    fittings.add_argument("--cpu", action="store_true", help="Use Karma CPU, CPU denoising and CPU OpenCL")
    fittings.add_argument("--brush-rows", type=int, help="Brush grid height (full 2048, close-up 1024)")
    portrait = studies.add_parser("portrait", help="Sculpt, groom and paint the two sittings")
    portrait.add_argument("--view", choices=["both", "front", "turn"], default="both")
    portrait.add_argument("--samples", type=int, default=128)
    portrait.add_argument("--width", type=int, default=1536, help="Width of each 3:4 image")
    portrait.add_argument(
        "--modelling",
        type=float,
        default=1.0,
        help="Fine skin pigment. Set to 0 for a calibration baseline.",
    )
    portrait.add_argument(
        "--brow-sweep",
        type=float,
        default=1.0,
        help="Strength of the paired brow fit. Use 0 for an uncombed proof.",
    )
    portrait.add_argument(
        "--clay", action="store_true", help="Render the sculpt from another angle with a neutral finish"
    )
    portrait.add_argument(
        "--cast", action="store_true", help="Also render the live dental cast for each sitting"
    )
    survey = studies.add_parser(
        "survey", help="Measure two finished portraits against the supplied diptych"
    )
    survey.add_argument(
        "--portraits", required=True, type=Path, help="Parent of the front and turn studies"
    )
    survey.add_argument("--anchor", required=True, type=Path, help="Unchanged 1536 x 1024 anchor PNG")
    survey.add_argument("--samples", type=int, default=84, help="Samples per light and material probe")
    survey.add_argument("--data-only", action="store_true", help="Skip the standalone HTML inspector")
    tour = studies.add_parser("tour", help="Cut À ton tour from the seven finished performances")
    tour.add_argument("--sculpt", action="store_true", help="Open and close on the revised Le sourire take")
    fil = studies.add_parser("fil", help="Cut Le fil rouge from La verrière, Le papillon and Le relais")
    for edit, duration in ((tour, 33), (fil, 15)):
        edit.add_argument("--edition", type=Path, required=True, help="Folder of original film deliveries")
        edit.add_argument(
            "--emulsion",
            action="store_true",
            help="Reprint the cut with an editable Copernicus grade on the shared GPU",
        )
        edit.add_argument("--score", type=Path, help=f"Optional {duration}-second stereo 48 kHz WAV")
    dame = studies.add_parser("dame", help="Cut the park, bookmark and walk on one native timeline")
    for name in ("poste", "signet", "passante"):
        dame.add_argument("--" + name, type=Path, required=True, help="Directory of the complete take")
    dame.add_argument(
        "--miroir", type=Path, help="Finish on the delayed reflection, extending the cut to 23 seconds"
    )
    dame.add_argument("--foley", type=Path, help="Bridge the edits with the same Parc.wav")
    dame.add_argument(
        "--live",
        action="store_true",
        help="Add editable performances from the trusted Houdini takes beside the frozen timeline",
    )
    proof = studies.add_parser(
        "proof", help="Try current Copernicus finishes on existing exposures using CPU OpenCL"
    )
    proof.add_argument("--source", type=Path, required=True, help="Portrait, pair or film take directory")
    proof.add_argument("--frames", help="Film frame numbers, e.g. 48-50,97. Defaults to frame 1")
    continuity = studies.add_parser(
        "continuity", help="Inspect a Rebel Muse performance through its USD camera"
    )
    continuity.add_argument("--take", type=Path, required=True, help="Individual Rebel Muse shot")
    continuity.add_argument(
        "--modules", type=Path, required=True, help="node_modules with Three and esbuild"
    )
    deliver = studies.add_parser(
        "deliver", help="Copy a sealed film and build its viewing and editing package"
    )
    deliver.add_argument("--take", type=Path, required=True, help="A complete Houdini take or edit")
    deliver.add_argument(
        "--modules",
        type=Path,
        help="Include an interactive rehearsal for a Muse shot using Three and esbuild",
    )
    for command in (continuity, deliver):
        cast = command.add_mutually_exclusive_group()
        cast.add_argument(
            "--ensemble",
            type=Path,
            help="Use the Ensemble, Pair or Passage GLB release from this studio shoot",
        )
        cast.add_argument(
            "--avatar",
            type=Path,
            help="Use this release's portable GLB for an unmodified Promenade rehearsal",
        )
    stills = studies.add_parser("stills", help="Print large stills from the photographed studio stage")
    stills.add_argument("--take", required=True, type=Path, help="Camera take with shoot.json")
    stills.add_argument("--frames", required=True, help="Original frame numbers, e.g. 61,92,143")
    stills.add_argument("--surface", choices=SURFACES, help="Print a Le secret surface in the original film gate")
    stills.add_argument("--resume", action="store_true", help="Continue the same print selection")
    stills.add_argument("--threads", type=int, help="CPU thread limit for husk")
    stills.add_argument("--optix-only", action="store_true", help="Use only OptiX devices in Karma XPU")
    reprint = studies.add_parser(
        "reprint", help="Use a finished film's verified Karma plates in a fresh Copernicus print"
    )
    reprint.add_argument(
        "--take",
        type=Path,
        required=True,
        help="Completed individual shot directory",
    )
    court = studies.add_parser(
        "courtyard", help="Basalt Steps. A 144-frame KineFX performance in a moon gate garden."
    )
    perf = court.add_mutually_exclusive_group(required=True)
    perf.add_argument("--motion", type=Path, help="anny_loco_v5_skeleton.npz from kinefx_loco_solver")
    perf.add_argument(
        "--resume", action="store_true", help="Use verified plates in the unfinished take at --out-dir"
    )
    studies.add_parser(
        "workshop", help="Bake the Crosswind Vellum and Bullet caches with Houdini CPU OpenCL"
    )
    wind = studies.add_parser("crosswind", help="Crosswind. A pair of crane studies in silk and porcelain.")
    source = wind.add_mutually_exclusive_group(required=True)
    source.add_argument("--simulation", type=Path, help="Completed workshop directory")
    source.add_argument("--resume", action="store_true", help="Continue the sealed take at --out-dir")
    wind.add_argument(
        "--foley", type=Path, help="Optional directory with Garden.wav, Silk.wav and Porcelain.wav"
    )
    wind.add_argument(
        "--garden", type=Path, help="Reuse Garden.usdc from a Basalt Steps take and recalculate its shadows"
    )
    poste = studies.add_parser("poste", help="Poste restante. A card trick in a summer garden.")
    origin = poste.add_mutually_exclusive_group()
    origin.add_argument("--foley", type=Path, help="Garden recording Parc.wav and optional effects")
    origin.add_argument("--resume", action="store_true", help="Continue the sealed take at --out-dir")
    garden = poste.add_mutually_exclusive_group()
    garden.add_argument("--actors", type=Path, help="Reuse verified character layers from another take")
    garden.add_argument("--avatar", type=Path, help="Play both garden roles on one fitted Muse")
    orbit = studies.add_parser("turntable", help="Orbit the fitted figure or the loose hair in 144 frames")
    original = orbit.add_mutually_exclusive_group(required=True)
    original.add_argument("--avatar", type=Path, help="A published Muse component")
    original.add_argument("--resume", action="store_true", help="Complete an existing turntable")
    orbit.add_argument(
        "--view", choices=("figure", "hair"), help="Hold a full stride (default) or frame the bob"
    )
    dusk = studies.add_parser("bleue", help="L'heure bleue. Follow the Muse under the arcade at dusk")
    evening = dusk.add_mutually_exclusive_group(required=True)
    evening.add_argument("--component", type=Path, help="A close-up or tailored Rebel Muse component")
    evening.add_argument("--resume", action="store_true", help="Finish an existing walk")
    dusk.add_argument(
        "--foley", type=Path, help="Optional stereo rain recording (48 kHz WAV, at least 6 s)"
    )
    relay = studies.add_parser("relais", help="Le relais. A backstage walk shared by a fitted company")
    day = studies.add_parser("verriere", help="La verrière. Walk one player through the morning light")
    paper = studies.add_parser("papillon", help="Le papillon. Offer a finger to a paper butterfly")
    secret = studies.add_parser("secret", help="Le secret. Hold back a smile in a travelling close-up")
    for solo in (day, paper, secret):
        solo.add_argument("--lead", help="Player key for the solo (default is the first in the cast)")
    for walk_camera in (relay, day, paper, secret):
        cast_source = walk_camera.add_mutually_exclusive_group(required=True)
        cast_source.add_argument(
            "--company", type=Path, help="Completed cast with the Promenade performance"
        )
        cast_source.add_argument("--resume", action="store_true", help="Finish the existing walk")
        walk_camera.add_argument(
            "--score", type=Path, help="Optional six second score (48 kHz stereo PCM16 WAV)"
        )
    smile = studies.add_parser(
        "smile", help="Le sourire. Direct a seamless exchange between the two sitters"
    )
    players = smile.add_mutually_exclusive_group(required=True)
    players.add_argument("--component", type=Path, help="Close-up actor with the studio set")
    players.add_argument("--resume", action="store_true", help="Finish this movement study")
    smile.add_argument(
        "--sculpt", action="store_true", help="Fit the casting room head before directing the two sitters"
    )
    double = studies.add_parser("doublure", help="Stage the six performances of La doublure")
    cast = double.add_mutually_exclusive_group(required=True)
    cast.add_argument("--repertoire", type=Path, help="Published Studio performances")
    cast.add_argument(
        "--component", type=Path, help="Reference the single-file actor from a component release"
    )
    cast.add_argument("--resume", action="store_true", help="Finish this screen test")
    double.add_argument("--foley", type=Path, help="Optional room tone, shutter and paper effects")
    walk = studies.add_parser(
        "passante", help="La passante. A six-second tracking shot with a referenced Muse."
    )
    insert = studies.add_parser(
        "signet", help="Le signet. A three-second insert with the same Muse, handbill and book."
    )
    mirror = studies.add_parser(
        "miroir", help="Le miroir. Two performances of the same figure at a looking glass."
    )
    for command in (walk, insert, mirror, poste):
        command.add_argument(
            "--direct",
            action="extend",
            nargs="+",
            metavar="DIAL=VALUE",
            help="Apply static /stage/Direction settings to a new take, e.g. --direct iris=1.1",
        )
        command.add_argument(
            "--reuse",
            type=Path,
            metavar="TAKE",
            help="Retake a finished shot with its cast, direction, soundtrack and unchanged exposures.",
        )
        command.add_argument(
            "--layout",
            dest="modules",
            type=Path,
            metavar="NODE_MODULES",
            help="Build a playable camera and sound preview instead of exposing plates. Use --resume later.",
        )
    for shot in (walk, insert, mirror):
        cast = shot.add_mutually_exclusive_group()
        cast.add_argument("--avatar", type=Path, help="A published Rebel Muse folder with its receipt")
        cast.add_argument("--resume", action="store_true", help="Continue the sealed take at --out-dir")
        detail = shot.add_mutually_exclusive_group()
        detail.add_argument("--stage", action="store_true", default=None, help="Cast lighter geometry")
        detail.add_argument(
            "--hero", dest="stage", action="store_false", default=None, help="Cast Hero geometry"
        )
        shot.add_argument("--foley", type=Path, help="Optional ambience folder containing Parc.wav")
    for command, format, width, count, angle in [
        (orbit, "4:5", 1152, 160, None),
        (double, "9:5", 2160, 176, 135),
        (smile, "9:5", 1944, 176, None),
        (dusk, "2:1", 2048, 176, None),
        (relay, "2:1", 2160, 176, None),
        (day, "2:1", 2160, 176, None),
        (paper, "2:1", 2160, 176, None),
        (secret, "2:1", 2160, 176, None),
        (walk, "37:20", 2220, 168, 135),
        (insert, "37:20", 2220, 168, 135),
        (mirror, "37:20", 2220, 168, 135),
        (poste, "5:3", 1920, 128, 128),
        (court, "16:9", 1920, 192, 135),
        (wind, "12:5", 2304, 216, 123.75),
    ]:
        command.add_argument("--width", type=int, help=f"Width of the {format} film ({width})")
        command.add_argument("--samples", type=int, help=f"Karma path samples ({count})")
        if angle is None:
            command.set_defaults(shutter=None)
        else:
            command.add_argument("--shutter", type=float, help=f"Shutter opening in degrees ({angle})")
        command.add_argument(
            "--batch", type=int, help="Fixed checkpoint size. Default adapts to frame times (1 to 12)"
        )
        command.add_argument(
            "--threads", type=int, help="Limit CPU threads in husk on a shared workstation"
        )
        command.add_argument(
            "--optix-only",
            action="store_true",
            help="Keep Karma XPU rendering on NVIDIA devices and leave CPU cores available for other work",
        )
        command.add_argument("--frames", default="all", help="Proof subset, e.g. 1,45-53,139")
    args = root.parse_args(argv)
    args.out_dir = args.out_dir.resolve()
    if getattr(args, "modules", None) is not None:
        args.modules = args.modules.resolve()
        if not all((args.modules / k / "package.json").is_file() for k in ("three", "esbuild")):
            root.error("The viewer requires three and esbuild in --modules")
    if args.study in (
        "sculpture",
        "repertoire",
        "ensemble",
        "component",
        "retake",
        "pair",
        "passage",
        "cast",
        "cast-models",
        "theatre",
    ):
        if args.study == "theatre":
            args.company = [p.resolve() for p in args.company]
            if any(
                args.out_dir.is_relative_to(p) or not (p / "manifest.json").is_file() for p in args.company
            ):
                root.error("Use a separate output and supply fitted casts at --company")
        if args.study in ("cast", "cast-models") and args.reuse:
            args.reuse = args.reuse.resolve()
            if args.out_dir.is_relative_to(args.reuse) or not (args.reuse / "manifest.json").is_file():
                root.error("Supply a published cast at --reuse and a separate new output")
        if args.study == "cast-models" and args.skin_size is None:
            args.skin_size = 4096 if args.stage else 8192
        if args.study == "cast":
            from atelier import role_book, role_sheet

            if args.modules and args.glb == "none":
                root.error("The browser casting room needs a GLB per player")
            args.sheet_sha = None
            try:
                if args.roles:
                    if args.seed is not None:
                        root.error("--seed applies to --generate")
                    args.roles = args.roles.resolve()
                    args.players = role_sheet.read(args.roles, args.select)
                    args.sheet_sha = take.digest(args.roles)
                else:
                    if args.select:
                        root.error("--select applies to --roles")
                    args.seed = 1974 if args.seed is None else args.seed
                    args.players = list(role_book.players(args.generate, args.seed))
            except (ValueError, TypeError, OSError) as exc:
                root.error(str(exc))
        if args.study == "ensemble" and bool(args.avatar) != bool(args.repertoire):
            root.error("Supply --component alone or --avatar and --repertoire together")
        inputs = {
            "retake": ("component",),
            "cast": ("component",),
            "cast-models": ("company",),
            "theatre": ("take",),
            "pair": ("smile",),
            "passage": ("bleue",),
            "sculpture": ("avatar", "figure", "hair")
            + (("component",) if getattr(args, "component", None) else ()),
            "repertoire": ("avatar", "poste", "signet", "passante", "miroir"),
            "ensemble": ("component",) if getattr(args, "component", None) else ("avatar", "repertoire"),
            "component": ("repertoire", "doublure") if getattr(args, "doublure", None) else ("repertoire",),
        }[args.study]
        for key in inputs:
            path = getattr(args, key).resolve()
            shot = key not in ("avatar", "repertoire", "component", "company")
            if shot and (path / "Houdini" / "shoot.json").is_file():
                path /= "Houdini"
            receipt = "shoot.json" if shot else "manifest.json"
            if args.out_dir.is_relative_to(path) or not (path / receipt).is_file():
                root.error(f"Use a separate output and supply the published {key} at --{key}")
            setattr(args, key, path)
        if getattr(args, "painting", None):
            args.painting = args.painting.resolve()
            if not args.painting.is_file():
                root.error("Supply the original figure painting")
        return args
    if args.study in ("fittings", "avatar", "measure"):
        from atelier import muse_balance

        try:
            args.adjustments = muse_balance.parse(args.fit, studio=args.study != "avatar")
        except ValueError as e:
            root.error(str(e))
    if args.study == "measure":
        args.source = args.source.resolve()
        if not any((args.source / k).is_file() for k in ("manifest.json", "shoot.json")):
            root.error("Supply an avatar, fitting or take with a receipt")
        if args.out_dir.is_relative_to(args.source):
            root.error("Keep the measurement outside the source")
        if args.masks is not None and (not args.masks.is_file() or args.masks.suffix.lower() != ".npz"):
            root.error("Supply a local .npz of full-figure masks")
        if args.frame is not None and not 1.0 <= args.frame <= take.FILMS["passante"][1]:
            root.error("Choose a frame within La passante")
        return args
    if args.study == "avatar":
        if args.rig is not None:
            args.rig = args.rig.resolve()
            if args.rig.is_dir():
                args.rig = args.rig / "anny_loco_v5_skeleton.npz"
            if args.rig.suffix.lower() != ".npz" or not args.rig.is_file():
                root.error("Supply the solved Anny KineFX skeleton with --rig")
        else:
            args.refit = args.refit.resolve()
            if not (args.refit / "manifest.json").is_file() or args.out_dir.is_relative_to(args.refit):
                root.error(
                    "Supply an existing character with --refit and choose a separate output directory"
                )
        if args.painting is not None:
            args.painting = args.painting.resolve()
            if args.modules is None or not args.painting.is_file():
                root.error("Supply a local --painting together with --modules for the comparison")
        return args
    if args.study in ("tour", "fil"):
        from showcases.muse_cut import FIL, TOUR, source_for

        args.edit = FIL if args.study == "fil" else TOUR
        sculpt = getattr(args, "sculpt", False)
        root_dir = args.edition.resolve()
        args.sources = {}
        for key in args.edit.reels:
            _, name = source_for(key, sculpt=sculpt, film=args.edit)
            source = (root_dir / name / "Houdini").resolve()
            if (
                not source.is_relative_to(root_dir)
                or not (source / "manifest.json").is_file()
                or args.out_dir.is_relative_to(source)
                or args.out_dir.anchor != source.anchor
            ):
                root.error(f"Keep the edit beside the complete {name} delivery")
            if sculpt and key == "sourire":
                record = json.loads((source / "manifest.json").read_bytes())
                if record.get("structure") != "Company/Anatomy.usdc" or record[
                    "structure"
                ] not in record.get("inputs", {}):
                    root.error("Use the revised Le sourire take with its fitted head")
            args.sources[key] = source
        if args.score is not None:
            args.score = args.score.resolve()
            if not args.score.is_file() or args.score.suffix.lower() != ".wav":
                root.error(f"Supply the original {args.edit.count // 24}-second stereo WAV")
        return args
    if args.study == "dame":
        args.sources = [
            p.resolve() for p in (args.poste, args.signet, args.passante, args.miroir) if p is not None
        ]
        for path in args.sources:
            if args.out_dir.is_relative_to(path) or args.out_dir.anchor != path.anchor:
                root.error("Put the edit beside the takes on the same volume")
            if not (path / "manifest.json").is_file():
                root.error(f"Supply a complete take with manifest.json at {path}")
        if args.foley is not None:
            args.foley = args.foley.resolve()
            if not (args.foley / "Parc.wav").is_file():
                root.error("Provide the original Parc.wav")
        return args
    if args.study == "workshop":
        return args
    if args.study == "proof":
        args.source = args.source.resolve()
        if args.out_dir.is_relative_to(args.source):
            root.error("Proofs must live outside their source")
        if (args.source / "shoot.json").is_file():
            from showcases.showcase_media import parse_frames

            try:
                shoot = json.loads((args.source / "shoot.json").read_text(encoding="utf8"))
                limit = take.FILMS[shoot["study"]][1]
                args.frames = sorted(parse_frames(args.frames if args.frames is not None else "1", limit))
            except (KeyError, TypeError):
                root.error("Unrecognised film study")
            except ValueError as exc:
                root.error(str(exc))
        elif args.frames is not None:
            root.error("Only a film take accepts --frames")
        elif not (
            (args.source / "manifest.json").is_file() or (args.source / "front/manifest.json").is_file()
        ):
            root.error("Provide a finished portrait, pair or film take")
        return args
    if args.study == "stills":
        from atelier import stills

        args.take = args.take.resolve()
        if args.out_dir.is_relative_to(args.take):
            root.error("Choose a print folder outside the original camera take")
        if args.threads is not None and args.threads < 1:
            root.error("Choose a positive number of CPU threads")
        if args.resume and not (args.out_dir / "Print.json").is_file():
            root.error("Resume an unfinished print directory")
        try:
            stills.plan(args.take, args.frames, surface=args.surface)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            root.error("Invalid camera take or frame selection: " + str(exc))
        return args
    if args.study in ("reprint", "continuity", "deliver"):
        args.take = args.take.resolve()
        if args.out_dir.is_relative_to(args.take):
            root.error("Choose an output outside the original take")
        if args.study == "deliver" and args.out_dir.exists():
            root.error("Use a new directory for the complete film package")
        if args.study == "continuity" and args.out_dir.parent != args.take.parent:
            root.error("Put the continuity viewer beside its take")
        if getattr(args, "ensemble", None) is not None:
            args.ensemble = args.ensemble.resolve()
            if (
                not args.modules
                or args.out_dir.is_relative_to(args.ensemble)
                or not (args.ensemble / "manifest.json").is_file()
                or not (args.take / "shoot.json").is_file()
            ):
                root.error(
                    "Use the matching Ensemble and studio take, --modules and a separate rehearsal output"
                )
            if args.study == "continuity":
                return args
        if not (args.take / "manifest.json").is_file():
            root.error("Supply a finished shoot directory with a manifest")
        return args
    if args.study in take.BOOKSHOP and not (args.resume or args.avatar or args.reuse):
        root.error("Supply --avatar or --reuse to start a shot, or --resume to finish one")
    if args.study == "poste" and not (args.resume or args.foley or args.reuse):
        root.error("Supply --foley or --reuse to start a shot, or --resume to finish one")
    if args.study == "fittings" or (
        args.study in (*take.BOOKSHOP, "turntable", "poste") and args.avatar is not None
    ):
        args.avatar = args.avatar.resolve()
        if not (args.avatar / "manifest.json").is_file():
            root.error("Supply the avatar directory containing manifest.json")
        # An identical path gets a new sibling from unique_folder().
        if args.avatar in args.out_dir.parents:
            root.error("Keep the new shot outside the released character")
    if args.study == "fittings":
        from atelier import fittings as studio_camera

        try:
            studio_camera.print_height(args.width, args.view)
        except ValueError as error:
            root.error(str(error))
        if args.brush_rows is None:
            args.brush_rows = 2048 if args.view == "full" else 1024
        if not 512 <= args.brush_rows <= 4096:
            root.error("Brush grid must be between 512 and 4096")
        if args.painting is not None:
            args.painting = args.painting.resolve()
            if not args.painting.is_file():
                root.error("Supply a local figure study")
    if (
        (args.study in take.SHOOTS or args.study == "fittings")
        and args.threads is not None
        and args.threads < 1
    ):
        root.error("Thread count must be positive")
    if args.study in take.SHOOTS:
        from showcases.showcase_media import parse_frames

        try:
            args.frames = sorted(parse_frames(args.frames, take.SHOOTS[args.study][1]))
        except ValueError as e:
            root.error(str(e))
        if args.batch is not None and args.batch < 1:
            root.error("Batch size must be positive")
        if getattr(args, "reuse", None) is not None:
            if args.resume:
                root.error("Use --reuse when starting a new take")
            args.reuse = args.reuse.resolve()
            if args.out_dir.is_relative_to(args.reuse):
                root.error("Choose an output outside the original take")
            try:
                film = json.loads((args.reuse / "manifest.json").read_text(encoding="utf8"))
                if film["study"] != args.study or "plates.json" not in film["files"]:
                    raise ValueError
                for key in ("width", "samples", "shutter"):
                    if getattr(args, key) not in (None, film[key]):
                        root.error(f"Keep the original {key} to reuse plates")
                    setattr(args, key, film[key])
            except (KeyError, TypeError, OSError, ValueError):
                root.error("Supply a completed take of the same shot with --reuse")
        if getattr(args, "direct", None):
            if args.resume:
                root.error("A resumed take keeps its original direction")
            try:
                args.direct = take.direct(args.study, args.direct)
            except ValueError as e:
                root.error(str(e))
        if args.resume:
            if getattr(args, "sculpt", False):
                root.error("Choose --sculpt when starting the take")
            if getattr(args, "stage", None) is not None or any(
                getattr(args, k, None) is not None
                for k in ("garden", "foley", "actors", "view", "avatar", "score", "lead")
            ):
                root.error("A resumed take keeps its original set, performers and foley")
            if any(v is not None for v in (args.samples, args.width, args.shutter)):
                root.error("A resumed take keeps its original resolution, exposure and samples")
            if not (args.out_dir / "shoot.json").is_file():
                root.error("Supply an unfinished take with shoot.json as --out-dir")
        elif args.study in ("bleue", "relais", "verriere", "papillon", "secret"):
            company_shot = args.study != "bleue"
            source = "company" if company_shot else "component"
            path = getattr(args, source).resolve()
            if not (path / "manifest.json").is_file() or args.out_dir.is_relative_to(path):
                root.error(f"Use a completed {source} and a separate output")
            setattr(args, source, path)
            track = "score" if company_shot else "foley"
            recording = getattr(args, track)
            if recording:
                wav = recording.resolve()
                if not wav.is_file() or wav.suffix.lower() != ".wav":
                    root.error(f"Supply a local WAV for the {track}")
                setattr(args, track, wav)
            if args.width is None:
                args.width = 2160 if company_shot else 2048
            if args.samples is None:
                args.samples = 176
            if args.width < 4 or args.width % 4:
                root.error("A 2:1 gate needs a positive width divisible by four")
        elif args.study in ("doublure", "smile"):
            source = (args.component or args.repertoire).resolve()
            if not (source / "manifest.json").is_file() or args.out_dir.is_relative_to(source):
                root.error("Use a published repertoire or component and a separate output")
            if args.component:
                args.component = source
            else:
                args.repertoire = source
            if getattr(args, "foley", None) is not None:
                args.foley = args.foley.resolve()
                if args.out_dir.is_relative_to(args.foley):
                    root.error("Keep the take outside the foley recordings")
                if not all(
                    (args.foley / name).is_file()
                    for name in ("Atelier.wav", "Declencheur.wav", "Epreuve.wav")
                ):
                    root.error("Supply Atelier.wav, Declencheur.wav and Epreuve.wav together")
            args.width = (1944 if args.study == "smile" else 2160) if args.width is None else args.width
            args.samples = 176 if args.samples is None else args.samples
            args.shutter = 135.0 if args.shutter is None else args.shutter
            if args.width < 18 or args.width % 18:
                root.error("A 9:5 gate needs a positive width divisible by 18")
            if not 0 <= args.shutter <= 135:
                root.error("Keep the shutter within the original 135 degree exposure")
        elif args.study == "turntable":
            args.width = 1152 if args.width is None else args.width
            args.samples = 160 if args.samples is None else args.samples
            if args.width < 8 or args.width % 8:
                root.error("A 4:5 turntable needs a positive width divisible by 8")
            args.view = args.view or "figure"
        elif args.study in take.BOOKSHOP:
            if args.foley is not None:
                args.foley = args.foley.resolve()
                if not (args.foley / "Parc.wav").is_file():
                    root.error("Supply a directory containing Parc.wav")
            args.width = 2220 if args.width is None else args.width
            args.samples = 168 if args.samples is None else args.samples
            args.shutter = 135.0 if args.shutter is None else args.shutter
            if args.width < 74 or args.width % 74:
                root.error("A 37:20 film needs a positive width divisible by 74")
            if not 0.0 <= args.shutter <= 180.0:
                root.error("Keep the bookshop exposure between 0 and 180 degrees")
        elif args.study == "poste":
            if args.foley is not None:
                args.foley = args.foley.resolve()
                if not (args.foley / "Parc.wav").is_file():
                    root.error("Supply the source directory containing Parc.wav")
            if args.actors is not None:
                args.actors = args.actors.resolve()
                if not (args.actors / "Cast.json").is_file():
                    root.error("Supply a cast with its Cast.json receipt")
            args.width = 1920 if args.width is None else args.width
            args.samples = 128 if args.samples is None else args.samples
            args.shutter = 128.0 if args.shutter is None else args.shutter
            if args.width < 10 or args.width % 10:
                root.error("A 5:3 film needs a positive width divisible by 10")
            if not 0.0 <= args.shutter <= 180.0:
                root.error("Keep the exposure between 0 and 180 degrees for the card wipe")
        elif args.study == "crosswind":
            args.simulation = args.simulation.resolve()
            if not (args.simulation / "manifest.json").is_file():
                root.error("Supply a completed workshop directory")
            if args.garden:
                args.garden = args.garden.resolve()
                if not (args.garden / "Garden.usdc").is_file():
                    root.error("Missing Garden.usdc")
            if args.foley:
                args.foley = args.foley.resolve()
                if not all(
                    (args.foley / name).is_file() for name in ["Garden.wav", "Silk.wav", "Porcelain.wav"]
                ):
                    root.error("Supply all three foley sources")
            args.width = 2304 if args.width is None else args.width
            args.samples = 216 if args.samples is None else args.samples
            args.shutter = 123.75 if args.shutter is None else args.shutter
            if args.width < 24 or args.width % 24:
                root.error("A 12:5 film needs a positive width divisible by 24")
            if not 0.0 <= args.shutter <= 176.0:
                root.error("Keep the exposure between 0 and 176 degrees for the match cut")
        else:
            args.motion = args.motion.resolve()
            if not args.motion.is_file():
                root.error("Supply the exported KineFX motion")
            args.width = 1920 if args.width is None else args.width
            args.samples = 192 if args.samples is None else args.samples
            args.shutter = 135.0 if args.shutter is None else args.shutter
            if args.width < 32 or args.width % 32:
                root.error("A 16:9 film needs a positive width divisible by 32")
            if not 0.0 <= args.shutter <= 360.0:
                root.error("Shutter angle must be between 0 and 360 degrees")
    if args.samples is not None and args.samples < 1:
        root.error("Sample count must be positive")
    if args.study == "portrait" and not 0.0 <= args.modelling <= 2.0:
        root.error("Modelling must be between zero and two")
    if args.study == "portrait" and not 0 <= args.brow_sweep <= 1.1:
        root.error("Brow sweep must be between zero and 1.1")
    if args.study == "portrait" and (args.width < 3 or args.width % 3):
        root.error("Choose a positive width divisible by three for the 3:4 portrait")
    if args.study == "survey":
        args.portraits = args.portraits.resolve()
        args.anchor = args.anchor.resolve()
        if not args.anchor.is_file() or args.anchor.suffix.lower() != ".png":
            root.error("Supply the anchor PNG")
        for view in ("front", "turn"):
            if not (args.portraits / view / "manifest.json").is_file():
                root.error(f"Missing portrait study for {view}")
    return args


def unique_folder(folder):
    """Leave finished studies available for comparison on subsequent runs."""
    folder.parent.mkdir(exist_ok=True, parents=True)
    index = 1
    while True:
        dest = folder if index == 1 else folder.with_name(f"{folder.name}-{index:02}")
        try:
            dest.mkdir()
            return dest
        except FileExistsError:
            index += 1


def record(folder, details, name="manifest.json", *, announce=True):
    """Only complete exports receive a manifest, including the portable scripts."""
    import hou

    details.update(houdini=hou.applicationVersionString(), files=take.sealed(folder))
    take.write(folder / name, details)
    if announce:
        print(f"Study written to {folder}", flush=True)


def portfolio(args):
    """Prepare short paired proofs before joining the queue exactly once."""
    if args.view != "both":
        return [(args.view,)]
    if args.clay or args.cast or args.width * args.width * args.samples > 1536**2 * 128:
        return [("front",), ("turn",)]
    return [("front", "turn")]


def studies(args):
    """Match the optional stage exports and their renders from the same settings."""
    width = min(args.width, 1536)
    if args.clay:
        yield "Clay", "/stage/Clay", (width, width * 4 // 3, min(192, args.samples))
    if args.cast:
        yield "Cast", "/stage/Dental_cast", (width, width * 2 // 3, min(144, args.samples))


def prepare_panel(args, name, park):
    import hou
    from atelier.live import portrait_graph
    from atelier.solaris import save_stage, settings

    started = time.monotonic()
    folder = unique_folder(args.out_dir / name)
    hip = folder / "Portrait.hiplc"
    height = args.width * 4 // 3
    camera = "/Cameras/Portrait"
    base = portrait_graph(hip, name == "turn")
    hou.parm("/stage/Palette/modelling").set(args.modelling)
    hou.parm("/stage/Pose/brow_sweep").set(args.brow_sweep)
    out = folder / "underpainting.exr"
    node = settings(base, camera, "$HIP/" + out.name, args.width, height, args.samples, bristles=True)
    for study, path, dimensions in studies(args):
        model = settings(
            hou.node(path), f"/Cameras/{study}", f"$HIP/{study}.png", *dimensions, name=f"{study}_XPU"
        )
        save_stage(model, folder / f"{study}.usdc")
        node.setDisplayFlag(True)
    node.parent().layoutChildren()
    usd = folder / "Portrait.usdc"
    save_stage(node, usd)
    draft = folder / "Draft.hiplc" if park else None
    if draft:
        hou.hipFile.save(draft.as_posix(), save_to_recent_files=False)
    elapsed = time.monotonic() - started
    print(f"{name} built in {elapsed:.1f}s", flush=True)
    return folder, draft, elapsed


def print_panel(args, name, folder, draft, built, wait):
    import hou
    from atelier.copernicus import diptych, make_painting, paint
    from atelier.portrait import presets
    from atelier.solaris import render
    from PIL import Image

    begin = time.monotonic()
    camera = "/Cameras/Portrait"
    height = args.width * 4 // 3
    out = folder / "underpainting.exr"
    usd = folder / "Portrait.usdc"
    hip = folder / "Portrait.hiplc"
    seconds = render(
        houdini_bin(args.hfs, "husk"), usd, camera, out, args.width, height, args.samples, bristles=True
    )
    if draft:
        hou.hipFile.load(draft.as_posix(), suppress_save_prompt=True, ignore_load_warnings=False)
        draft.unlink()
    painting = time.monotonic()
    paint(make_painting(turn=name == "turn"))
    painted = time.monotonic()
    for study, _, dimensions in studies(args):
        render(
            houdini_bin(args.hfs, "husk"),
            folder / f"{study}.usdc",
            f"/Cameras/{study}",
            folder / f"{study}.png",
            *dimensions,
        )
    with Image.open(folder / "Portrait.png") as image:
        image.load()
        if image.size != (args.width, height) or image.mode not in ("RGB", "RGBA"):
            raise RuntimeError("Invalid painted portrait")
    hou.hipFile.save(hip.as_posix(), save_to_recent_files=False)
    # The sheet clears the live scene. Save the turn first and avoid
    # queuing a third time behind a long-running film batch.
    if name == "turn" and args.view == "both":
        diptych(args.out_dir)
    finished = time.monotonic()
    print(
        f"{name} waited {wait:.1f}s, exposed {seconds:.1f}s, painted {painted - painting:.1f}s, on GPU {finished - begin:.1f}s",
        flush=True,
    )
    record(
        folder,
        {
            "study": name,
            "camera": camera,
            "width": args.width,
            "height": height,
            "samples": args.samples,
            "husk_seconds": round(seconds, 3),
            "build_seconds": round(built, 3),
            "gpu_wait_seconds": round(wait, 3),
            "paint_seconds": round(painted - painting, 3),
            "modelling": args.modelling,
            "window_model": "three_panes",
            "controls": presets(name == "turn") | {"brow_sweep": args.brow_sweep},
        },
    )


def portrait(args):
    if args.view == "both" and any(
        (args.out_dir / k).exists() for k in ("front", "turn", "Rebel-Muse.png", "Print.hiplc")
    ):
        args.out_dir = unique_folder(args.out_dir)
    for batch in portfolio(args):
        # hython keeps the last scene live. Only a short pair parks a HIP.
        prepared = {k: prepare_panel(args, k, k != batch[0]) for k in reversed(batch)}
        ready = time.monotonic()
        with acquire_rtx4090_lock(owner_tag="Portrait", poll_seconds=0.2):
            wait = time.monotonic() - ready
            for name in batch:
                print_panel(args, name, *prepared[name], wait)
                wait = 0.0


def measure(args):
    from atelier import photometry, survey

    survey.reference(args.anchor)
    digests = {}
    for view in survey.VIEWS:
        folder = args.portraits / view
        manifest = folder / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf8"))
        if data["width"] % survey.WIDTH or data["height"] * 3 != data["width"] * 4:
            raise ValueError("Render an integer multiple of the 768 x 1024 survey grid")
        for rel, checksum in data["files"].items():
            if take.digest(folder / rel) != checksum:
                raise ValueError(f"{folder / rel} changed after rendering")
        digests[view] = take.digest(manifest)
    out = unique_folder(args.out_dir / "Survey")
    swatches = out / "exposures"
    for view in survey.VIEWS:
        photometry.sample(
            houdini_bin(args.hfs, "husk"),
            args.portraits / view,
            swatches / view,
            args.samples,
            archives=sorted(args.out_dir.glob(f"Survey*/exposures/{view}/levels.json"), reverse=True),
        )
    metadata = survey.prepare(out, args.portraits, args.anchor, swatches)
    record(out, metadata | {"studies": digests}, "survey_manifest.json")
    if not args.data_only:
        from atelier.inspector import build

        build(out, args.portraits, out.with_name(out.name + ".html"))
        if all(
            "Cast.png"
            in json.loads((args.portraits / view / "manifest.json").read_text(encoding="utf8"))["files"]
            for view in survey.VIEWS
        ):
            from atelier.smile import build as build_smile

            build_smile(out, args.portraits, out.with_name(out.name + "-Smile.html"))


def solve(args):
    import hou
    from atelier import shatter, workshop

    if os.environ.get("HOUDINI_OCL_DEVICETYPE") != "CPU" or not hou.opencl.devices(
        hou.openCLDeviceType.CPU
    ):
        raise RuntimeError(
            "Start workshop using ordinary Python so Houdini can initialise its CPU OpenCL runtime"
        )
    folder = unique_folder(args.out_dir)
    print(f"Solving in {folder}", flush=True)
    collision = shatter.solve(folder / "Kiln")
    cloth = workshop.billow(folder / "Brocade")
    record(folder, {"study": "workshop", "collision": collision, "cloth": cloth})


def shoot(args):
    layout = getattr(args, "modules", None) is not None
    if not layout and len(args.frames) == take.SHOOTS[args.study][1]:
        take.requirements()
    folder = args.out_dir if args.resume else unique_folder(args.out_dir)
    print(f"Preparing {folder}" if layout else f"Shooting in {folder}", flush=True)
    previous = None
    if getattr(args, "reuse", None) is not None:
        import hou
        from atelier.retake import Original

        previous = Original(args.reuse, folder, args.study, hou.applicationVersionString())
        args.direct = previous.direct(args.direct)
        if args.study == "poste" and args.actors is None and args.avatar is None:
            args.actors = previous.actors()
        if args.study in take.BOOKSHOP and args.stage is None:
            args.stage = previous.shot["detail"] == "Stage"
    if args.resume:
        if not layout:
            info = take.resume(folder, args.study)
    elif args.study == "doublure":
        from atelier import doublure

        info = doublure.prepare(folder, args)
    elif args.study in ("relais", "verriere", "papillon", "secret"):
        from atelier import muse_relais

        info = muse_relais.prepare(folder, args)
    elif args.study == "bleue":
        from atelier import muse_bleue

        info = muse_bleue.prepare(folder, args)
    elif args.study == "smile":
        from atelier import muse_smile

        info = muse_smile.prepare(folder, args)
    elif args.study == "turntable":
        from atelier import muse_hip

        info = muse_hip.turntable(folder, args.avatar, args.view, args.width, args.samples)
    elif args.study in take.BOOKSHOP:
        from atelier import passante

        info = passante.prepare(
            folder,
            args.avatar,
            args.foley,
            args.width,
            args.samples,
            args.shutter,
            not args.stage,
            study=args.study,
            adjustments=args.direct,
            previous=previous,
        )
    elif args.study == "poste":
        from atelier import poste

        info = poste.prepare(
            folder,
            args.actors,
            args.foley,
            args.width,
            args.samples,
            args.shutter,
            adjustments=args.direct,
            previous=previous,
            avatar=args.avatar,
        )
    elif args.study == "crosswind":
        from atelier import crosswind

        info = crosswind.prepare(
            folder, args.simulation, args.garden, args.width, args.samples, args.shutter, args.foley
        )
    else:
        from atelier import basalt

        info = basalt.prepare(folder, args.motion, args.width, args.samples, args.shutter)
    if previous:
        previous.reuse(info)
    if layout:
        from atelier import continuity

        # A sibling output keeps even a live, unfinished shoot read-only.
        preview = unique_folder(folder.with_name(folder.name + "-Layout"))
        details = continuity.publish(
            preview, folder, args.modules, layout=args.study, avatar=getattr(args, "avatar", None)
        )
        record(preview, details)
        print(f"Open {preview / details['page']}", flush=True)
        print(f'Expose with --out-dir "{folder}" {args.study} --resume', flush=True)
        return
    with take.shoot_session(info, args.frames, acquire_rtx4090_lock, args.batch) as (lease, batch):
        frames = take.plates(
            folder,
            info,
            houdini_bin(args.hfs, "husk"),
            args.frames,
            lease,
            args.threads,
            batch,
            optix_only=args.optix_only,
        )
        if args.study not in take.STUDIO:
            take.print_take(folder, info, frames, lease)
    if args.study in take.STUDIO:
        info["scene"] = "Stage.hiplc"
        take.measure_frames(folder, (info["width"], info["height"]), frames)
    finish_film(folder, info, frames)


def reprint(args):
    import hou

    take.requirements()
    folder = unique_folder(args.out_dir)
    print(f"Reprinting in {folder}", flush=True)
    study = take.reprint_source(args.take, folder, hou.applicationVersionString())
    info = take.resume(folder, study)
    frames = list(range(1, info["count"] + 1))
    take.print_take(folder, info, frames, acquire_rtx4090_lock)
    finish_film(folder, info, frames)


def finish_film(folder, info, frames):
    if len(frames) == info["count"]:
        info["movie"] = take.movie(folder, info["stem"], info["width"], info["height"], info["count"])
        record(folder, info)
    else:
        print(
            f'Printed {len(frames)} frames. Finish this take with --out-dir "{folder}" {info["study"]} --resume'
        )


def main():
    args = arguments()
    args.hfs = discover_hfs(args.hfs)
    if (
        not os.environ.get("ATELIER_HYTHON")
        and Path(sys.executable).stem.lower() not in ("hython", "hython-bin")
        and "hou" not in sys.modules
    ):
        # Set caches before Houdini imports a scene, a renderer or a GPU driver.
        # Keep shared caches beside takes. Creating a new take's directory
        # first would also force unique_folder() to add a suffix.
        env = build_off_c_env(args.temp_root or args.out_dir.parent / ".atelier-cache", args.hfs)
        env.update(
            ATELIER_HYTHON="1", PYTHONDONTWRITEBYTECODE="1", RTX4090_GPU_LOCK=str(DEFAULT_GPU_LOCK_PATH)
        )
        if args.study == "proof":
            folder = unique_folder(args.out_dir)
            env["ATELIER_PROOF_FOLDER"] = str(folder)
        if args.study in (
            "avatar",
            "continuity",
            "dame",
            "tour",
            "fil",
            "deliver",
            "measure",
            "repertoire",
            "ensemble",
            "component",
            "retake",
            "cast",
            "cast-models",
            "theatre",
            "pair",
            "passage",
        ) or getattr(args, "modules", None):
            env.update(HOUDINI_MAXTHREADS="10", OPENBLAS_NUM_THREADS="2")
        if args.study in ("workshop", "proof") or (args.study == "fittings" and args.cpu):
            env.update(
                HOUDINI_OCL_DEVICETYPE="CPU",
                HOUDINI_USE_HFS_OCL="2",
                HOUDINI_MAXTHREADS="8",
                CL_CONFIG_CPU_MAX_COMPUTE_UNITS="8",
            )
        if __name__ == "__main__" and sys.platform == "win32":
            # Set up containment before creating the first worker. Do not
            # enroll an interactive session that imports this module.
            from render_job import own_render_tree

            try:
                own_render_tree()
            except OSError as exc:
                # An enclosing Windows job can forbid nested jobs.
                print(f"Render job unavailable. Waiting for workers normally. {exc}", file=sys.stderr)
        subprocess.run(
            [str(houdini_bin(args.hfs, "hython")), str(Path(__file__).resolve()), *sys.argv[1:]],
            check=True,
            env=env,
        )
        if args.study == "proof":
            # Native OpenCL teardown can fail even after the last PNG.
            # Publish the receipt only once hython exits successfully.
            (folder / "Proof.pending").replace(folder / "Proof.json")
            print(f"Proof ready at {folder}", flush=True)
        return
    if args.study == "proof":
        from atelier.proof import develop

        if "ATELIER_PROOF_FOLDER" not in os.environ:
            raise RuntimeError("Use the ordinary Python launcher for CPU proofs")
        develop(args.source, Path(os.environ["ATELIER_PROOF_FOLDER"]), args.frames)
    elif args.study == "repertoire":
        from atelier import muse_hip, muse_repertoire

        folder = unique_folder(args.out_dir)
        details = muse_repertoire.publish(folder, args)
        details["scene"] = muse_hip.repertoire(folder).name
        if args.prints:
            with acquire_rtx4090_lock(owner_tag="Repertoire"):
                details["prints"] = muse_hip.cast_prints(
                    folder, houdini_bin(args.hfs, "husk"), optix_only=args.optix_only
                )
        record(folder, details)
    elif args.study == "component":
        from atelier import muse_component

        folder = unique_folder(args.out_dir)
        record(
            folder,
            muse_component.publish(
                folder, args.repertoire, args.doublure, close_up=args.close_up, tailored=args.tailored
            ),
        )
    elif args.study == "passage":
        from atelier import muse_passage

        folder = unique_folder(args.out_dir)
        record(folder, muse_passage.publish(folder, args.bleue, args.stage))
    elif args.study == "pair":
        from atelier import muse_pair

        folder = unique_folder(args.out_dir)
        record(folder, muse_pair.publish(folder, args.smile, args.stage))
    elif args.study == "theatre":
        from atelier import relais_view

        folder = unique_folder(args.out_dir)
        record(folder, relais_view.publish(folder, args))
    elif args.study in ("cast", "cast-models"):
        from atelier import role_cast

        folder = unique_folder(args.out_dir)
        make = role_cast.export_models if args.study == "cast-models" else role_cast.publish
        record(folder, make(folder, args))
    elif args.study == "retake":
        from atelier import muse_retake

        folder = unique_folder(args.out_dir)
        record(folder, muse_retake.publish(folder, args.component))
    elif args.study == "ensemble":
        from atelier import muse_ensemble

        folder = unique_folder(args.out_dir)
        record(folder, muse_ensemble.publish(folder, args))
    elif args.study == "sculpture":
        from atelier import muse_inspection

        folder = unique_folder(args.out_dir)
        record(folder, muse_inspection.publish(folder, args))
    elif args.study == "avatar":
        from atelier import muse_asset

        folder = unique_folder(args.out_dir)
        cache = (args.temp_root or args.out_dir.parent / ".atelier-cache") / "Expressions"
        print(f"Fitting in {folder}", flush=True)
        details = muse_asset.publish(
            folder,
            args.rig,
            cache,
            binary=not args.no_glb,
            hero_glb=args.hero_glb,
            skin_size=args.skin_size,
            modules=args.modules,
            painting=args.painting,
            refit=args.refit,
            adjustments=args.adjustments,
        )
        record(folder, details)
    elif args.study == "survey":
        measure(args)
    elif args.study == "workshop":
        solve(args)
    elif args.study == "measure":
        from atelier import muse_survey

        folder = unique_folder(args.out_dir)
        record(folder, muse_survey.publish(folder, args))
    elif args.study == "fittings":
        from atelier import fitting_plate

        if args.cpu and os.environ.get("HOUDINI_OCL_DEVICETYPE") != "CPU":
            raise RuntimeError("Use the ordinary Python launcher for CPU fittings")
        folder = unique_folder(args.out_dir)
        details = fitting_plate.publish(folder, args, houdini_bin(args.hfs, "husk"), acquire_rtx4090_lock)
        record(folder, details)
    elif args.study in ("continuity", "deliver"):
        from atelier import continuity, delivery

        def rehearsal(folder, archive):
            if args.ensemble:
                from atelier import studio_playback

                payload = studio_playback.publish(folder, archive, args.ensemble, args.modules)
            else:
                payload = continuity.publish(folder, archive, args.modules, avatar=args.avatar)
            record(folder, payload, announce=args.study == "continuity")

        if args.study == "continuity":
            rehearsal(unique_folder(args.out_dir), args.take)
        else:
            delivery.release(args.take, args.out_dir, rehearsal if args.modules else None)
            print(f"Film package ready at {args.out_dir}", flush=True)
    elif args.study in ("dame", "tour", "fil"):
        from atelier import montage, muse_tour

        folder = unique_folder(args.out_dir)
        if args.study in ("tour", "fil"):
            info = muse_tour.assemble(
                folder, args.sources, args.score, film=args.edit, emulsion=args.emulsion
            )
        else:
            info = montage.assemble(folder, args.sources, args.foley, live=args.live)
        finish_film(folder, info, range(1, info["count"] + 1))
    elif args.study == "stills":
        import hou
        from atelier import stills

        folder = args.out_dir if args.resume else unique_folder(args.out_dir)
        print(f"Printing stills in {folder}", flush=True)
        stills.publish(
            folder,
            args.take,
            args.frames,
            houdini_bin(args.hfs, "husk"),
            acquire_rtx4090_lock,
            hou.applicationVersionString(),
            threads=args.threads,
            optix_only=args.optix_only,
            resume=args.resume,
            surface=args.surface,
        )
        print(f"Stills ready at {folder}", flush=True)
    elif args.study == "reprint":
        reprint(args)
    elif args.study in take.SHOOTS:
        shoot(args)
    elif args.study == "portrait":
        portrait(args)


if __name__ == "__main__":
    main()
