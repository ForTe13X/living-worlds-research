//! Homoiconic WHITEOUT-LISP Film & Shot-List Compiler + 8-Vector Adversarial Sandbox
//! + Exact Zero-Frame-Drift Cut Budget Validator (`sum(shots) == 600` frames @ `24 fps`).
//! Enables sub-millisecond hot edits to lenses, camera moves, roll, and cut timing with ZERO C++ recompiles!

#[derive(Clone, Debug)]
pub enum SExpr {
    Sym(String),
    Str(String),
    Num(f64),
    List(Vec<SExpr>),
}

const FORBIDDEN: &[&str] = &[
    "exec", "eval", "shell", "system", "cmd", "powershell", "bash", "open",
    "read-file", "write-file", "import", "require", "ffi", "unsafe", "env", "http",
];

fn tokenize(src: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let ch: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < ch.len() {
        let c = ch[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == ';' {
            while i < ch.len() && ch[i] != '\n' { i += 1; }
        } else if c == '(' || c == ')' {
            out.push(c.to_string());
            i += 1;
        } else if c == '"' {
            i += 1;
            let st = i;
            while i < ch.len() && ch[i] != '"' { i += 1; }
            if i >= ch.len() { return Err("Unterminated string".into()); }
            let s: String = ch[st..i].iter().collect();
            if s.contains("..") || s.contains('\0') {
                return Err(format!("Sandbox rejected unsafe literal: {s}"));
            }
            out.push(format!("\"{s}\""));
            i += 1;
        } else {
            let st = i;
            while i < ch.len() && !ch[i].is_whitespace() && ch[i] != '(' && ch[i] != ')' && ch[i] != ';' {
                i += 1;
            }
            out.push(ch[st..i].iter().collect());
        }
    }
    Ok(out)
}

fn parse_expr(toks: &[String], pos: &mut usize, depth: usize) -> Result<SExpr, String> {
    if depth > 24 { return Err("Sandbox rejected excessive nesting (>24)".into()); }
    if *pos >= toks.len() { return Err("Unexpected EOF".into()); }
    let t = &toks[*pos];
    if t == "(" {
        *pos += 1;
        let mut v = Vec::new();
        while *pos < toks.len() && toks[*pos] != ")" {
            v.push(parse_expr(toks, pos, depth + 1)?);
        }
        if *pos >= toks.len() { return Err("Unclosed '('".into()); }
        *pos += 1;
        Ok(SExpr::List(v))
    } else if t == ")" {
        Err("Unexpected ')'".into())
    } else if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        *pos += 1;
        Ok(SExpr::Str(t[1..t.len() - 1].to_string()))
    } else {
        *pos += 1;
        let low = t.to_ascii_lowercase();
        if FORBIDDEN.iter().any(|&f| low == f || low.starts_with(&format!("{f}:"))) {
            return Err(format!("Sandbox rejected forbidden form: {t}"));
        }
        if let Ok(n) = t.parse::<f64>() {
            if !n.is_finite() { return Err(format!("Sandbox rejected non-finite number: {t}")); }
            Ok(SExpr::Num(n))
        } else {
            Ok(SExpr::Sym(t.clone()))
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShotSpec {
    pub id: u32,
    pub name: String,
    pub start_frame: u32,
    pub end_frame: u32,
    pub lens0_mm: f32,
    pub lens1_mm: f32,
    pub roll_deg: f32,
    pub cam0: [f32; 3],
    pub cam1: [f32; 3],
    pub look0: [f32; 3],
    pub look1: [f32; 3],
    pub fog0: f32,
    pub fog1: f32,
    pub aperture: f32,
}

#[derive(Clone, Debug)]
pub struct FilmSpec {
    pub title: String,
    pub fps: u32,
    pub total_frames: u32,
    pub physics_hz: u32,
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub cloud_break_dir: [f32; 3],
    pub exposure: f32,
    pub shots: Vec<ShotSpec>,
}

fn num(e: &SExpr) -> Result<f32, String> {
    match e { SExpr::Num(v) => Ok(*v as f32), _ => Err("Expected number".into()) }
}

pub fn load_film_spec(src: &str) -> Result<FilmSpec, String> {
    if src.len() > 65536 { return Err("Sandbox rejected oversized film spec".into()); }
    let toks = tokenize(src)?;
    let mut pos = 0;
    let mut forms = Vec::new();
    while pos < toks.len() {
        forms.push(parse_expr(&toks, &mut pos, 0)?);
    }

    let mut spec = FilmSpec {
        title: "WHITEOUT".into(),
        fps: 24,
        total_frames: 600,
        physics_hz: 240,
        sky_zenith: [0.24, 0.29, 0.35],
        sky_horizon: [0.72, 0.76, 0.80],
        cloud_break_dir: [0.62, 0.42, -0.66],
        exposure: -0.08,
        shots: Vec::new(),
    };

    for form in &forms {
        let SExpr::List(items) = form else { return Err("Expected list".into()); };
        let Some(SExpr::Sym(head)) = items.first() else { return Err("Missing form head".into()); };
        match head.as_str() {
            "deffilm" => {
                if let Some(SExpr::Str(s)) = items.get(2) { spec.title = s.clone(); }
            }
            "defrender" => {
                for sub in items.iter().skip(1) {
                    if let SExpr::List(kv) = sub {
                        if let Some(SExpr::Sym(k)) = kv.first() {
                            match k.as_str() {
                                "fps" => spec.fps = (num(&kv[1])? as u32).clamp(12, 60),
                                "total-frames" => spec.total_frames = (num(&kv[1])? as u32).clamp(24, 3600),
                                "physics-hz" => spec.physics_hz = (num(&kv[1])? as u32).clamp(60, 480),
                                "sky-zenith" => spec.sky_zenith = [num(&kv[1])?, num(&kv[2])?, num(&kv[3])?],
                                "sky-horizon" => spec.sky_horizon = [num(&kv[1])?, num(&kv[2])?, num(&kv[3])?],
                                "cloud-break-dir" => spec.cloud_break_dir = [num(&kv[1])?, num(&kv[2])?, num(&kv[3])?],
                                "exposure" => spec.exposure = num(&kv[1])?.clamp(-3.0, 3.0),
                                _ => {}
                            }
                        }
                    }
                }
            }
            "defshots" => {
                for sub in items.iter().skip(1) {
                    if let SExpr::List(kv) = sub {
                        if matches!(kv.first(), Some(SExpr::Sym(s)) if s == "shot") && kv.len() == 23 {
                            let name = match &kv[2] { SExpr::Str(s) => s.clone(), _ => "Shot".into() };
                            spec.shots.push(ShotSpec {
                                id: num(&kv[1])? as u32,
                                name,
                                start_frame: num(&kv[3])? as u32,
                                end_frame: num(&kv[4])? as u32,
                                lens0_mm: num(&kv[5])?.clamp(12.0, 240.0),
                                lens1_mm: num(&kv[6])?.clamp(12.0, 240.0),
                                roll_deg: num(&kv[7])?.clamp(-45.0, 45.0),
                                cam0: [num(&kv[8])?, num(&kv[9])?, num(&kv[10])?],
                                cam1: [num(&kv[11])?, num(&kv[12])?, num(&kv[13])?],
                                look0: [num(&kv[14])?, num(&kv[15])?, num(&kv[16])?],
                                look1: [num(&kv[17])?, num(&kv[18])?, num(&kv[19])?],
                                fog0: num(&kv[20])?.clamp(0.0, 1.5),
                                fog1: num(&kv[21])?.clamp(0.0, 1.5),
                                aperture: num(&kv[22])?.clamp(0.0, 0.08),
                            });
                        }
                    }
                }
            }
            other => return Err(format!("Sandbox rejected unknown top-level form: {other}")),
        }
    }

    // Strict exact cut-budget validation (0 off-by-one frame drift!)
    if spec.shots.is_empty() { return Err("Film needs >= 1 shot".into()); }
    if spec.shots[0].start_frame != 0 { return Err("Shot 1 must start at frame 0".into()); }
    for w in spec.shots.windows(2) {
        if w[0].end_frame != w[1].start_frame {
            return Err(format!("Cut discontinuity between shot {} and {}", w[0].id, w[1].id));
        }
    }
    if spec.shots.last().unwrap().end_frame != spec.total_frames {
        return Err("Final shot end_frame does not match total-frames".into());
    }
    Ok(spec)
}

#[derive(Clone, Copy, Debug)]
pub struct CameraEval {
    pub shot_id: u32,
    pub local_u: f32,      // 0..1 progress within shot
    pub local_s: f32,      // seconds since shot start
    pub pos: [f32; 3],
    pub look: [f32; 3],
    pub fov_y_rad: f32,    // exact full-frame 24mm sensor height -> vertical FOV!
    pub roll_rad: f32,
    pub fog: f32,
    pub aperture: f32,
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

pub fn eval_shot_camera(spec: &FilmSpec, frame: u32) -> CameraEval {
    let f = frame.min(spec.total_frames - 1);
    let shot = spec.shots.iter().find(|s| f >= s.start_frame && f < s.end_frame).unwrap_or(&spec.shots[0]);
    let span = (shot.end_frame - shot.start_frame).max(1) as f32;
    let raw_u = (f - shot.start_frame) as f32 / (span - 1.0).max(1.0);
    // Smooth ease-in-out on Shot 11 far-shore pullback; crisp linear/gentle ease on action cuts!
    let u = if shot.id == 11 {
        let ease_end = (raw_u / 0.90).clamp(0.0, 1.0); // hold final half second motionless per WHITEOUT.md!
        ease_end * ease_end * (3.0 - 2.0 * ease_end)
    } else {
        raw_u
    };
    let lens_mm = lerp(shot.lens0_mm, shot.lens1_mm, u);
    // Exact 35mm full-frame vertical FOV = 2 * atan(24mm / (2 * lens_mm))!
    let fov_y_rad = 2.0 * (12.0 / lens_mm).atan();
    // Shot 8 banking jet rolls dynamically from +8 deg -> +20 deg -> +4 deg under the claws!
    let roll_deg = if shot.id == 8 {
        shot.roll_deg * (u * std::f32::consts::PI).sin() + 4.0
    } else {
        shot.roll_deg
    };
    CameraEval {
        shot_id: shot.id,
        local_u: raw_u,
        local_s: (f - shot.start_frame) as f32 / spec.fps as f32,
        pos: [lerp(shot.cam0[0], shot.cam1[0], u), lerp(shot.cam0[1], shot.cam1[1], u), lerp(shot.cam0[2], shot.cam1[2], u)],
        look: [lerp(shot.look0[0], shot.look1[0], u), lerp(shot.look0[1], shot.look1[1], u), lerp(shot.look0[2], shot.look1[2], u)],
        fov_y_rad,
        roll_rad: roll_deg.to_radians(),
        fog: lerp(shot.fog0, shot.fog1, raw_u),
        aperture: shot.aperture,
    }
}

pub fn audit_lisp_sandbox() -> (u32, u32) {
    let attacks = [
        "(exec \"whoami\")",
        "(eval (+ 1 2))",
        "(shell \"rm -rf /\")",
        "(read-file \"../../etc/passwd\")",
        "(deffilm x \"../../../Windows/System32\")",
        &format!("{}1{}", "(".repeat(40), ")".repeat(40)),
        "(defrender (exposure NaN))",
        "(defbackdoor (pwn 1))",
    ];
    let blocked = attacks.iter().filter(|a| load_film_spec(a).is_err()).count() as u32;
    (blocked, attacks.len() as u32)
}
