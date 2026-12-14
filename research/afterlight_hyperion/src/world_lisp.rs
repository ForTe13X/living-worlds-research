//! Homoiconic AFTERLIGHT-LISP — Declarative 3D World, Material, Lighting & Lookdev Compiler
//!
//! Turns architectural S-expressions (`specs/piscine_des_ormes.lisp`) into verified 3D geometry,
//! physically bounded PBR materials (strict energy conservation rho < 0.96!), sun/shaft lighting,
//! and bodycam post-processing defaults (`WORLD = f(lisp-spec)`).
//! Includes bounded `defmacro` expansion + adversarial static safety verifier (0 UB).

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum SExpr {
    Num(f64),
    Sym(String),
    Str(String),
    List(Vec<SExpr>),
}

impl SExpr {
    pub fn as_sym(&self) -> Option<&str> {
        match self { SExpr::Sym(s) => Some(s), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self { SExpr::Str(s) => Some(s), _ => None }
    }
    pub fn as_num(&self) -> Option<f64> {
        match self { SExpr::Num(n) => Some(*n), _ => None }
    }
}

pub fn parse_sexprs(src: &str) -> Result<Vec<SExpr>, String> {
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b';' {
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
            continue;
        }
        if c == b'(' || c == b')' {
            tokens.push((c as char).to_string());
            i += 1;
            continue;
        }
        if c == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' { i += 1; }
            if i >= bytes.len() { return Err("unterminated string".into()); }
            let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| "invalid utf8")?;
            tokens.push(format!("\"{s}\""));
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' && bytes[i] != b';' {
            i += 1;
        }
        let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| "invalid utf8")?;
        tokens.push(s.to_string());
    }

    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < tokens.len() {
        out.push(parse_one(&tokens, &mut pos, 0)?);
    }
    Ok(out)
}

fn parse_one(tokens: &[String], pos: &mut usize, depth: usize) -> Result<SExpr, String> {
    if depth > 48 { return Err("nesting limit exceeded".into()); }
    if *pos >= tokens.len() { return Err("unexpected EOF".into()); }
    let tok = &tokens[*pos];
    *pos += 1;
    if tok == "(" {
        let mut items = Vec::new();
        while *pos < tokens.len() && tokens[*pos] != ")" {
            items.push(parse_one(tokens, pos, depth + 1)?);
        }
        if *pos >= tokens.len() { return Err("unclosed '('".into()); }
        *pos += 1;
        Ok(SExpr::List(items))
    } else if tok == ")" {
        Err("unexpected ')'".into())
    } else if tok.starts_with('"') && tok.ends_with('"') && tok.len() >= 2 {
        Ok(SExpr::Str(tok[1..tok.len() - 1].to_string()))
    } else if let Ok(v) = tok.parse::<f64>() {
        if !v.is_finite() {
            return Err(format!("non-finite numeric literal '{tok}' rejected"));
        }
        Ok(SExpr::Num(v))
    } else {
        let low = tok.to_ascii_lowercase();
        if low == "nan" || low == "inf" || low == "-inf" || low == "infinity" {
            return Err(format!("non-finite numeric symbol '{tok}' rejected"));
        }
        Ok(SExpr::Sym(tok.clone()))
    }
}

#[derive(Debug, Clone)]
pub struct LispMacro {
    pub params: Vec<String>,
    pub body: SExpr,
}

fn subst_expr(expr: &SExpr, env: &HashMap<String, SExpr>) -> SExpr {
    match expr {
        SExpr::Sym(s) => env.get(s).cloned().unwrap_or_else(|| expr.clone()),
        SExpr::List(xs) => {
            // Evaluate simple arithmetic (+ a b), (* a b) inside macros!
            if xs.len() == 3 {
                if let Some(op) = xs[0].as_sym() {
                    let a = subst_expr(&xs[1], env);
                    let b = subst_expr(&xs[2], env);
                    if let (Some(na), Some(nb)) = (a.as_num(), b.as_num()) {
                        let res = match op {
                            "+" => Some(na + nb),
                            "-" => Some(na - nb),
                            "*" => Some(na * nb),
                            "/" if nb.abs() > 1e-9 => Some(na / nb),
                            _ => None,
                        };
                        if let Some(v) = res {
                            if v.is_finite() { return SExpr::Num(v); }
                        }
                    }
                    return SExpr::List(vec![xs[0].clone(), a, b]);
                }
            }
            SExpr::List(xs.iter().map(|x| subst_expr(x, env)).collect())
        }
        _ => expr.clone(),
    }
}

fn expand_macros(expr: &SExpr, macros: &HashMap<String, LispMacro>, depth: usize) -> Result<SExpr, String> {
    if depth > 20 {
        return Err("macro expansion depth limit exceeded (recursive macro bomb blocked)".into());
    }
    match expr {
        SExpr::List(xs) if !xs.is_empty() => {
            if let Some(head) = xs[0].as_sym() {
                if let Some(m) = macros.get(head) {
                    if xs.len() - 1 != m.params.len() {
                        return Err(format!("macro '{head}' arity mismatch"));
                    }
                    let mut env = HashMap::new();
                    for (p, arg) in m.params.iter().zip(xs[1..].iter()) {
                        env.insert(p.clone(), expand_macros(arg, macros, depth + 1)?);
                    }
                    let expanded = subst_expr(&m.body, &env);
                    return expand_macros(&expanded, macros, depth + 1);
                }
            }
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(expand_macros(x, macros, depth + 1)?);
            }
            Ok(SExpr::List(out))
        }
        _ => Ok(expr.clone()),
    }
}

#[derive(Debug, Clone)]
pub struct LispWorldSpec {
    pub id: String,
    pub title: String,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sky_color: [f32; 3],
    pub bounce_warmth: [f32; 3],
    pub wall_albedo: [f32; 3],
    pub tile_albedo: [f32; 3],
    pub deck_albedo: [f32; 3],
    pub shaft_density: f32,
    pub puddle_level: f32,
    pub default_exposure_ev: f32,
    pub default_bodycam: f32,
    pub window_bays_z: Vec<f32>,
    pub column_bays_z: Vec<f32>,
    pub extra_crates: Vec<([f32; 3], [f32; 3])>,
    pub macro_expansions: usize,
}

impl Default for LispWorldSpec {
    fn default() -> Self {
        Self {
            id: "piscine_des_ormes".into(),
            title: "Piscine des Ormes — Golden Hour".into(),
            sun_azimuth_deg: -62.0,
            sun_elevation_deg: 26.0,
            sun_color: [1.00, 0.84, 0.58],
            sun_intensity: 5.4,
            sky_color: [0.36, 0.54, 0.78],
            bounce_warmth: [1.00, 0.80, 0.54],
            wall_albedo: [0.56, 0.51, 0.44],
            tile_albedo: [0.24, 0.48, 0.46],
            deck_albedo: [0.58, 0.52, 0.42],
            shaft_density: 0.46,
            puddle_level: 0.55,
            default_exposure_ev: 0.0,
            default_bodycam: 1.0,
            window_bays_z: vec![-11.0, -7.2, -3.4, 0.4, 4.2, 8.0, 11.8],
            column_bays_z: vec![-10.5, -5.8, -1.1, 3.6, 8.3, 13.0],
            extra_crates: Vec::new(),
            macro_expansions: 0,
        }
    }
}

const ALLOWED_TOP_FORMS: &[&str] = &[
    "defmacro", "defworld", "deflight", "defmaterial", "defpost", "defbay-windows", "defbay-columns", "defprop-box",
];

fn verify_albedo(rgb: [f32; 3], name: &str) -> Result<[f32; 3], String> {
    for c in rgb {
        if !c.is_finite() || !(0.01..=0.95).contains(&c) {
            return Err(format!("albedo '{name}' component {c} violates physical energy conservation (must be in [0.01, 0.95])"));
        }
    }
    Ok(rgb)
}

fn read_vec3(xs: &[SExpr], start: usize) -> Result<[f32; 3], String> {
    if xs.len() < start + 3 {
        return Err("expected 3 numeric components".into());
    }
    let a = xs[start].as_num().ok_or("non-numeric x")? as f32;
    let b = xs[start + 1].as_num().ok_or("non-numeric y")? as f32;
    let c = xs[start + 2].as_num().ok_or("non-numeric z")? as f32;
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Err("non-finite vec3".into());
    }
    Ok([a, b, c])
}

/// Compile and statically verify an AFTERLIGHT-LISP 3D world specification.
pub fn compile_world_lisp(src: &str) -> Result<LispWorldSpec, String> {
    let raw_forms = parse_sexprs(src)?;
    if raw_forms.is_empty() {
        return Err("empty Lisp world specification".into());
    }
    let mut macros: HashMap<String, LispMacro> = HashMap::new();
    let mut spec = LispWorldSpec::default();
    let mut custom_windows = Vec::new();
    let mut custom_columns = Vec::new();
    let mut saw_world = false;

    for form in &raw_forms {
        let SExpr::List(xs) = form else {
            return Err("top-level form must be an S-expression list".into());
        };
        let head = xs.first().and_then(|e| e.as_sym()).ok_or("missing operator symbol")?;
        if head == "defmacro" {
            if xs.len() != 4 { return Err("malformed defmacro".into()); }
            let name = xs[1].as_sym().ok_or("macro name must be symbol")?.to_string();
            let SExpr::List(p_list) = &xs[2] else { return Err("macro params must be list".into()); };
            let mut params = Vec::new();
            for p in p_list {
                params.push(p.as_sym().ok_or("macro param must be symbol")?.to_string());
            }
            macros.insert(name, LispMacro { params, body: xs[3].clone() });
            continue;
        }
        let expanded = expand_macros(form, &macros, 0)?;
        if macros.contains_key(head) {
            spec.macro_expansions += 1;
        }
        let SExpr::List(exs) = &expanded else { return Err("expanded form must be list".into()); };
        let ehead = exs.first().and_then(|e| e.as_sym()).ok_or("expanded form missing head")?;
        if !ALLOWED_TOP_FORMS.contains(&ehead) {
            return Err(format!("forbidden operator '{ehead}' blocked by static world verifier"));
        }

        match ehead {
            "defworld" => {
                saw_world = true;
                if let Some(id) = exs.get(1).and_then(|e| e.as_sym().or_else(|| e.as_str())) {
                    spec.id = id.to_string();
                }
                if let Some(t) = exs.get(2).and_then(|e| e.as_str()) {
                    spec.title = t.to_string();
                }
            }
            "deflight" => {
                for clause in &exs[1..] {
                    let SExpr::List(kv) = clause else { continue };
                    match kv.first().and_then(|e| e.as_sym()).unwrap_or("") {
                        "azimuth" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad azimuth")? as f32;
                            if !(-180.0..=180.0).contains(&v) { return Err("azimuth out of bounds".into()); }
                            spec.sun_azimuth_deg = v;
                        }
                        "elevation" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad elevation")? as f32;
                            if !(4.0..=85.0).contains(&v) { return Err("elevation must be in [4, 85] deg".into()); }
                            spec.sun_elevation_deg = v;
                        }
                        "intensity" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad intensity")? as f32;
                            if !(0.1..=20.0).contains(&v) { return Err("sun intensity out of physical range".into()); }
                            spec.sun_intensity = v;
                        }
                        "sun-color" => spec.sun_color = read_vec3(kv, 1)?,
                        "sky-color" => spec.sky_color = read_vec3(kv, 1)?,
                        "bounce-tint" => spec.bounce_warmth = read_vec3(kv, 1)?,
                        "shaft-density" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad shaft-density")? as f32;
                            if !(0.0..=2.0).contains(&v) { return Err("shaft-density out of range".into()); }
                            spec.shaft_density = v;
                        }
                        other => return Err(format!("unknown deflight key '{other}'")),
                    }
                }
            }
            "defmaterial" => {
                for clause in &exs[1..] {
                    let SExpr::List(kv) = clause else { continue };
                    match kv.first().and_then(|e| e.as_sym()).unwrap_or("") {
                        "wall" => spec.wall_albedo = verify_albedo(read_vec3(kv, 1)?, "wall")?,
                        "tile" => spec.tile_albedo = verify_albedo(read_vec3(kv, 1)?, "tile")?,
                        "deck" => spec.deck_albedo = verify_albedo(read_vec3(kv, 1)?, "deck")?,
                        "puddle-level" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad puddle-level")? as f32;
                            if !(0.0..=1.0).contains(&v) { return Err("puddle-level must be [0, 1]".into()); }
                            spec.puddle_level = v;
                        }
                        other => return Err(format!("unknown defmaterial key '{other}'")),
                    }
                }
            }
            "defpost" => {
                for clause in &exs[1..] {
                    let SExpr::List(kv) = clause else { continue };
                    match kv.first().and_then(|e| e.as_sym()).unwrap_or("") {
                        "exposure" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad exposure")? as f32;
                            if !(-3.0..=3.0).contains(&v) { return Err("exposure EV out of [-3, 3]".into()); }
                            spec.default_exposure_ev = v;
                        }
                        "bodycam" => {
                            let v = kv.get(1).and_then(|e| e.as_num()).ok_or("bad bodycam")? as f32;
                            if !(0.0..=1.0).contains(&v) { return Err("bodycam must be [0, 1]".into()); }
                            spec.default_bodycam = v;
                        }
                        other => return Err(format!("unknown defpost key '{other}'")),
                    }
                }
            }
            "defbay-windows" => {
                for arg in &exs[1..] {
                    let z = arg.as_num().ok_or("window bay z must be numeric")? as f32;
                    if !(-16.0..=16.0).contains(&z) { return Err("window bay z out of hall bounds".into()); }
                    custom_windows.push(z);
                }
            }
            "defbay-columns" => {
                for arg in &exs[1..] {
                    let z = arg.as_num().ok_or("column bay z must be numeric")? as f32;
                    if !(-16.0..=16.0).contains(&z) { return Err("column bay z out of hall bounds".into()); }
                    custom_columns.push(z);
                }
            }
            "defprop-box" => {
                let mn = read_vec3(exs, 1)?;
                let mx = read_vec3(exs, 4)?;
                if mx[0] <= mn[0] || mx[1] <= mn[1] || mx[2] <= mn[2] {
                    return Err("degenerate or negative-volume prop box rejected".into());
                }
                if spec.extra_crates.len() >= 32 {
                    return Err("prop box cap exceeded".into());
                }
                spec.extra_crates.push((mn, mx));
            }
            _ => {}
        }
    }

    if !saw_world {
        return Err("missing required (defworld <id> <title>) declaration".into());
    }
    if !custom_windows.is_empty() {
        spec.window_bays_z = custom_windows;
    }
    if !custom_columns.is_empty() {
        spec.column_bays_z = custom_columns;
    }
    Ok(spec)
}
