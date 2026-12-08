//! Python-compatible text: float repr, str repr, list repr, and `json.dumps(indent=2)`.

/// `repr(float)` / `str(float)` in Python 3.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Rust's `{:e}` gives the shortest round-trip digits, like Python's repr.
    // Shortest digit count from Rust's round-trip formatting, then the correctly rounded
    // (ties-to-even) string with that many digits, as CPython's repr does.
    let short = format!("{x:e}");
    let ndig = short
        .split_once('e')
        .unwrap()
        .0
        .chars()
        .filter(|c| c.is_ascii_digit())
        .count();
    let mut s = format!("{x:.prec$e}", prec = ndig - 1);
    if s.parse::<f64>() != Ok(x) {
        s = short;
    }
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    let body = if (-4..16).contains(&exp) {
        if exp >= 0 {
            if n <= exp + 1 {
                format!("{digits}{}.0", "0".repeat((exp + 1 - n) as usize))
            } else {
                let (a, b) = digits.split_at((exp + 1) as usize);
                format!("{a}.{b}")
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let m = if n == 1 {
            digits.clone()
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{m}e{sign}{:02}", exp.abs())
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

/// Python `str(Optional[float])`.
pub fn opt_float(x: Option<f64>) -> String {
    x.map_or_else(|| "None".to_string(), float_repr)
}

pub fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// `repr(str)` in Python 3 (printable non-ASCII kept as is).
pub fn str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// `repr(list[str])`.
pub fn list_repr<S: AsRef<str>>(v: &[S]) -> String {
    let items: Vec<String> = v.iter().map(|s| str_repr(s.as_ref())).collect();
    format!("[{}]", items.join(", "))
}

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(kv) => kv.iter().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            J::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn as_list(&self) -> Option<&[J]> {
        match self {
            J::List(v) => Some(v),
            _ => None,
        }
    }
    pub fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Int(i) => *i != 0,
            J::Float(f) => *f != 0.0,
            J::Str(s) => !s.is_empty(),
            J::List(v) => !v.is_empty(),
            J::Obj(v) => !v.is_empty(),
        }
    }
}

fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn dump(v: &J, level: usize, out: &mut String) {
    let pad = |l: usize| "  ".repeat(l);
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => out.push_str(&i.to_string()),
        J::Float(f) => out.push_str(&if f.is_nan() {
            "NaN".to_string()
        } else if f.is_infinite() {
            if *f > 0.0 {
                "Infinity".to_string()
            } else {
                "-Infinity".to_string()
            }
        } else {
            float_repr(*f)
        }),
        J::Str(s) => json_str(s, out),
        J::List(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&pad(level + 1));
                dump(it, level + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(level));
            out.push(']');
        }
        J::Obj(kv) => {
            if kv.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, it)) in kv.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&pad(level + 1));
                json_str(k, out);
                out.push_str(": ");
                dump(it, level + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(level));
            out.push('}');
        }
    }
}

/// `json.dumps(v, indent=2)` (ensure_ascii, default separators).
pub fn dumps(v: &J) -> String {
    let mut s = String::new();
    dump(v, 0, &mut s);
    s
}

/// Minimal JSON parser (objects keep key order, like Python dicts; duplicate keys: last wins).
pub fn parse_json(text: &str) -> Result<J, String> {
    let b: Vec<char> = text.chars().collect();
    let mut i = 0;
    let v = pv(&b, &mut i)?;
    ws(&b, &mut i);
    if i != b.len() {
        return Err("json.decoder.JSONDecodeError: Extra data".into());
    }
    Ok(v)
}

fn ws(b: &[char], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], ' ' | '\t' | '\n' | '\r') {
        *i += 1;
    }
}

fn err<T>(i: usize) -> Result<T, String> {
    Err(format!("json.decoder.JSONDecodeError at char {i}"))
}

fn pv(b: &[char], i: &mut usize) -> Result<J, String> {
    ws(b, i);
    let Some(&c) = b.get(*i) else { return err(*i) };
    match c {
        '{' => {
            *i += 1;
            let mut kv: Vec<(String, J)> = Vec::new();
            ws(b, i);
            if b.get(*i) == Some(&'}') {
                *i += 1;
                return Ok(J::Obj(kv));
            }
            loop {
                ws(b, i);
                let J::Str(k) = pv(b, i)? else { return err(*i) };
                ws(b, i);
                if b.get(*i) != Some(&':') {
                    return err(*i);
                }
                *i += 1;
                let v = pv(b, i)?;
                match kv.iter_mut().find(|(a, _)| *a == k) {
                    Some(slot) => slot.1 = v,
                    None => kv.push((k, v)),
                }
                ws(b, i);
                match b.get(*i) {
                    Some(',') => *i += 1,
                    Some('}') => {
                        *i += 1;
                        return Ok(J::Obj(kv));
                    }
                    _ => return err(*i),
                }
            }
        }
        '[' => {
            *i += 1;
            let mut v = Vec::new();
            ws(b, i);
            if b.get(*i) == Some(&']') {
                *i += 1;
                return Ok(J::List(v));
            }
            loop {
                v.push(pv(b, i)?);
                ws(b, i);
                match b.get(*i) {
                    Some(',') => *i += 1,
                    Some(']') => {
                        *i += 1;
                        return Ok(J::List(v));
                    }
                    _ => return err(*i),
                }
            }
        }
        '"' => {
            *i += 1;
            let mut s = String::new();
            loop {
                let Some(&c) = b.get(*i) else { return err(*i) };
                *i += 1;
                match c {
                    '"' => return Ok(J::Str(s)),
                    '\\' => {
                        let Some(&e) = b.get(*i) else { return err(*i) };
                        *i += 1;
                        match e {
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            '/' => s.push('/'),
                            'b' => s.push('\u{8}'),
                            'f' => s.push('\u{c}'),
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            'u' => {
                                let hex = |i: &mut usize| -> Result<u32, String> {
                                    let h: String =
                                        b.get(*i..*i + 4).ok_or("bad \\u")?.iter().collect();
                                    *i += 4;
                                    u32::from_str_radix(&h, 16).map_err(|e| e.to_string())
                                };
                                let u = hex(i)?;
                                let cp = if (0xD800..0xDC00).contains(&u)
                                    && b.get(*i) == Some(&'\\')
                                    && b.get(*i + 1) == Some(&'u')
                                {
                                    *i += 2;
                                    let lo = hex(i)?;
                                    0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00)
                                } else {
                                    u
                                };
                                s.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                            }
                            _ => return err(*i),
                        }
                    }
                    c => s.push(c),
                }
            }
        }
        't' if b[*i..].starts_with(&['t', 'r', 'u', 'e']) => {
            *i += 4;
            Ok(J::Bool(true))
        }
        'f' if b[*i..].starts_with(&['f', 'a', 'l', 's', 'e']) => {
            *i += 5;
            Ok(J::Bool(false))
        }
        'n' if b[*i..].starts_with(&['n', 'u', 'l', 'l']) => {
            *i += 4;
            Ok(J::Null)
        }
        _ => {
            let st = *i;
            while *i < b.len() && matches!(b[*i], '-' | '+' | '.' | 'e' | 'E' | '0'..='9') {
                *i += 1;
            }
            let t: String = b[st..*i].iter().collect();
            if t.is_empty() {
                return err(st);
            }
            if t.contains(['.', 'e', 'E']) {
                t.parse()
                    .map(J::Float)
                    .map_err(|_| format!("bad number {t}"))
            } else {
                t.parse().map(J::Int).map_err(|_| format!("bad number {t}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn float_repr_like_python() {
        for (x, s) in [
            (1.0, "1.0"),
            (100.0, "100.0"),
            (1e16, "1e+16"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (123.456, "123.456"),
            (1e22, "1e+22"),
            (1.2345678901234567e-7, "1.2345678901234566e-07"),
            (9999999999999998.0, "9999999999999998.0"),
            (-2.5, "-2.5"),
            (0.5, "0.5"),
        ] {
            assert_eq!(float_repr(x), s, "{x}");
        }
    }
    #[test]
    fn reprs() {
        assert_eq!(str_repr("85.4/98"), "'85.4/98'");
        assert_eq!(str_repr("it's"), "\"it's\"");
        assert_eq!(list_repr(&["a", "b"]), "['a', 'b']");
    }
    #[test]
    fn json_roundtrip() {
        let v = parse_json(r#"{"a": [1, 2.5, "x\u222a"], "b": {}, "c": null, "d": true}"#).unwrap();
        assert_eq!(
            dumps(&v),
            "{\n  \"a\": [\n    1,\n    2.5,\n    \"x\\u222a\"\n  ],\n  \"b\": {},\n  \"c\": null,\n  \"d\": true\n}"
        );
    }
}
