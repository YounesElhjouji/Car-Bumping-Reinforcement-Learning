//! Small 2D math kit. Every transcendental goes through `libm` (pure Rust) so the
//! sim produces bit-identical results natively and in WebAssembly.

use core::f32::consts::{PI, TAU};
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2 {
    pub x: f32,
    pub y: f32,
}

impl V2 {
    pub const ZERO: V2 = V2 { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline]
    pub fn dot(self, o: V2) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn cross(self, o: V2) -> f32 {
        self.x * o.y - self.y * o.x
    }
    #[inline]
    pub fn len2(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.len2().sqrt()
    }
    /// Rotate 90° (counter-clockwise in a y-up frame, clockwise on screen).
    #[inline]
    pub fn perp(self) -> V2 {
        V2::new(-self.y, self.x)
    }
    #[inline]
    pub fn norm_or(self, fallback: V2) -> V2 {
        let l = self.len();
        if l > 1e-6 { self * (1.0 / l) } else { fallback }
    }
    #[inline]
    pub fn from_angle(a: f32) -> V2 {
        V2::new(cos(a), sin(a))
    }
    #[inline]
    pub fn angle(self) -> f32 {
        atan2(self.y, self.x)
    }
}

impl Add for V2 {
    type Output = V2;
    #[inline]
    fn add(self, o: V2) -> V2 {
        V2::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for V2 {
    type Output = V2;
    #[inline]
    fn sub(self, o: V2) -> V2 {
        V2::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for V2 {
    type Output = V2;
    #[inline]
    fn mul(self, s: f32) -> V2 {
        V2::new(self.x * s, self.y * s)
    }
}
impl Neg for V2 {
    type Output = V2;
    #[inline]
    fn neg(self) -> V2 {
        V2::new(-self.x, -self.y)
    }
}
impl AddAssign for V2 {
    #[inline]
    fn add_assign(&mut self, o: V2) {
        self.x += o.x;
        self.y += o.y;
    }
}
impl SubAssign for V2 {
    #[inline]
    fn sub_assign(&mut self, o: V2) {
        self.x -= o.x;
        self.y -= o.y;
    }
}

/// Velocity of a point at offset `r` due to angular velocity `w`.
#[inline]
pub fn wcross(w: f32, r: V2) -> V2 {
    V2::new(-w * r.y, w * r.x)
}

#[inline]
pub fn sin(x: f32) -> f32 {
    libm::sinf(x)
}
#[inline]
pub fn cos(x: f32) -> f32 {
    libm::cosf(x)
}
#[inline]
pub fn atan2(y: f32, x: f32) -> f32 {
    libm::atan2f(y, x)
}
#[inline]
pub fn tanh(x: f32) -> f32 {
    libm::tanhf(x)
}

#[inline]
pub fn exp(x: f32) -> f32 {
    libm::expf(x)
}

pub fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let mut a = a;
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Closest points between segments p1-q1 and p2-q2 (Ericson, RTCD 5.1.9),
/// with a midpoint-of-overlap rule for parallel segments so side-by-side
/// cars push at their centres instead of at an arbitrary end.
pub fn closest_seg_seg(p1: V2, q1: V2, p2: V2, q2: V2) -> (V2, V2) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len2();
    let e = d2.len2();
    let f = d2.dot(r);
    let c = d1.dot(r);
    let b = d1.dot(d2);
    let denom = a * e - b * b;
    let mut s = if denom > 1e-6 * a * e {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        let t0 = (p2 - p1).dot(d1) / a;
        let t1 = (q2 - p1).dot(d1) / a;
        let lo = t0.min(t1).max(0.0);
        let hi = t0.max(t1).min(1.0);
        ((lo + hi) * 0.5).clamp(0.0, 1.0)
    };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Closest point to `p` on segment a-b (handles a == b).
pub fn closest_pt_seg(p: V2, a: V2, b: V2) -> V2 {
    let d = b - a;
    let l2 = d.len2();
    if l2 < 1e-9 {
        return a;
    }
    let t = ((p - a).dot(d) / l2).clamp(0.0, 1.0);
    a + d * t
}

/// Closest points between segment p1-q1 and segment p2-q2, where either may be a point.
pub fn closest_seg_seg_safe(p1: V2, q1: V2, p2: V2, q2: V2) -> (V2, V2) {
    let a = (q1 - p1).len2();
    let e = (q2 - p2).len2();
    if a < 1e-9 && e < 1e-9 {
        return (p1, p2);
    }
    if e < 1e-9 {
        return (closest_pt_seg(p2, p1, q1), p2);
    }
    if a < 1e-9 {
        return (p1, closest_pt_seg(p1, p2, q2));
    }
    closest_seg_seg(p1, q1, p2, q2)
}

/// Distance along unit ray (o, d) to circle (c, r) from outside; None if missed or behind.
pub fn ray_circle(o: V2, d: V2, c: V2, r: f32) -> Option<f32> {
    let m = o - c;
    let b = m.dot(d);
    let cc = m.len2() - r * r;
    if cc <= 0.0 {
        return Some(0.0); // starting inside
    }
    if b > 0.0 {
        return None;
    }
    let disc = b * b - cc;
    if disc < 0.0 {
        return None;
    }
    Some(-b - disc.sqrt())
}

/// Distance along unit ray (o, d) to segment a-b; None if missed or behind.
pub fn ray_seg(o: V2, d: V2, a: V2, b: V2) -> Option<f32> {
    let e = b - a;
    let den = d.cross(e);
    if den.abs() < 1e-9 {
        return None;
    }
    let w = a - o;
    let t = w.cross(e) / den;
    let u = w.cross(d) / den;
    if t >= 0.0 && (0.0..=1.0).contains(&u) { Some(t) } else { None }
}

/// Distance along unit ray (o, d) to capsule (a, b, r).
pub fn ray_capsule(o: V2, d: V2, a: V2, b: V2, r: f32) -> Option<f32> {
    let mut best: Option<f32> = None;
    let mut take = |t: Option<f32>| {
        if let Some(t) = t
            && best.is_none_or(|b| t < b)
        {
            best = Some(t);
        }
    };
    take(ray_circle(o, d, a, r));
    let e = b - a;
    if e.len2() > 1e-9 {
        take(ray_circle(o, d, b, r));
        let n = e.norm_or(V2::new(1.0, 0.0)).perp() * r;
        take(ray_seg(o, d, a + n, b + n));
        take(ray_seg(o, d, a - n, b - n));
    }
    best
}
