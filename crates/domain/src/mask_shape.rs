//! Masks described in words and numbers rather than painted: what an LLM (or
//! a script) can give. Positions are shares of the picture, 0–1, from its
//! top-left corner, so they don't depend on its size.

use serde::{Deserialize, Serialize};

/// One area to repaint.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum MaskShape {
    /// A rectangle: its left, top, width and height.
    Box {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// The ellipse inside that rectangle.
    Ellipse {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// A strip along one side, `amount` of the picture deep ("left half" =
    /// left, 0.5).
    Side { side: Side, amount: f64 },
}

/// A side of the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
    Top,
    Bottom,
}

impl MaskShape {
    /// Whether the point (`u`, `v`), as shares of the picture, is inside.
    #[must_use]
    pub fn contains(self, u: f64, v: f64) -> bool {
        match self {
            Self::Box {
                x,
                y,
                width,
                height,
            } => (x..x + width).contains(&u) && (y..y + height).contains(&v),
            Self::Ellipse {
                x,
                y,
                width,
                height,
            } => {
                let (rx, ry) = (width / 2.0, height / 2.0);
                if rx <= 0.0 || ry <= 0.0 {
                    return false;
                }
                let (dx, dy) = ((u - x - rx) / rx, (v - y - ry) / ry);
                dx * dx + dy * dy <= 1.0
            }
            Self::Side { side, amount } => match side {
                Side::Left => u < amount,
                Side::Right => u >= 1.0 - amount,
                Side::Top => v < amount,
                Side::Bottom => v >= 1.0 - amount,
            },
        }
    }

    /// What is wrong with the numbers, if anything.
    ///
    /// # Errors
    /// A size that is not positive, or a value far outside 0–1.
    pub fn check(self) -> Result<(), String> {
        let share = |name: &str, v: f64| {
            if v.is_finite() && (-1.0..=2.0).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v}: use a share of the picture, 0–1"))
            }
        };
        match self {
            Self::Box {
                x,
                y,
                width,
                height,
            }
            | Self::Ellipse {
                x,
                y,
                width,
                height,
            } => {
                share("x", x)?;
                share("y", y)?;
                share("width", width)?;
                share("height", height)?;
                if width <= 0.0 || height <= 0.0 {
                    return Err("width and height must be above 0".to_owned());
                }
                Ok(())
            }
            Self::Side { amount, .. } => {
                share("amount", amount)?;
                if amount <= 0.0 {
                    return Err("amount must be above 0".to_owned());
                }
                Ok(())
            }
        }
    }
}

impl std::str::FromStr for MaskShape {
    type Err = String;

    /// `box:X,Y,W,H`, `ellipse:X,Y,W,H` (shares 0–1), or a side:
    /// `left`, `right:0.3`, `top half`, `bottom third`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || {
            format!(
                "mask shape \"{s}\": use box:X,Y,W,H, ellipse:X,Y,W,H (0–1), or a side \
                 like left, right:0.3, top half"
            )
        };
        let s = s.trim().to_lowercase();
        let (kind, rest) = s
            .split_once([':', ' '])
            .map_or((s.as_str(), ""), |(k, r)| (k, r.trim()));
        let shape = match kind {
            "box" | "ellipse" => {
                let n = rest
                    .split(',')
                    .map(|v| v.trim().parse::<f64>().map_err(|_| bad()))
                    .collect::<Result<Vec<_>, _>>()?;
                let [x, y, width, height] = n[..] else {
                    return Err(bad());
                };
                if kind == "box" {
                    Self::Box {
                        x,
                        y,
                        width,
                        height,
                    }
                } else {
                    Self::Ellipse {
                        x,
                        y,
                        width,
                        height,
                    }
                }
            }
            "left" | "right" | "top" | "bottom" => {
                let side = match kind {
                    "left" => Side::Left,
                    "right" => Side::Right,
                    "top" => Side::Top,
                    _ => Side::Bottom,
                };
                let amount = match rest {
                    "" | "half" => 0.5,
                    "third" => 1.0 / 3.0,
                    "quarter" => 0.25,
                    n => n.parse().map_err(|_| bad())?,
                };
                Self::Side { side, amount }
            }
            _ => return Err(bad()),
        };
        shape.check()?;
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cover_their_area() {
        let b: MaskShape = "box:0.1,0.2,0.3,0.4".parse().unwrap();
        assert!(b.contains(0.2, 0.3));
        assert!(!b.contains(0.5, 0.3));
        let e: MaskShape = "ellipse:0,0,1,1".parse().unwrap();
        assert!(e.contains(0.5, 0.5));
        assert!(!e.contains(0.02, 0.02), "corner outside the ellipse");
        let left: MaskShape = "left half".parse().unwrap();
        assert!(left.contains(0.4, 0.9) && !left.contains(0.6, 0.1));
        let bottom: MaskShape = "bottom:0.25".parse().unwrap();
        assert!(bottom.contains(0.5, 0.8) && !bottom.contains(0.5, 0.7));
    }

    #[test]
    fn bad_shapes_say_how_to_write_them() {
        assert!("circle".parse::<MaskShape>().is_err());
        assert!("box:0,0,0,0.5".parse::<MaskShape>().is_err());
        assert!("box:0,0,1".parse::<MaskShape>().is_err());
    }

    #[test]
    fn shapes_round_trip_through_toml() {
        #[derive(Serialize, Deserialize)]
        struct Holder {
            shapes: Vec<MaskShape>,
        }
        let holder = Holder {
            shapes: vec![
                MaskShape::Side {
                    side: Side::Left,
                    amount: 0.5,
                },
                "ellipse:0.2,0.2,0.3,0.3".parse().unwrap(),
            ],
        };
        let text = toml::to_string(&holder).unwrap();
        assert!(text.contains("shape = \"side\""), "{text}");
        let back: Holder = toml::from_str(&text).unwrap();
        assert_eq!(back.shapes, holder.shapes);
    }
}
