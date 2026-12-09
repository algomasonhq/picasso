//! Colours and widget styles (dark, as in the approved mockup).

use iced::widget::{button, container, text_input};
use iced::{Background, Border, Color, Shadow, Theme, Vector, color};

pub const BG: Color = color!(0x11_12_14);
pub const PANEL: Color = color!(0x18_19_1c);
pub const PANEL2: Color = color!(0x1f_20_24);
pub const LINE: Color = color!(0x2c_2e_33);
pub const TEXT: Color = color!(0xe6_e6_e8);
pub const DIM: Color = color!(0x9a_9c_a3);
pub const ACCENT: Color = color!(0x6e_a8_fe);
pub const ACCENT_DARK: Color = color!(0x3d_6f_d1);
pub const OK: Color = color!(0x4c_c3_8a);
pub const WARN: Color = color!(0xf0_a1_4a);
pub const BAD: Color = color!(0xef_6b_6b);

/// The app theme.
pub fn theme() -> Theme {
    Theme::custom(
        "Picasso",
        iced::theme::Palette {
            background: BG,
            text: TEXT,
            primary: ACCENT_DARK,
            success: OK,
            warning: WARN,
            danger: BAD,
        },
    )
}

fn border(color: Color, radius: f32) -> Border {
    Border {
        color,
        width: 1.0,
        radius: radius.into(),
    }
}

/// A side panel or bar.
pub fn panel(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        ..container::Style::default()
    }
}

/// A bordered box, e.g. one add-on row.
pub fn boxed(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL2.into()),
        border: border(LINE, 6.0),
        ..container::Style::default()
    }
}

/// An image frame with a thin border.
pub fn frame(_: &Theme) -> container::Style {
    container::Style {
        background: Some(color!(0x16_17_1a).into()),
        border: border(LINE, 8.0),
        ..container::Style::default()
    }
}

/// A small dark label drawn over an image.
pub fn badge(_: &Theme) -> container::Style {
    container::Style {
        background: Some(Color::from_rgba8(0, 0, 0, 0.7).into()),
        border: Border {
            radius: 4.0.into(),
            ..Border::default()
        },
        ..container::Style::default()
    }
}

/// A coloured notice box.
pub fn banner(tone: Color) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        text_color: Some(tone),
        background: Some(Color { a: 0.08, ..tone }.into()),
        border: border(Color { a: 0.35, ..tone }, 8.0),
        ..container::Style::default()
    }
}

/// A dialog window.
pub fn dialog(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        border: border(LINE, 10.0),
        shadow: Shadow {
            color: Color::from_rgba8(0, 0, 0, 0.5),
            offset: Vector::new(0.0, 8.0),
            blur_radius: 24.0,
        },
        ..container::Style::default()
    }
}

/// The dimmed backdrop behind a dialog.
pub fn backdrop(_: &Theme) -> container::Style {
    container::Style {
        background: Some(Color::from_rgba8(0, 0, 0, 0.7).into()),
        ..container::Style::default()
    }
}

/// A card in the model browser; highlighted when in use.
pub fn card(current: bool) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        background: Some(PANEL2.into()),
        border: border(if current { ACCENT } else { LINE }, 10.0),
        ..container::Style::default()
    }
}

/// Plain bordered button.
pub fn secondary(_: &Theme, status: button::Status) -> button::Style {
    let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
    button::Style {
        background: Some(PANEL2.into()),
        text_color: if status == button::Status::Disabled {
            Color { a: 0.45, ..TEXT }
        } else {
            TEXT
        },
        border: border(if hovered { color!(0x44_48_51) } else { LINE }, 6.0),
        ..button::Style::default()
    }
}

/// The main action (Generate, Import…).
pub fn primary(_: &Theme, status: button::Status) -> button::Style {
    let background = match status {
        button::Status::Hovered | button::Status::Pressed => color!(0x4a_7d_e0),
        // Grey, not a faded blue: it must not look clickable.
        button::Status::Disabled => PANEL2,
        button::Status::Active => ACCENT_DARK,
    };
    button::Style {
        background: Some(background.into()),
        text_color: if status == button::Status::Disabled {
            DIM
        } else {
            Color::WHITE
        },
        border: border(background, 6.0),
        ..button::Style::default()
    }
}

/// A destructive action (Delete).
pub fn danger(_: &Theme, status: button::Status) -> button::Style {
    let background = match status {
        button::Status::Hovered | button::Status::Pressed => color!(0xb8_3f_3f),
        _ => color!(0x8f_2f_2f),
    };
    button::Style {
        background: Some(background.into()),
        text_color: Color::WHITE,
        border: border(background, 6.0),
        ..button::Style::default()
    }
}

/// A borderless icon or text button.
pub fn ghost(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: None,
        text_color: match status {
            button::Status::Hovered | button::Status::Pressed => TEXT,
            _ => DIM,
        },
        ..button::Style::default()
    }
}

/// A toggle that lights up when on (seed lock, chips).
pub fn toggle(on: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| {
        let base = secondary(theme, status);
        if on {
            button::Style {
                background: Some(color!(0x22_30_4a).into()),
                text_color: TEXT,
                border: border(ACCENT_DARK, 6.0),
                ..base
            }
        } else {
            button::Style {
                text_color: DIM,
                ..base
            }
        }
    }
}

/// A button that is just an area (cards, thumbnails).
pub fn bare(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: matches!(status, button::Status::Hovered)
            .then(|| Background::Color(color!(0x26_28_2d))),
        text_color: TEXT,
        ..button::Style::default()
    }
}

/// A history thumbnail, outlined when shown.
pub fn thumb(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, _| button::Style {
        background: None,
        border: Border {
            color: if active { ACCENT } else { Color::TRANSPARENT },
            width: 2.0,
            radius: 4.0.into(),
        },
        ..button::Style::default()
    }
}

/// Inputs on the dark background; red border when the value is unusable.
pub fn input(valid: bool) -> impl Fn(&Theme, text_input::Status) -> text_input::Style {
    move |theme, status| {
        let base = text_input::default(theme, status);
        let focused = matches!(status, text_input::Status::Focused { .. });
        let edge = if !valid {
            BAD
        } else if focused {
            ACCENT_DARK
        } else {
            LINE
        };
        text_input::Style {
            background: BG.into(),
            border: border(edge, 6.0),
            ..base
        }
    }
}
