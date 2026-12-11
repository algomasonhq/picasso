//! A picture you can look into: the mouse wheel zooms around the cursor,
//! dragging pans, a double click goes between fit and 1:1. With a "before"
//! picture, a divider shows before on its left and after on its right; drag
//! it to compare.

use std::time::{Duration, Instant};

use iced::keyboard;
use iced::mouse;
use iced::widget::canvas::{self, Action, Event, Frame, Geometry};
use iced::widget::image::Handle;
use iced::{Element, Length, Point, Rectangle, Renderer, Size, Theme};

use crate::message::Message;

/// Most zoom: one picture pixel this many screen pixels wide.
const MOST_PIXEL: f32 = 16.0;
/// Each wheel line zooms by this factor.
const WHEEL_STEP: f32 = 1.2;
/// Two clicks this close together are a double click.
const DOUBLE_CLICK: Duration = Duration::from_millis(350);
/// A press that moves less than this is a click, not a drag.
const CLICK_SLOP: f32 = 4.0;
/// How near the divider a press grabs it.
const GRAB: f32 = 10.0;

/// The picture before a change, and where it sits on the result (picture
/// pixels of the result; the whole result unless the picture was extended).
#[derive(Clone, Debug)]
pub struct Before {
    pub handle: Handle,
    pub place: Rectangle,
}

/// A zoom asked for from outside the picture (buttons, keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomTo {
    /// The whole picture in view.
    Fit,
    /// One picture pixel per screen pixel.
    Actual,
    /// A step closer.
    In,
    /// A step back.
    Out,
}

impl ZoomTo {
    /// The zoom a key asks for: 0 fits, 1 is actual size, + and - step.
    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Some(match key {
            "0" => Self::Fit,
            "1" => Self::Actual,
            "+" | "=" => Self::In,
            "-" => Self::Out,
            _ => return None,
        })
    }
}

/// The viewer's content.
#[derive(Clone, Debug)]
pub struct Viewer {
    picture: Handle,
    size: (u32, u32),
    before: Option<Before>,
    /// Sent by a plain click.
    on_click: Option<Message>,
    /// The latest zoom asked for, numbered so each is applied once.
    request: Option<(u32, ZoomTo)>,
    /// Keys zoom too: 0 fits, 1 is actual size, + and - step.
    keys: bool,
    /// What is shown, when that isn't the picture itself: a playing clip's
    /// frames change while zoom and pan stay.
    key: Option<u64>,
}

/// Builds the viewer for `picture` of `size` pixels.
pub fn viewer<'a>(
    picture: Handle,
    size: (u32, u32),
    before: Option<Before>,
    on_click: Option<Message>,
) -> Element<'a, Message> {
    canvas::Canvas::new(Viewer {
        picture,
        size,
        before,
        on_click,
        request: None,
        keys: false,
        key: None,
    })
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

/// The full-screen viewer's picture: keys zoom it, and `request` is the
/// latest Fit or 1:1 asked for by a button.
/// `key` names what is shown when frames of one clip follow each other.
pub fn photo<'a>(
    picture: Handle,
    size: (u32, u32),
    request: Option<(u32, ZoomTo)>,
    key: Option<u64>,
) -> Element<'a, Message> {
    canvas::Canvas::new(Viewer {
        picture,
        size,
        before: None,
        on_click: None,
        request,
        keys: true,
        key,
    })
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

/// Zoom and pan, kept per picture.
#[derive(Debug, Default)]
pub struct View {
    /// Which picture this view is of; another one starts fitted.
    picture: Option<Handle>,
    /// The viewer's `key` when it had one.
    key: Option<u64>,
    /// 1 = fitted.
    zoom: f32,
    /// The picture point at the middle of the canvas; `None` = its middle.
    focus: Option<Point>,
    /// The divider, as a share of the canvas width.
    split: Option<f32>,
    drag: Drag,
    last_click: Option<Instant>,
    /// The number of the last zoom request applied.
    applied: u32,
}

#[derive(Debug, Default)]
enum Drag {
    #[default]
    None,
    Pan {
        from: Point,
        focus: Point,
        moved: bool,
    },
    Divider,
}

/// Where the picture is on the canvas: its corner and screen pixels per
/// picture pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placement {
    origin: Point,
    scale: f32,
}

impl Placement {
    fn to_picture(self, at: Point) -> Point {
        Point::new(
            (at.x - self.origin.x) / self.scale,
            (at.y - self.origin.y) / self.scale,
        )
    }

    fn rect(self, r: Rectangle) -> Rectangle {
        Rectangle::new(
            Point::new(
                self.origin.x + r.x * self.scale,
                self.origin.y + r.y * self.scale,
            ),
            Size::new(r.width * self.scale, r.height * self.scale),
        )
    }
}

impl Viewer {
    #[allow(clippy::cast_precision_loss)] // picture sides
    fn picture_size(&self) -> Size {
        Size::new(self.size.0.max(1) as f32, self.size.1.max(1) as f32)
    }

    fn fit_scale(&self, bounds: Size) -> f32 {
        let p = self.picture_size();
        (bounds.width / p.width).min(bounds.height / p.height)
    }

    fn is_current(&self, view: &View) -> bool {
        match self.key {
            Some(key) => view.key == Some(key),
            None => view.key.is_none() && view.picture.as_ref() == Some(&self.picture),
        }
    }

    /// The zoom, 1 when the view is of another picture.
    fn zoom(&self, view: &View) -> f32 {
        if self.is_current(view) && view.zoom > 0.0 {
            view.zoom
        } else {
            1.0
        }
    }

    fn placement(&self, view: &View, bounds: Size) -> Placement {
        let p = self.picture_size();
        let scale = self.fit_scale(bounds) * self.zoom(view);
        let middle = Point::new(p.width / 2.0, p.height / 2.0);
        let focus = view
            .focus
            .filter(|_| self.is_current(view))
            .unwrap_or(middle);
        let axis = |canvas: f32, side: f32, focus: f32| {
            let shown = side * scale;
            if shown <= canvas {
                (canvas - shown) / 2.0
            } else {
                (canvas / 2.0 - focus * scale).clamp(canvas - shown, 0.0)
            }
        };
        Placement {
            origin: Point::new(
                axis(bounds.width, p.width, focus.x),
                axis(bounds.height, p.height, focus.y),
            ),
            scale,
        }
    }

    fn split(&self, view: &View) -> f32 {
        view.split.filter(|_| self.is_current(view)).unwrap_or(0.5)
    }

    /// Starts the view over when it is of another picture.
    fn own(&self, view: &mut View) {
        if !self.is_current(view) {
            *view = View {
                picture: Some(self.picture.clone()),
                key: self.key,
                zoom: 1.0,
                // A request made for the last picture stays done.
                applied: view.applied,
                ..View::default()
            };
        }
    }

    /// The zoom that shows one picture pixel per screen pixel (never less
    /// than fitted).
    fn actual(&self, bounds: Size) -> f32 {
        (1.0 / self.fit_scale(bounds).max(f32::EPSILON)).max(1.0)
    }

    fn zoom_to(&self, view: &mut View, bounds: Size, to: ZoomTo) {
        let middle = Point::new(bounds.width / 2.0, bounds.height / 2.0);
        match to {
            ZoomTo::Fit => {
                view.zoom = 1.0;
                view.focus = None;
            }
            ZoomTo::Actual => self.zoom_at(view, bounds, middle, self.actual(bounds)),
            ZoomTo::In => self.zoom_at(view, bounds, middle, view.zoom * WHEEL_STEP),
            ZoomTo::Out => self.zoom_at(view, bounds, middle, view.zoom / WHEEL_STEP),
        }
    }

    /// 0, 1, + and - zoom in the full-screen viewer; the arrows go to the
    /// next or previous picture.
    fn key(
        &self,
        view: &mut View,
        bounds: Size,
        event: &keyboard::Event,
    ) -> Option<Action<Message>> {
        let keyboard::Event::KeyPressed { key, .. } = event else {
            return None;
        };
        let c = match key {
            keyboard::Key::Character(c) => c,
            keyboard::Key::Named(keyboard::key::Named::ArrowLeft) => {
                return Some(Action::publish(Message::Arrow(-1)).and_capture());
            }
            keyboard::Key::Named(keyboard::key::Named::ArrowRight) => {
                return Some(Action::publish(Message::Arrow(1)).and_capture());
            }
            _ => return None,
        };
        let to = ZoomTo::from_key(c.as_str())?;
        self.zoom_to(view, bounds, to);
        Some(Action::request_redraw().and_capture())
    }

    /// The focus that keeps `place` where it is on a `bounds` canvas.
    fn focus_of(place: Placement, bounds: Size) -> Point {
        place.to_picture(Point::new(bounds.width / 2.0, bounds.height / 2.0))
    }

    /// Zooms to `zoom`, keeping the picture point under `at` where it is.
    fn zoom_at(&self, view: &mut View, bounds: Size, at: Point, zoom: f32) {
        let most = MOST_PIXEL / self.fit_scale(bounds).max(f32::EPSILON);
        let zoom = zoom.clamp(1.0, most.max(1.0));
        let before = self.placement(view, bounds);
        let under = before.to_picture(at);
        let scale = self.fit_scale(bounds) * zoom;
        let origin = Point::new(at.x - under.x * scale, at.y - under.y * scale);
        view.zoom = zoom;
        view.focus = Some(Self::focus_of(Placement { origin, scale }, bounds));
    }

    fn near_divider(&self, view: &View, bounds: Size, at: Point) -> bool {
        self.before.is_some() && (at.x - self.split(view) * bounds.width).abs() <= GRAB
    }
}

impl canvas::Program<Message> for Viewer {
    type State = View;

    fn update(
        &self,
        view: &mut View,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Action<Message>> {
        self.own(view);
        let size = bounds.size();
        if let Some((seq, to)) = self.request
            && seq != view.applied
        {
            view.applied = seq;
            self.zoom_to(view, size, to);
            return Some(Action::request_redraw());
        }
        let event = match event {
            Event::Mouse(event) => event,
            Event::Keyboard(event) if self.keys => return self.key(view, size, event),
            _ => return None,
        };
        match event {
            mouse::Event::WheelScrolled { delta } => {
                let at = cursor.position_in(bounds)?;
                let lines = match delta {
                    mouse::ScrollDelta::Lines { y, .. } => *y,
                    mouse::ScrollDelta::Pixels { y, .. } => *y / 50.0,
                };
                let zoom = view.zoom * WHEEL_STEP.powf(lines);
                self.zoom_at(view, size, at, zoom);
                Some(Action::request_redraw().and_capture())
            }
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                Some(self.press(view, size, at))
            }
            mouse::Event::CursorMoved { position } => {
                let at = Point::new(position.x - bounds.x, position.y - bounds.y);
                self.moved(view, size, at)
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => Some(self.released(view)),
            _ => None,
        }
    }

    fn draw(
        &self,
        view: &View,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let place = self.placement(view, bounds.size());
        let whole = Rectangle::new(Point::ORIGIN, self.picture_size());
        let Some(before) = &self.before else {
            frame.draw_image(place.rect(whole), canvas::Image::new(self.picture.clone()));
            return vec![frame.into_geometry()];
        };
        let x = self.split(view) * bounds.width;
        let left = Rectangle::new(Point::ORIGIN, Size::new(x, bounds.height));
        let right = Rectangle::new(
            Point::new(x, 0.0),
            Size::new(bounds.width - x, bounds.height),
        );
        frame.with_clip(left, |f| {
            f.draw_image(
                place.rect(before.place),
                canvas::Image::new(before.handle.clone()),
            );
        });
        // Drawing in a clip keeps the frame's coordinates.
        frame.with_clip(right, |f| {
            f.draw_image(place.rect(whole), canvas::Image::new(self.picture.clone()));
        });
        draw_divider(&mut frame, x, bounds.height);
        label(
            &mut frame,
            "Before",
            Point::new(x - 10.0, bounds.height - 12.0),
            true,
        );
        label(
            &mut frame,
            "After",
            Point::new(x + 10.0, bounds.height - 12.0),
            false,
        );
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        view: &View,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        let Some(at) = cursor.position_in(bounds) else {
            return mouse::Interaction::default();
        };
        match view.drag {
            Drag::Divider => mouse::Interaction::ResizingHorizontally,
            Drag::Pan { moved: true, .. } => mouse::Interaction::Grabbing,
            _ if self.near_divider(view, bounds.size(), at) => {
                mouse::Interaction::ResizingHorizontally
            }
            _ if self.zoom(view) > 1.0 => mouse::Interaction::Grab,
            _ if self.on_click.is_some() => mouse::Interaction::Pointer,
            _ => mouse::Interaction::default(),
        }
    }
}

impl Viewer {
    fn press(&self, view: &mut View, size: Size, at: Point) -> Action<Message> {
        let now = Instant::now();
        let double = view
            .last_click
            .is_some_and(|t| now.duration_since(t) < DOUBLE_CLICK);
        view.last_click = Some(now);
        if double {
            view.last_click = None;
            view.drag = Drag::None;
            let zoom = if view.zoom > 1.0 {
                1.0
            } else {
                self.actual(size).max(2.0)
            };
            self.zoom_at(view, size, at, zoom);
            return Action::request_redraw().and_capture();
        }
        view.drag = if self.near_divider(view, size, at) {
            Drag::Divider
        } else {
            Drag::Pan {
                from: at,
                focus: Self::focus_of(self.placement(view, size), size),
                moved: false,
            }
        };
        Action::request_redraw().and_capture()
    }

    fn moved(&self, view: &mut View, size: Size, at: Point) -> Option<Action<Message>> {
        match &mut view.drag {
            Drag::Divider => {
                view.split = Some((at.x / size.width.max(1.0)).clamp(0.0, 1.0));
            }
            Drag::Pan { from, focus, moved } => {
                let shift = at - *from;
                if !*moved && shift.x.hypot(shift.y) < CLICK_SLOP {
                    return None;
                }
                *moved = true;
                let scale = self.fit_scale(size) * view.zoom.max(1.0);
                let focus = Point::new(focus.x - shift.x / scale, focus.y - shift.y / scale);
                view.focus = Some(focus);
            }
            Drag::None => return None,
        }
        Some(Action::request_redraw().and_capture())
    }

    fn released(&self, view: &mut View) -> Action<Message> {
        let clicked = matches!(view.drag, Drag::Pan { moved: false, .. });
        view.drag = Drag::None;
        match (&self.on_click, clicked) {
            (Some(message), true) => Action::publish(message.clone()).and_capture(),
            _ => Action::request_redraw(),
        }
    }
}

/// The divider: a light line with a round handle in the middle. Drawn as
/// images, since a canvas puts its images above its shapes.
fn draw_divider(frame: &mut Frame, x: f32, height: f32) {
    let line = Rectangle::new(Point::new(x - 1.0, 0.0), Size::new(2.0, height));
    frame.draw_image(line, canvas::Image::new(white()));
    let side = 22.0;
    let knob = Rectangle::new(
        Point::new(x - side / 2.0, height / 2.0 - side / 2.0),
        Size::new(side, side),
    );
    frame.draw_image(knob, canvas::Image::new(knob_picture()));
}

/// A small caption beside the divider; `left` puts it on the left.
fn label(frame: &mut Frame, caption: &str, at: Point, left: bool) {
    frame.fill_text(canvas::Text {
        content: caption.to_owned(),
        position: at,
        color: iced::Color::from_rgba(1.0, 1.0, 1.0, 0.9),
        size: iced::Pixels(12.0),
        align_x: if left {
            iced::alignment::Horizontal::Right.into()
        } else {
            iced::alignment::Horizontal::Left.into()
        },
        align_y: iced::alignment::Vertical::Bottom,
        ..canvas::Text::default()
    });
}

fn white() -> Handle {
    static WHITE: std::sync::OnceLock<Handle> = std::sync::OnceLock::new();
    WHITE
        .get_or_init(|| Handle::from_rgba(2, 256, [240u8, 240, 240, 230].repeat(2 * 256)))
        .clone()
}

/// A light disc with a dark ring, drawn once.
fn knob_picture() -> Handle {
    static KNOB: std::sync::OnceLock<Handle> = std::sync::OnceLock::new();
    KNOB.get_or_init(|| {
        const SIDE: u32 = 44;
        #[allow(clippy::cast_precision_loss)] // small numbers
        let pixels: Vec<u8> = (0..SIDE * SIDE)
            .flat_map(|i| {
                let (x, y) = ((i % SIDE) as f32 + 0.5, (i / SIDE) as f32 + 0.5);
                let r = (x - 22.0).hypot(y - 22.0);
                match r {
                    r if r <= 17.0 => [240u8, 240, 240, 255],
                    r if r <= 21.0 => [30, 30, 34, 220],
                    _ => [0, 0, 0, 0],
                }
            })
            .collect();
        Handle::from_rgba(SIDE, SIDE, pixels)
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewer() -> Viewer {
        Viewer {
            picture: Handle::from_rgba(1, 1, vec![0; 4]),
            size: (2000, 1000),
            before: None,
            on_click: None,
            request: None,
            keys: true,
            key: None,
        }
    }

    #[test]
    fn actual_size_shows_one_picture_pixel_per_screen_pixel() {
        let v = viewer();
        let mut view = View::default();
        v.own(&mut view);
        let bounds = Size::new(500.0, 500.0);
        v.zoom_to(&mut view, bounds, ZoomTo::Actual);
        assert!((v.placement(&view, bounds).scale - 1.0).abs() < 1e-4);
        v.zoom_to(&mut view, bounds, ZoomTo::Fit);
        assert!((v.placement(&view, bounds).scale - 0.25).abs() < 1e-4);
    }

    #[test]
    fn keys_zoom_and_fit() {
        let v = viewer();
        let mut view = View::default();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(500.0, 500.0));
        let key = |c: &str| {
            let c = iced::keyboard::key::Key::Character(c.into());
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: c.clone(),
                modified_key: c.clone(),
                physical_key: keyboard::key::Physical::Unidentified(
                    keyboard::key::NativeCode::Unidentified,
                ),
                location: keyboard::Location::Standard,
                modifiers: keyboard::Modifiers::empty(),
                text: None,
                repeat: false,
            })
        };
        let _ =
            canvas::Program::update(&v, &mut view, &key("1"), bounds, mouse::Cursor::Unavailable);
        assert!((v.placement(&view, bounds.size()).scale - 1.0).abs() < 1e-4);
        let _ =
            canvas::Program::update(&v, &mut view, &key("0"), bounds, mouse::Cursor::Unavailable);
        assert!((view.zoom - 1.0).abs() < f32::EPSILON);
        let _ =
            canvas::Program::update(&v, &mut view, &key("+"), bounds, mouse::Cursor::Unavailable);
        assert!(view.zoom > 1.0);
    }

    #[test]
    fn a_key_fits_after_a_button_zoomed() {
        let mut v = viewer();
        v.request = Some((1, ZoomTo::Actual));
        let mut view = View::default();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(500.0, 500.0));
        let redraw = Event::Window(iced::window::Event::RedrawRequested(Instant::now()));
        let zero = Event::Keyboard(keyboard::Event::KeyPressed {
            key: keyboard::Key::Character("0".into()),
            modified_key: keyboard::Key::Character("0".into()),
            physical_key: keyboard::key::Physical::Unidentified(
                keyboard::key::NativeCode::Unidentified,
            ),
            location: keyboard::Location::Standard,
            modifiers: keyboard::Modifiers::empty(),
            text: Some("0".into()),
            repeat: false,
        });
        let none = mouse::Cursor::Unavailable;
        let _ = canvas::Program::update(&v, &mut view, &redraw, bounds, none);
        assert!(view.zoom > 1.0);
        let _ = canvas::Program::update(&v, &mut view, &zero, bounds, none);
        let _ = canvas::Program::update(&v, &mut view, &redraw, bounds, none);
        assert!((view.zoom - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn frames_of_one_clip_keep_the_zoom() {
        let mut v = viewer();
        v.key = Some(7);
        let mut view = View::default();
        let bounds = Size::new(500.0, 500.0);
        v.own(&mut view);
        v.zoom_to(&mut view, bounds, ZoomTo::Actual);
        v.picture = Handle::from_rgba(1, 1, vec![9; 4]);
        v.own(&mut view);
        assert!(view.zoom > 1.0);
        v.key = Some(8);
        v.own(&mut view);
        assert!((view.zoom - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn a_zoom_request_is_applied_once_and_not_to_the_next_picture() {
        let mut v = viewer();
        let mut view = View::default();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(500.0, 500.0));
        v.request = Some((1, ZoomTo::Actual));
        let redraw = Event::Window(iced::window::Event::RedrawRequested(Instant::now()));
        let _ = canvas::Program::update(&v, &mut view, &redraw, bounds, mouse::Cursor::Unavailable);
        assert!(view.zoom > 1.0);
        v.picture = Handle::from_rgba(1, 1, vec![255; 4]);
        let _ = canvas::Program::update(&v, &mut view, &redraw, bounds, mouse::Cursor::Unavailable);
        assert!((view.zoom - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn a_new_picture_is_fitted_and_centred() {
        let v = viewer();
        let place = v.placement(&View::default(), Size::new(1000.0, 1000.0));
        assert!((place.scale - 0.5).abs() < 1e-6);
        assert_eq!(place.origin, Point::new(0.0, 250.0));
    }

    #[test]
    fn zooming_keeps_the_point_under_the_cursor() {
        let v = viewer();
        let mut view = View::default();
        v.own(&mut view);
        let size = Size::new(1000.0, 1000.0);
        let at = Point::new(300.0, 400.0);
        let under = v.placement(&view, size).to_picture(at);
        v.zoom_at(&mut view, size, at, 4.0);
        let after = v.placement(&view, size).to_picture(at);
        assert!((under.x - after.x).abs() < 0.01 && (under.y - after.y).abs() < 0.01);
        assert!((v.placement(&view, size).scale - 2.0).abs() < 1e-6);
    }

    #[test]
    fn zoom_stays_between_fitted_and_most() {
        let v = viewer();
        let mut view = View::default();
        v.own(&mut view);
        let size = Size::new(1000.0, 1000.0);
        v.zoom_at(&mut view, size, Point::new(10.0, 10.0), 0.2);
        assert!((view.zoom - 1.0).abs() < 1e-6);
        v.zoom_at(&mut view, size, Point::new(10.0, 10.0), 1e6);
        assert!((v.placement(&view, size).scale - MOST_PIXEL).abs() < 1e-3);
    }

    #[test]
    fn panning_never_leaves_an_empty_edge() {
        let v = viewer();
        let mut view = View::default();
        v.own(&mut view);
        let size = Size::new(1000.0, 1000.0);
        v.zoom_at(&mut view, size, Point::new(500.0, 500.0), 4.0);
        view.focus = Some(Point::new(-5000.0, 99999.0));
        let place = v.placement(&view, size);
        assert!(place.origin.x <= 0.0 && place.origin.y <= 0.0);
        assert!(place.origin.x >= 1000.0 - 2000.0 * place.scale);
        assert!(place.origin.y >= 1000.0 - 1000.0 * place.scale);
    }

    #[test]
    fn a_plain_click_sends_its_message_and_a_drag_does_not() {
        let mut v = viewer();
        v.on_click = Some(Message::Cancel);
        let size = Size::new(1000.0, 1000.0);
        let mut view = View::default();
        v.own(&mut view);
        v.press(&mut view, size, Point::new(100.0, 100.0));
        assert!(matches!(view.drag, Drag::Pan { moved: false, .. }));
        v.released(&mut view);
        view.last_click = None;
        v.zoom_at(&mut view, size, Point::new(500.0, 500.0), 3.0);
        v.press(&mut view, size, Point::new(100.0, 100.0));
        v.moved(&mut view, size, Point::new(200.0, 100.0));
        assert!(matches!(view.drag, Drag::Pan { moved: true, .. }));
    }
}
