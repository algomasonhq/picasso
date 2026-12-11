//! Painting where to repaint (inpaint): brush strokes over the start picture,
//! kept as a black-and-white mask at the picture's size. Strokes go into the
//! mask as the mouse moves, so what shows while painting is the mask itself.

use ::image::{GrayImage, Luma};
use iced::mouse;
use iced::widget::canvas::{self, Action, Event, Frame, Geometry, Path};
use iced::widget::image::Handle;
use iced::widget::{image as picture_widget, stack};
use iced::{Color, ContentFit, Element, Length, Point, Rectangle, Renderer, Size, Theme};

use crate::message::{Message, Tool};

/// Undo steps kept.
const UNDO_DEPTH: usize = 20;
/// Longest side of the overlay shown on screen: smaller than a big picture
/// so each brush move sends little to the GPU.
const OVERLAY_SIDE: u32 = 1024;
/// The mask's colour over the picture.
const PAINT: Color = Color::from_rgba(1.0, 0.2, 0.3, 0.5);

/// What the brush does, in picture pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Brush {
    /// A stroke starts here.
    Start { erase: bool, radius: f32, at: Point },
    /// The stroke goes on to here.
    To(Point),
}

/// The stroke being painted.
#[derive(Clone, Copy, Debug)]
struct Live {
    value: u8,
    radius: f32,
    last: Point,
}

/// The painted mask, its overlay picture and undo history.
#[derive(Debug, Clone)]
pub struct Mask {
    pub image: GrayImage,
    pub overlay: Handle,
    /// The overlay's pixels, updated where strokes touch.
    rgba: Vec<u8>,
    /// Mask pixels per overlay pixel, each way.
    step: u32,
    live: Option<Live>,
    undo: Vec<GrayImage>,
    /// Keep the painted area and repaint everything else.
    pub keep_painted: bool,
}

impl Mask {
    /// An empty mask for a `width`×`height` picture.
    pub fn new(width: u32, height: u32) -> Self {
        let image = GrayImage::new(width, height);
        let step = width.max(height).div_ceil(OVERLAY_SIDE).max(1);
        let (ow, oh) = (width.div_ceil(step), height.div_ceil(step));
        let rgba = vec![0; ow as usize * oh as usize * 4];
        let overlay = Handle::from_rgba(ow, oh, rgba.clone());
        Self {
            image,
            overlay,
            rgba,
            step,
            live: None,
            undo: Vec::new(),
            keep_painted: false,
        }
    }

    /// Whether nothing is painted.
    pub fn is_empty(&self) -> bool {
        self.image.as_raw().iter().all(|p| *p == 0)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Paints (or erases) as the brush moves.
    pub fn brush(&mut self, brush: Brush) {
        let (live, to) = match brush {
            Brush::Start { erase, radius, at } => {
                self.remember();
                let value = if erase { 0 } else { 255 };
                let live = Live {
                    value,
                    radius,
                    last: at,
                };
                (live, at)
            }
            Brush::To(at) => match self.live {
                Some(live) => (live, at),
                None => return,
            },
        };
        let dirty = segment(&mut self.image, live.last, to, live.radius, live.value);
        self.live = Some(Live { last: to, ..live });
        self.refresh(dirty);
    }

    pub fn undo(&mut self) {
        if let Some(previous) = self.undo.pop() {
            self.image = previous;
            self.refresh_all();
        }
    }

    pub fn clear(&mut self) {
        if !self.is_empty() {
            self.remember();
            self.image.as_mut().fill(0);
            self.refresh_all();
        }
    }

    fn remember(&mut self) {
        if self.undo.len() == UNDO_DEPTH {
            self.undo.remove(0);
        }
        self.undo.push(self.image.clone());
    }

    fn refresh_all(&mut self) {
        let (w, h) = self.image.dimensions();
        self.refresh(Dirty {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        });
    }

    /// Recolours the overlay inside `dirty` (mask pixels) and makes a new
    /// picture of it.
    fn refresh(&mut self, dirty: Dirty) {
        let paint = PAINT.into_rgba8();
        let (w, h) = self.image.dimensions();
        let step = self.step;
        let (ow, oh) = (w.div_ceil(step), h.div_ceil(step));
        for oy in dirty.y0 / step..dirty.y1.div_ceil(step).min(oh) {
            for ox in dirty.x0 / step..dirty.x1.div_ceil(step).min(ow) {
                let x = (ox * step + step / 2).min(w - 1);
                let y = (oy * step + step / 2).min(h - 1);
                let on = self.image.get_pixel(x, y).0[0] > 0;
                let at = (oy as usize * ow as usize + ox as usize) * 4;
                self.rgba[at..at + 4].copy_from_slice(if on { &paint } else { &[0; 4] });
            }
        }
        self.overlay = Handle::from_rgba(ow, oh, self.rgba.clone());
    }
}

/// The pixels a brush move touched: x0..x1, y0..y1.
#[derive(Clone, Copy, Debug)]
struct Dirty {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

/// Fills discs from `from` to `to` with `value`; returns what it touched.
fn segment(mask: &mut GrayImage, from: Point, to: Point, radius: f32, value: u8) -> Dirty {
    let step = (radius / 3.0).max(1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // small, positive
    let samples = (from.distance(to) / step).ceil().max(1.0) as u32;
    for i in 0..=samples {
        #[allow(clippy::cast_precision_loss)] // small counts
        let t = i as f32 / samples as f32;
        let at = Point::new(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t);
        disc(mask, at, radius, value);
    }
    let (w, h) = mask.dimensions();
    let low = |a: f32, b: f32| clamp(a.min(b) - radius, w.max(h));
    let high = |a: f32, b: f32| clamp(a.max(b) + radius + 1.0, w.max(h));
    Dirty {
        x0: low(from.x, to.x).min(w),
        y0: low(from.y, to.y).min(h),
        x1: high(from.x, to.x).min(w),
        y1: high(from.y, to.y).min(h),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
// a pixel coordinate, clamped to 0..=limit
fn clamp(v: f32, limit: u32) -> u32 {
    v.clamp(0.0, limit as f32) as u32
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // pixel coordinates, clamped to the image
fn disc(mask: &mut GrayImage, at: Point, radius: f32, value: u8) {
    let (w, h) = mask.dimensions();
    let x0 = (at.x - radius).floor().max(0.0) as u32;
    let y0 = (at.y - radius).floor().max(0.0) as u32;
    let x1 = ((at.x + radius).ceil().max(0.0) as u32).min(w);
    let y1 = ((at.y + radius).ceil().max(0.0) as u32).min(h);
    let r2 = radius * radius;
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = (x as f32 + 0.5 - at.x, y as f32 + 0.5 - at.y);
            if dx * dx + dy * dy <= r2 {
                mask.put_pixel(x, y, Luma([value]));
            }
        }
    }
}

/// Where a `width`×`height` picture sits in `bounds` when fitted inside it.
pub fn fitted(bounds: Size, width: u32, height: u32) -> Rectangle {
    #[allow(clippy::cast_precision_loss)] // picture sides
    let (w, h) = (width.max(1) as f32, height.max(1) as f32);
    let scale = (bounds.width / w).min(bounds.height / h);
    let size = Size::new(w * scale, h * scale);
    Rectangle::new(
        Point::new(
            (bounds.width - size.width) / 2.0,
            (bounds.height - size.height) / 2.0,
        ),
        size,
    )
}

/// The picture with its mask, and a canvas on top for the brush.
///
/// The picture and mask are image layers under the canvas: a canvas draws its
/// own images above its shapes, which would hide the stroke being drawn.
pub fn painter<'a>(
    picture: &Handle,
    size: (u32, u32),
    mask: &Mask,
    brush: f32,
    erase: bool,
) -> Element<'a, Message> {
    let layer = |handle: &Handle| {
        picture_widget(handle.clone())
            .width(Length::Fill)
            .height(Length::Fill)
            .content_fit(ContentFit::Contain)
    };
    stack![
        layer(picture),
        layer(&mask.overlay),
        canvas::Canvas::new(Painter { size, brush, erase })
            .width(Length::Fill)
            .height(Length::Fill),
    ]
    .into()
}

/// The canvas over the picture: the brush, sending its moves to the mask.
#[derive(Debug)]
struct Painter {
    size: (u32, u32),
    /// Brush radius on screen.
    brush: f32,
    erase: bool,
}

/// Whether a stroke is being drawn.
#[derive(Debug, Default)]
pub struct Drawing {
    active: bool,
}

impl Painter {
    /// Picture pixels per screen pixel, and the picture's place on screen.
    fn mapping(&self, bounds: Rectangle) -> (Rectangle, f32) {
        let place = fitted(bounds.size(), self.size.0, self.size.1);
        #[allow(clippy::cast_precision_loss)] // picture side
        let scale = self.size.0.max(1) as f32 / place.width.max(1.0);
        (place, scale)
    }

    /// A point on the canvas (relative to its corner) in picture pixels.
    fn to_picture(&self, bounds: Rectangle, at: Point) -> Point {
        let (place, scale) = self.mapping(bounds);
        Point::new((at.x - place.x) * scale, (at.y - place.y) * scale)
    }
}

fn send(brush: Brush) -> Action<Message> {
    Action::publish(Message::Tool(Tool::MaskStroke(brush)))
}

impl canvas::Program<Message> for Painter {
    type State = Drawing;

    fn update(
        &self,
        state: &mut Drawing,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Action<Message>> {
        let Event::Mouse(event) = event else {
            return None;
        };
        match event {
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let at = cursor.position_in(bounds)?;
                let (_, scale) = self.mapping(bounds);
                state.active = true;
                Some(
                    send(Brush::Start {
                        erase: self.erase,
                        radius: self.brush * scale,
                        at: self.to_picture(bounds, at),
                    })
                    .and_capture(),
                )
            }
            mouse::Event::CursorMoved { position } if state.active => {
                let at = Point::new(position.x - bounds.x, position.y - bounds.y);
                Some(send(Brush::To(self.to_picture(bounds, at))))
            }
            mouse::Event::CursorMoved { .. } => Some(Action::request_redraw()),
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                state.active = false;
                None
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        _state: &Drawing,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        if let Some(at) = cursor.position_in(bounds) {
            frame.stroke(
                &Path::circle(at, self.brush),
                canvas::Stroke::default()
                    .with_color(Color::WHITE)
                    .with_width(1.5),
            );
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        _state: &Drawing,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        if cursor.is_over(bounds) {
            mouse::Interaction::Crosshair
        } else {
            mouse::Interaction::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(x: f32, y: f32, erase: bool) -> Brush {
        Brush::Start {
            erase,
            radius: 5.0,
            at: Point::new(x, y),
        }
    }

    #[test]
    fn strokes_paint_and_erase() {
        let mut mask = Mask::new(100, 100);
        assert!(mask.is_empty());
        mask.brush(start(10.0, 50.0, false));
        mask.brush(Brush::To(Point::new(90.0, 50.0)));
        assert_eq!(mask.image.get_pixel(50, 50).0[0], 255, "between the points");
        assert_eq!(mask.image.get_pixel(50, 10).0[0], 0);
        assert_eq!(
            mask.rgba[(50 * 100 + 50) * 4 + 3],
            PAINT.into_rgba8()[3],
            "shown"
        );
        mask.brush(start(50.0, 50.0, true));
        assert_eq!(mask.image.get_pixel(50, 50).0[0], 0, "erased");
        assert_eq!(mask.rgba[(50 * 100 + 50) * 4 + 3], 0, "no longer shown");
        mask.undo();
        assert_eq!(mask.image.get_pixel(50, 50).0[0], 255, "undone");
    }

    #[test]
    fn strokes_at_the_edge_stay_inside() {
        let mut mask = Mask::new(20, 20);
        mask.brush(start(-5.0, -5.0, false));
        mask.brush(Brush::To(Point::new(30.0, 30.0)));
        assert_eq!(mask.image.get_pixel(19, 19).0[0], 255);
    }

    #[test]
    fn big_pictures_get_a_smaller_overlay() {
        let mut mask = Mask::new(2048, 1024);
        assert_eq!(mask.rgba.len(), 1024 * 512 * 4);
        mask.brush(Brush::Start {
            erase: false,
            radius: 20.0,
            at: Point::new(1000.0, 500.0),
        });
        assert_eq!(mask.rgba[(250 * 1024 + 500) * 4 + 3], PAINT.into_rgba8()[3]);
    }

    #[test]
    fn pictures_fit_centred() {
        let r = fitted(Size::new(200.0, 100.0), 100, 100);
        assert_eq!(
            r,
            Rectangle::new(Point::new(50.0, 0.0), Size::new(100.0, 100.0))
        );
    }
}
