//! The prompt boxes: small in the form, with a corner button that opens the
//! same text in a large editor for long prompts.

use iced::keyboard::{self, key};
use iced::widget::text_editor::{self, Action, Content, Motion};
use iced::widget::{
    button, column, container, row, space, text, text_editor as editor_widget, tooltip,
};
use iced::{Element, Length, Task};

use crate::app::{App, Modal};
use crate::message::{Message, PromptBox};
use crate::style;
use crate::widgets::{self, ghost};
use crate::workspace::Tab;

const LARGE_EDITOR: &str = "prompt-large";
/// The small positive prompt box.
pub const PROMPT_EDITOR: &str = "prompt";

impl PromptBox {
    const fn title(self) -> &'static str {
        match self {
            Self::Positive => "Prompt",
            Self::Negative => "Negative prompt",
        }
    }

    const fn placeholder(self) -> &'static str {
        match self {
            Self::Positive => "What to draw…",
            Self::Negative => "What to avoid…",
        }
    }
}

impl App {
    fn prompt_content(&self, which: PromptBox) -> &Content {
        match which {
            PromptBox::Positive => &self.form.prompt,
            PromptBox::Negative => &self.form.negative,
        }
    }

    /// Opens `which` in the large editor, cursor at the end.
    pub fn expand_prompt(&mut self, which: PromptBox) -> Task<Message> {
        let content = match which {
            PromptBox::Positive => &mut self.form.prompt,
            PromptBox::Negative => &mut self.form.negative,
        };
        content.perform(Action::Move(Motion::DocumentEnd));
        self.modal = Some(Modal::Prompt(which));
        iced::widget::operation::focus(LARGE_EDITOR)
    }

    /// The small box in the form, with an expand button at its top-right corner.
    pub fn prompt_field(&self, which: PromptBox, height: f32) -> Element<'_, Message> {
        let expand = tooltip(
            button(text("⤢ Expand").size(12).color(style::DIM))
                .padding([1, 6])
                .style(style::ghost)
                .on_press(Message::ExpandPrompt(which)),
            container(text("Open in a larger editor").size(12))
                .padding([4, 8])
                .style(style::badge),
            tooltip::Position::Top,
        );
        column![
            row![
                widgets::label(which.title()),
                space().width(Length::Fill),
                expand
            ]
            .align_y(iced::Center),
            editor(self.prompt_content(which), which, self.tab)
                .id(match which {
                    PromptBox::Positive => PROMPT_EDITOR,
                    PromptBox::Negative => "negative",
                })
                .height(height),
        ]
        .spacing(2)
        .into()
    }

    /// The large editor: the same text as the small box, edited live.
    pub fn prompt_dialog(&self, which: PromptBox) -> Element<'_, Message> {
        container(
            column![
                row![
                    text(which.title()).size(15),
                    space().width(Length::Fill),
                    ghost("✕", Message::CloseModal),
                ]
                .align_y(iced::Center),
                editor(self.prompt_content(which), which, self.tab)
                    .id(LARGE_EDITOR)
                    .size(15)
                    .height(Length::Fill),
                row![
                    widgets::dim("Ctrl+Enter generates · Esc closes"),
                    space().width(Length::Fill),
                    widgets::primary("Done", Some(Message::CloseModal)),
                ]
                .align_y(iced::Center),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::Fill)
        .height(Length::Fill)
        .max_width(1000)
        .max_height(720)
        .style(style::dialog)
        .into()
    }
}

fn editor(
    content: &Content,
    which: PromptBox,
    tab: Tab,
) -> iced::widget::TextEditor<'_, iced::advanced::text::highlighter::PlainText, Message> {
    let placeholder = match (which, tab) {
        (PromptBox::Positive, Tab::Edit) => "What to change, e.g. make her hair silver…",
        _ => which.placeholder(),
    };
    editor_widget(content)
        .placeholder(placeholder)
        .on_action(move |a| Message::Prompt(which, a))
        .key_binding(editor_keys)
        .padding(8)
}

/// Ctrl+Enter generates instead of adding a line.
fn editor_keys(press: text_editor::KeyPress) -> Option<text_editor::Binding<Message>> {
    let ctrl_enter =
        press.modifiers.control() && matches!(press.key, keyboard::Key::Named(key::Named::Enter));
    if ctrl_enter {
        return Some(text_editor::Binding::Sequence(Vec::new()));
    }
    text_editor::Binding::from_key_press(press)
}
