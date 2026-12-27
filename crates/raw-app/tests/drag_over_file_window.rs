//! Dragging a file while one of monopro's file windows is open must not stop monopro.
//!
//! A file window runs inside the handler that opened it. winit holds the window events that
//! arrive meanwhile for the run loop's default mode, which a file window never uses. AppKit's
//! file dragging does (`NSCoreDragTrackingProc`), so the held events ran in the middle of the
//! handler, and winit stopped the whole app. `vendor/winit` holds them until the handler is
//! done.
//!
//! This does what AppKit does, with no mouse: change a window inside a handler, then run the
//! default mode there. It needs a screen, opens one small window that takes no focus, and has
//! to own the main thread, so it is a program of its own and runs only when asked:
//!
//! `cargo test -p raw-app --test drag_over_file_window -- --ignored`

const NAME: &str = "a_drag_waits_for_the_file_window";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        println!("{NAME}: test");
        return;
    }
    let asked = args.iter().any(|a| a == "--ignored" || a == "--include-ignored");
    let named: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if !named.is_empty() && !named.iter().any(|n| NAME.contains(n.as_str())) {
        return;
    }
    if !asked || !cfg!(target_os = "macos") {
        println!("test {NAME} ... ignored, needs a screen");
        return;
    }
    #[cfg(target_os = "macos")]
    mac::run();
    println!("test {NAME} ... ok");
}

#[cfg(target_os = "macos")]
mod mac {
    use std::time::{Duration, Instant};

    use objc2_foundation::{NSDate, NSRunLoop};
    use winit::application::ApplicationHandler;
    use winit::dpi::{LogicalPosition, LogicalSize};
    use winit::event::{StartCause, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS as _};
    use winit::window::{Window, WindowId};

    /// What AppKit's drag tracking does while a file window is open.
    fn drag() {
        NSRunLoop::currentRunLoop().runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.2));
    }

    #[derive(Default)]
    struct App {
        window: Option<Window>,
        started: Option<Instant>,
        /// The handler that "opened a file window" is still running.
        inside: bool,
        dragged: bool,
        /// Moves and sizes, in the order they arrived after the drag.
        after: Vec<&'static str>,
        late: bool,
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            let attrs = Window::default_attributes()
                .with_title("monopro test")
                .with_active(false)
                .with_inner_size(LogicalSize::new(160.0, 90.0))
                .with_position(LogicalPosition::new(80.0, 80.0));
            self.window = Some(el.create_window(attrs).expect("a window"));
            self.started = Some(Instant::now());
            el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(300)));
        }

        fn new_events(&mut self, el: &ActiveEventLoop, cause: StartCause) {
            assert!(!self.inside, "an event ran inside the handler");
            if !matches!(cause, StartCause::ResumeTimeReached { .. }) {
                return;
            }
            if self.dragged {
                // Nothing else wakes the app, so the events must have come by themselves.
                self.late = self.after.is_empty();
                el.exit();
                return;
            }
            self.dragged = true;
            self.inside = true;
            let window = self.window.as_ref().expect("a window");
            window.set_outer_position(LogicalPosition::new(120.0, 120.0));
            let _ = window.request_inner_size(LogicalSize::new(200.0, 110.0));
            drag();
            // A second drag, over what the first one left waiting.
            window.set_outer_position(LogicalPosition::new(140.0, 140.0));
            drag();
            self.inside = false;
            el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_secs(2)));
        }

        fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
            assert!(!self.inside, "an event ran inside the handler: {event:?}");
            if self.dragged {
                match event {
                    WindowEvent::Moved(_) => self.after.push("moved"),
                    WindowEvent::Resized(_) => self.after.push("sized"),
                    _ => {}
                }
            }
        }
    }

    pub fn run() {
        let mut builder = EventLoop::builder();
        builder
            .with_activation_policy(ActivationPolicy::Accessory)
            .with_activate_ignoring_other_apps(false)
            .with_default_menu(false);
        let mut app = App::default();
        builder.build().expect("an event loop").run_app(&mut app).expect("the app ends by itself");
        assert!(app.dragged, "the drag never happened");
        assert!(!app.late, "the held events never came");
        println!("held, then handled: {:?}", app.after);
        assert_eq!(app.after.first(), Some(&"moved"), "in the order they happened");
        assert_eq!(app.after.last(), Some(&"moved"), "in the order they happened");
        assert!(app.after.contains(&"sized"), "every held event is handled");
    }
}
