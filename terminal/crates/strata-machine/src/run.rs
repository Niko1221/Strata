use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// How long a program setup asks about this computer may take, as setup waited for one.
pub const LIMIT: Duration = Duration::from_secs(60);

/// What `program` wrote on its standard output (invalid UTF-8 replaced) when it ended within `limit`, whatever its exit code.
/// None when it cannot be started or does not end in time; it is stopped then.
pub fn output(program: &str, args: &[&str], limit: Duration) -> Option<String> {
    run(program, args, limit).map(|(_, text)| text)
}

/// The same, only when it ended with the exit code 0.
#[cfg(not(windows))]
pub fn success(program: &str, args: &[&str], limit: Duration) -> Option<String> {
    run(program, args, limit).and_then(|(ok, text)| ok.then_some(text))
}

/// Runs `program` with no input and no console window: whether it ended well and what it wrote.
fn run(program: &str, args: &[&str], limit: Duration) -> Option<(bool, String)> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = sender.send(stdout.read_to_end(&mut bytes).map(|_| bytes));
    });
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().ok()? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    let bytes = receiver
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .ok()?
        .ok()?;
    Some((
        status.success(),
        String::from_utf8_lossy(&bytes).into_owned(),
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn the_output_is_given_whatever_the_status() {
        let failing = ["-c", "echo hello; exit 3"];
        let limit = Duration::from_secs(10);
        assert_eq!(output("sh", &failing, limit).as_deref(), Some("hello\n"));
        assert_eq!(success("sh", &failing, limit), None);
        assert_eq!(success("echo", &["hi"], limit).as_deref(), Some("hi\n"));
    }

    #[test]
    fn a_long_output_does_not_block() {
        let text = output(
            "sh",
            &["-c", "yes | head -c 300000"],
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(text.len(), 300_000);
    }

    #[test]
    fn a_program_that_does_not_end_is_stopped() {
        let started = Instant::now();
        assert!(output("sleep", &["5"], Duration::from_millis(200)).is_none());
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn a_missing_program_gives_nothing() {
        assert!(output("strata-no-such-program", &[], Duration::from_secs(1)).is_none());
    }
}
