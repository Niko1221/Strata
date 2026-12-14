use std::fmt;

/// Why the server gave no telemetry to show. `exit_code` is the command's exit code: 2 a bad request, 3 no answer or an HTTP
/// failure, 4 a rejected credential, 5 an answer that is not Strata telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientError {
    /// One sentence for the person.
    pub message: String,
    /// The exit code of the command that failed.
    pub exit_code: u8,
    /// The HTTP status of a refused request.
    pub http_status: Option<u16>,
}

impl ClientError {
    /// A failure with its exit code.
    pub fn new(message: impl Into<String>, exit_code: u8) -> Self {
        Self {
            message: message.into(),
            exit_code,
            http_status: None,
        }
    }
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ClientError {}
