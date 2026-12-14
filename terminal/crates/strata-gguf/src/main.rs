use std::env;
use std::ffi::OsString;
use std::path::Path;
use std::process;

use serde_json::{Value, json};
use strata_gguf::GgufError;

const PROTOCOL: u32 = 1;
const USAGE: &str =
    "usage: strata-gguf --strata-protocol 1 inspect|general-name|tensor-types|identity <file.gguf>";

/// The `result` of one command, or None for a command this program does not know.
fn run(command: &str, path: &Path) -> Option<Result<Value, GgufError>> {
    let result = match command {
        "inspect" => strata_gguf::inspect(path).map(|metadata| json!(metadata)),
        "general-name" => Ok(json!({ "name": strata_gguf::general_name(path) })),
        "tensor-types" => strata_gguf::tensor_types(path).map(|types| json!({ "tensors": types })),
        "identity" => strata_gguf::identity(path).map(|identity| json!(identity)),
        _ => return None,
    };
    Some(result)
}

/// One JSON object on stdout for every command line of the protocol; any other command line is a usage error (exit 2, nothing on
/// stdout), so a caller of another protocol never misreads an answer.
fn main() {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    let answer = match args.as_slice() {
        [flag, protocol, command, path]
            if flag == "--strata-protocol" && *protocol == *PROTOCOL.to_string() =>
        {
            command
                .to_str()
                .and_then(|command| run(command, Path::new(path)))
        }
        _ => None,
    };
    let Some(answer) = answer else {
        eprintln!("{USAGE}");
        process::exit(2);
    };
    let answer = match answer {
        Ok(result) => json!({ "protocol": PROTOCOL, "ok": true, "result": result }),
        Err(error) => json!({
            "protocol": PROTOCOL,
            "ok": false,
            "error": { "code": 5, "message": error.to_string() },
        }),
    };
    println!("{answer}");
}
