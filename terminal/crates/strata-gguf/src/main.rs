use std::path::Path;

use serde_json::json;
use strata_helper::Reply;

const USAGE: &str = "usage: strata-gguf --strata-protocol 1 inspect|general-name|tensor-types|identity|directory <file.gguf>";

fn answer(command: &str, path: &Path) -> Option<Reply> {
    let result = match command {
        "inspect" => strata_gguf::inspect(path).map(|metadata| json!(metadata)),
        "general-name" => Ok(json!({ "name": strata_gguf::general_name(path) })),
        "tensor-types" => strata_gguf::tensor_types(path).map(|types| json!({ "tensors": types })),
        "identity" => strata_gguf::identity(path).map(|identity| json!(identity)),
        "directory" => strata_gguf::directory(path).map(|directory| json!(directory)),
        _ => return None,
    };
    Some(result.map_err(|error| error.to_string().into()))
}

fn main() {
    strata_helper::run(USAGE, |command, args| match args {
        [path] => answer(command, Path::new(path)),
        _ => None,
    });
}
