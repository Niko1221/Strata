//! The native `strata hub` command: browse and download models and harness adapters from Hugging Face.
//!
//! It lists repositories by organisation, search text or tag (`harness-adapter`, `abliterated`, ...), shows the files of
//! one repository with their size and SHA-256, downloads selected files (resumable, verified), and hands a download to
//! `strata launch --model-path` with `hub use`. Nothing is offered as engine-supported that the engine cannot run: the
//! launch path still checks the architecture and says so; this command only fetches and lists what is really on the Hub.

use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use url::Url;

use crate::app;

#[derive(Deserialize, Serialize, Clone, Debug)]
struct ModelRow {
    id: String,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gated: Value,
    #[serde(default)]
    pipeline_tag: Option<String>,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
struct Lfs {
    oid: String,
    size: u64,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
struct FileRow {
    path: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<Lfs>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
}

fn endpoint() -> String {
    env::var("STRATA_HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string()
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(180))
        .build()
}

fn user_agent() -> String {
    format!("strata-cli/{}", env!("CARGO_PKG_VERSION"))
}

fn get_json(agent: &ureq::Agent, url: &str) -> Result<Value, String> {
    let response = agent
        .get(url)
        .set("Accept", "application/json")
        .set("User-Agent", &user_agent())
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(code, response) => {
                format!(
                    "Hugging Face answered HTTP {code} for {url}: {}",
                    response.status_text()
                )
            }
            other => format!("could not reach {url}: {other}"),
        })?;
    let text = response
        .into_string()
        .map_err(|e| format!("could not read the answer from {url}: {e}"))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("Hugging Face returned something that is not JSON: {e}"))
}

fn encode_repo_url(base: &str, repo: &str, tail: &[&str]) -> Result<String, String> {
    let mut url =
        Url::parse(&format!("{base}/")).map_err(|e| format!("bad endpoint {base}: {e}"))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| "the endpoint cannot hold a path".to_string())?;
        segments.pop_if_empty();
        for part in repo.split('/').filter(|s| !s.is_empty()) {
            segments.push(part);
        }
        for part in tail {
            for piece in part.split('/') {
                segments.push(piece);
            }
        }
    }
    Ok(url.to_string())
}

fn models_url(opts: &ListOpts) -> Result<String, String> {
    let mut url = Url::parse(&format!("{}/api/models", endpoint())).map_err(|e| e.to_string())?;
    {
        let mut query = url.query_pairs_mut();
        query.append_pair("limit", &opts.limit.to_string());
        query.append_pair("sort", "downloads");
        query.append_pair("direction", "-1");
        for org in &opts.org {
            query.append_pair("author", org);
        }
        for tag in &opts.tag {
            query.append_pair("filter", tag);
        }
        if opts.gguf {
            query.append_pair("filter", "gguf");
        }
        if opts.abliterated {
            query.append_pair("filter", "abliterated");
        }
        if let Some(search) = &opts.search {
            query.append_pair("search", search);
        }
    }
    Ok(url.to_string())
}

fn tree_url(repo: &str, revision: &str) -> Result<String, String> {
    let base = format!("{}/api/models", endpoint());
    let mut url = Url::parse(&format!("{base}/")).map_err(|e| e.to_string())?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| "bad endpoint".to_string())?;
        segments.pop_if_empty();
        for part in repo.split('/').filter(|s| !s.is_empty()) {
            segments.push(part);
        }
        segments.push("tree");
        for part in revision.split('/').filter(|s| !s.is_empty()) {
            segments.push(part);
        }
    }
    url.query_pairs_mut()
        .append_pair("recursive", "true")
        .append_pair("expand", "true");
    Ok(url.to_string())
}

#[derive(Default)]
struct ListOpts {
    org: Vec<String>,
    tag: Vec<String>,
    search: Option<String>,
    limit: u32,
    gguf: bool,
    abliterated: bool,
    json: bool,
}

fn take_value(args: &[OsString], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .and_then(|v| v.to_str())
        .map(|v| v.to_string())
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn list(args: &[OsString]) -> Result<ExitCode, String> {
    let mut opts = ListOpts {
        limit: 20,
        ..Default::default()
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].to_str().unwrap_or("");
        match flag {
            "--org" | "--author" => opts.org.push(take_value(args, &mut i, flag)?),
            "--tag" | "--filter" => opts.tag.push(take_value(args, &mut i, flag)?),
            "--search" => opts.search = Some(take_value(args, &mut i, flag)?),
            "--limit" => {
                let v = take_value(args, &mut i, flag)?;
                opts.limit = v
                    .parse::<u32>()
                    .map_err(|_| format!("--limit must be a number, not {v}"))?;
                opts.limit = opts.limit.clamp(1, 1000);
            }
            "--gguf" => opts.gguf = true,
            "--abliterated" => opts.abliterated = true,
            "--json" => opts.json = true,
            "-h" | "--help" => {
                println!("{}", list_help());
                return Ok(ExitCode::SUCCESS);
            }
            other => return Err(format!("unknown option for `strata hub list`: {other}")),
        }
        i += 1;
    }
    let url = models_url(&opts)?;
    let value = get_json(&agent(), &url)?;
    let models: Vec<ModelRow> =
        serde_json::from_value(value).map_err(|e| format!("unexpected model list: {e}"))?;
    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&models).map_err(|e| e.to_string())?
        );
        return Ok(ExitCode::SUCCESS);
    }
    if models.is_empty() {
        println!("No models matched.");
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{:<58} {:>10} {:>6}  tags",
        "repository", "downloads", "likes"
    );
    for model in &models {
        let tags: Vec<&str> = model
            .tags
            .iter()
            .filter(|t| {
                !t.starts_with("license:")
                    && !t.starts_with("dataset:")
                    && !t.starts_with("base_model:")
            })
            .take(5)
            .map(|s| s.as_str())
            .collect();
        println!(
            "{:<58} {:>10} {:>6}  {}",
            model.id,
            model.downloads.unwrap_or(0),
            model.likes.unwrap_or(0),
            tags.join(", ")
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn list_help() -> String {
    "strata hub list [--org ORG]... [--tag TAG]... [--search TEXT] [--gguf] [--abliterated] [--limit N] [--json]\n\
     \n\
     Lists Hugging Face repositories.  --org openbmb lists OpenBMB's models, --org AtomicChat Atomic Chat's, and\n\
     --tag harness-adapter the harness adapters (add --tag pi, --tag opencode, --tag omp or --tag codex to pick one).\n\
     --abliterated adds the abliterated tag; --gguf keeps only repositories with GGUF files."
        .to_string()
}

fn parse_files(args: &[OsString]) -> Result<Value, String> {
    let mut repo: Option<String> = None;
    let mut revision = "main".to_string();
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_str().unwrap_or("") {
            "-h" | "--help" => {
                println!("strata hub files REPO [--revision REV] [--json]\n\nLists the files of a Hugging Face repository with size and SHA-256 (LFS files).");
                return Ok(Value::Null);
            }
            "--revision" => revision = take_value(args, &mut i, "--revision")?,
            "--json" => json = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown option for `strata hub files`: {other}"))
            }
            other => {
                if repo.is_some() {
                    return Err("hub files takes one repository".to_string());
                }
                repo = Some(other.to_string());
            }
        }
        i += 1;
    }
    let repo = repo.ok_or_else(|| {
        "hub files needs a repository, for example openbmb/MiniCPM5-15B-A2.5B-GGUF".to_string()
    })?;
    let value = get_json(&agent(), &tree_url(&repo, &revision)?)?;
    let mut files: Vec<FileRow> =
        serde_json::from_value(value).map_err(|e| format!("unexpected file list: {e}"))?;
    files.retain(|f| f.kind.as_deref() != Some("directory"));
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&files).map_err(|e| e.to_string())?
        );
    } else {
        println!("{:<52} {:>12}  {}", "file", "bytes", "sha256");
        for f in &files {
            let sha = f.lfs.as_ref().map(|l| l.oid.as_str()).unwrap_or("");
            println!("{:<52} {:>12}  {}", f.path, f.size.unwrap_or(0), sha);
        }
    }
    Ok(Value::Null)
}

fn parse_download(args: &[OsString]) -> Result<ExitCode, String> {
    let mut repo: Option<String> = None;
    let mut revision = "main".to_string();
    let mut dest: Option<PathBuf> = None;
    let mut patterns: Vec<String> = Vec::new();
    let mut json = false;
    let mut dry_run = false;
    let mut merged = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_str().unwrap_or("") {
            "-h" | "--help" => {
                println!("{}", download_help());
                return Ok(ExitCode::SUCCESS);
            }
            "--revision" => revision = take_value(args, &mut i, "--revision")?,
            "--dest" | "--output-dir" => {
                dest = Some(PathBuf::from(take_value(args, &mut i, "--dest")?))
            }
            "--file" => patterns.push(take_value(args, &mut i, "--file")?),
            "--merged" => merged = true,
            "--json" => json = true,
            "--dry-run" => dry_run = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown option for `strata hub download`: {other}"))
            }
            other => {
                if repo.is_some() {
                    return Err("hub download takes one repository".to_string());
                }
                repo = Some(other.to_string());
            }
        }
        i += 1;
    }
    let repo = repo.ok_or_else(|| "hub download needs a repository".to_string())?;
    let value = get_json(&agent(), &tree_url(&repo, &revision)?)?;
    let mut files: Vec<FileRow> =
        serde_json::from_value(value).map_err(|e| format!("unexpected file list: {e}"))?;
    files.retain(|f| f.kind.as_deref() != Some("directory"));
    let mut selected = select_files(&files, &patterns)?;
    if merged {
        selected.retain(|file| !is_lora_adapter(&file.path));
        if selected.is_empty() {
            return Err(format!(
                "no merged model GGUF of {repo} matched (only LoRA/adapter files were selected); `strata hub files {repo}` lists them and `--file` can pick one"
            ));
        }
    }
    if selected.is_empty() {
        return Err(format!(
            "no file of {repo} matched; `strata hub files {repo}` lists them"
        ));
    }
    let total: u64 = selected
        .iter()
        .map(|f| f.lfs.as_ref().map(|l| l.size).or(f.size).unwrap_or(0))
        .sum();
    let target_dir = dest.unwrap_or_else(|| {
        env::var_os("STRATA_HUB_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("strata-hub"))
            .join(repo.rsplit('/').next().unwrap_or("model"))
    });
    if dry_run {
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &json!({"repo": repo, "revision": revision, "dest": target_dir, "bytes": total,
                "files": selected.iter().map(|f| f.path.clone()).collect::<Vec<_>>()})
                )
                .map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Would download {} file(s), {:.2} GB, to {}",
                selected.len(),
                total as f64 / 1e9,
                target_dir.display()
            );
            for f in &selected {
                println!("  {:<56} {:>12}", f.path, f.size.unwrap_or(0));
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    if !json {
        println!(
            "Downloading {} file(s), {:.2} GB, to {}",
            selected.len(),
            total as f64 / 1e9,
            target_dir.display()
        );
    }
    let agent = agent();
    let mut done: Vec<Value> = Vec::new();
    for (n, file) in selected.iter().enumerate() {
        let target = safe_join(&target_dir, &file.path)?;
        let url = encode_repo_url(&endpoint(), &repo, &["resolve", &revision, &file.path])?;
        if !json {
            println!(
                "[{}/{}] {} ({:.2} GB)",
                n + 1,
                selected.len(),
                file.path,
                file.size.unwrap_or(0) as f64 / 1e9
            );
        }
        let fetched = fetch_file(&agent, &url, &target, file, json)?;
        done.push(json!({"path": file.path, "bytes": file.size, "sha256": file.lfs.as_ref().map(|l| l.oid.clone()), "file": target, "downloaded": fetched}));
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&done).map_err(|e| e.to_string())?
        );
    } else {
        println!("Done. Use it with: strata hub use {}", target_dir.display());
    }
    Ok(ExitCode::SUCCESS)
}

fn download_help() -> String {
    "strata hub download REPO [--file GLOB]... [--merged] [--dest DIR] [--revision REV] [--dry-run] [--json]\n\
     \n\
     Downloads the model files of a repository (GGUF weights, or safetensors/configs, plus adapter files).  --file can be\n\
     repeated to pick files (a pattern is matched against the path and the file name, e.g. --file '*.gguf' --file 'adapter/*').\n\
     Without --file every .gguf is chosen; if there is none, the safetensors/config/tokenizer model files are.  Each file is\n\
     written beside a .part while it comes, resumed on the next run, and checked against the repository's size and SHA-256.\n\
     --merged keeps LoRA adapter files out (a name with 'lora', or a file under adapter/) and keeps the other selected\n\
     GGUF files.  Use it with --file to pick one quantization of a harness adapter's merged GGUF variant.  The default folder\n\
     is $STRATA_HUB_DIR or ./strata-hub/, under the repository's name."
        .to_string()
}

fn is_lora_adapter(path: &str) -> bool {
    let parts: Vec<String> = path
        .replace('\\', "/")
        .split('/')
        .filter(|part| !part.is_empty())
        .map(|part| part.to_ascii_lowercase())
        .collect();
    if parts.is_empty() {
        return false;
    }
    if parts.iter().any(|part| part.contains("lora")) {
        return true;
    }
    if parts[..parts.len() - 1]
        .iter()
        .any(|part| part == "adapter" || part == "adapters")
    {
        return true;
    }
    parts[parts.len() - 1].contains("adapter")
}

fn matches(pattern: &str, path: &str) -> bool {
    let Ok(compiled) = glob::Pattern::new(pattern) else {
        return false;
    };
    if compiled.matches(path) {
        return true;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    compiled.matches(name)
}

fn select_files(files: &[FileRow], patterns: &[String]) -> Result<Vec<FileRow>, String> {
    if !patterns.is_empty() {
        for p in patterns {
            if glob::Pattern::new(p).is_err() {
                return Err(format!("bad --file pattern: {p}"));
            }
        }
        return Ok(files
            .iter()
            .filter(|f| patterns.iter().any(|p| matches(p, &f.path)))
            .cloned()
            .collect());
    }
    let has_gguf = files
        .iter()
        .any(|f| f.path.to_lowercase().ends_with(".gguf"));
    if has_gguf {
        // the weights, plus a PEFT/GGUF LoRA adapter that may be stored beside them
        return Ok(files
            .iter()
            .filter(|f| {
                let low = f.path.to_lowercase();
                low.ends_with(".gguf")
                    || low.ends_with("adapter_model.safetensors")
                    || low == "adapter_config.json"
                    || low.starts_with("adapter/")
            })
            .cloned()
            .collect());
    }
    const MODEL_SUFFIXES: &[&str] = &[
        ".safetensors",
        ".bin",
        ".json",
        ".jinja",
        ".txt",
        ".model",
        ".tiktoken",
        ".py",
        ".pt",
    ];
    Ok(files
        .iter()
        .filter(|f| {
            let low = f.path.to_lowercase();
            MODEL_SUFFIXES.iter().any(|s| low.ends_with(s))
        })
        .cloned()
        .collect())
}

/// A repository path must stay under the destination folder.
fn safe_join(dir: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = Path::new(relative);
    for component in path.components() {
        match component {
            Component::Normal(_) => {}
            _ => {
                return Err(format!(
                    "refusing the repository path {relative:?} (it leaves the destination folder)"
                ))
            }
        }
    }
    Ok(dir.join(path))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        File::open(path).map_err(|e| format!("could not open {}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(|e| format!("could not read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn part_path(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

fn expected_size(file: &FileRow) -> Option<u64> {
    file.lfs.as_ref().map(|l| l.size).or(file.size)
}

fn already_complete(target: &Path, file: &FileRow) -> bool {
    let Some(size) = expected_size(file) else {
        return false;
    };
    let Ok(meta) = fs::metadata(target) else {
        return false;
    };
    if meta.len() != size {
        return false;
    }
    match file.lfs.as_ref() {
        Some(lfs) => sha256_file(target)
            .map(|s| s.eq_ignore_ascii_case(&lfs.oid))
            .unwrap_or(false),
        None => true,
    }
}

/// True when the file was already there; false when it was downloaded.
fn fetch_file(
    agent: &ureq::Agent,
    url: &str,
    target: &Path,
    file: &FileRow,
    quiet: bool,
) -> Result<bool, String> {
    if already_complete(target, file) {
        if !quiet {
            println!("  already here: {}", target.display());
        }
        return Ok(false);
    }
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    let part = part_path(target);
    let mut have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let expected = expected_size(file);
    if let Some(size) = expected {
        if have > size {
            let _ = fs::remove_file(&part);
            have = 0;
        }
    }
    let mut request = agent.get(url).set("User-Agent", &user_agent());
    if have > 0 {
        request = request.set("Range", &format!("bytes={have}-"));
    }
    let response = request.call().map_err(|e| match e {
        ureq::Error::Status(code, response) => format!(
            "HTTP {code} while downloading {url}: {}",
            response.status_text()
        ),
        other => format!("could not download {url}: {other}"),
    })?;
    let resumed = response.status() == 206 && have > 0;
    let mut out = if resumed {
        OpenOptions::new()
            .append(true)
            .open(&part)
            .map_err(|e| format!("could not continue {}: {e}", part.display()))?
    } else {
        have = 0;
        File::create(&part).map_err(|e| format!("could not create {}: {e}", part.display()))?
    };
    let mut reader = response.into_reader();
    let mut total = have;
    let mut last = Instant::now();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = reader
            .read(&mut buffer)
            .map_err(|e| format!("download of {url} stopped: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buffer[..n])
            .map_err(|e| format!("could not write {}: {e}", part.display()))?;
        total += n as u64;
        if !quiet && last.elapsed() >= Duration::from_secs(2) {
            match expected {
                Some(size) if size > 0 => {
                    eprintln!("  {:.1} / {:.1} GB", total as f64 / 1e9, size as f64 / 1e9)
                }
                _ => eprintln!("  {:.1} GB", total as f64 / 1e9),
            }
            last = Instant::now();
        }
    }
    out.sync_all()
        .map_err(|e| format!("could not finish {}: {e}", part.display()))?;
    drop(out);
    let got = fs::metadata(&part).map(|m| m.len()).unwrap_or(total);
    if let Some(size) = expected {
        if got != size {
            return Err(format!(
                "{} delivered {got} of {size} bytes; the partial file is kept and the next run resumes it",
                file.path
            ));
        }
    }
    if let Some(lfs) = file.lfs.as_ref() {
        let actual = sha256_file(&part)?;
        if !actual.eq_ignore_ascii_case(&lfs.oid) {
            let _ = fs::remove_file(&part);
            return Err(format!(
                "{} does not match the repository's SHA-256; the download was deleted",
                file.path
            ));
        }
    }
    if let Err(e) = fs::rename(&part, target) {
        // a rename over an existing file can fail on Windows; retry with the target removed
        let _ = fs::remove_file(target);
        fs::rename(&part, target)
            .map_err(|_| format!("could not put {} in place: {e}", target.display()))?;
    }
    if !quiet {
        println!("  saved: {}", target.display());
    }
    Ok(true)
}

fn use_path(args: &[OsString]) -> Result<ExitCode, String> {
    let Some(path) = args.first() else {
        return Err("hub use needs a folder or model file, for example: strata hub use strata-hub/MiniCPM5-15B-A2.5B-GGUF".to_string());
    };
    let path_text = path.to_string_lossy().to_string();
    if !Path::new(&path_text).exists() {
        return Err(format!("{path_text} does not exist"));
    }
    let mut launch_args: Vec<OsString> = vec![
        OsString::from("launch"),
        OsString::from("--model-path"),
        path.clone(),
    ];
    launch_args.extend(args.iter().skip(1).cloned());
    Ok(app::fallback(&launch_args))
}

pub fn run(args: &[OsString]) -> ExitCode {
    let Some(sub) = args.first().and_then(|s| s.to_str()) else {
        println!("{}", hub_help());
        return ExitCode::SUCCESS;
    };
    let rest = &args[1..];
    let result = match sub {
        "-h" | "--help" | "help" => {
            println!("{}", hub_help());
            Ok(ExitCode::SUCCESS)
        }
        "list" | "search" => list(rest),
        "files" | "show" => parse_files(rest).map(|_| ExitCode::SUCCESS),
        "download" | "get" => parse_download(rest),
        "use" => use_path(rest),
        other => Err(format!(
            "unknown hub command {other}; try `strata hub --help`"
        )),
    };
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("strata hub: {message}");
            ExitCode::from(2)
        }
    }
}

fn hub_help() -> String {
    "strata hub - browse and download models and harness adapters from Hugging Face\n\
     \n\
     usage:\n\
       strata hub list [--org ORG]... [--tag TAG]... [--search TEXT] [--gguf] [--abliterated] [--limit N] [--json]\n\
       strata hub files REPO [--revision REV] [--json]\n\
       strata hub download REPO [--file GLOB]... [--merged] [--dest DIR] [--revision REV] [--dry-run] [--json]\n\
       strata hub use PATH [extra launch arguments]\n\
     \n\
     examples:\n\
       strata hub list --org openbmb --gguf\n\
       strata hub list --org AtomicChat --gguf --tag harness-adapter\n\
       strata hub list --tag harness-adapter --tag pi\n\
       strata hub list --tag abliterated --search MiniCPM5\n\
       strata hub files openbmb/MiniCPM5-15B-A2.5B-GGUF\n\
       strata hub download openbmb/MiniCPM5-15B-A2.5B-GGUF --file '*Q4_K_M.gguf'\n\
       strata hub download harness-hub/Inkling-2-Mini-pi-adapted-GGUF --merged --file '*Q8_0.gguf'\n\
       strata hub use strata-hub/MiniCPM5-15B-A2.5B-GGUF\n\
     \n\
     A model the Strata engine cannot run is still listed and downloadable; `hub use` reports that when it starts\n\
     the launch, and a harness adapter's LoRA files are fetched for a runtime that can apply them (merged GGUF\n\
     variants are ordinary model files; --merged leaves the LoRA files out).  No network call is made until a hub\n\
     command runs."
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64, sha: Option<&str>) -> FileRow {
        FileRow {
            path: path.to_string(),
            size: Some(size),
            lfs: sha.map(|s| Lfs {
                oid: s.to_string(),
                size,
            }),
            kind: Some("file".to_string()),
        }
    }

    #[test]
    fn default_download_takes_the_ggufs_and_an_adapter_beside_them() {
        let files = vec![
            file("README.md", 100, None),
            file("model-Q4_K_M.gguf", 10, Some("aa")),
            file("adapter/adapter.gguf", 1, Some("bb")),
            file("adapter/adapter_config.json", 1, None),
        ];
        let selected: Vec<_> = select_files(&files, &[])
            .unwrap()
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(
            selected,
            vec![
                "model-Q4_K_M.gguf",
                "adapter/adapter.gguf",
                "adapter/adapter_config.json"
            ]
        );
    }

    #[test]
    fn a_safetensors_repository_takes_its_configs_not_its_readme() {
        let files = vec![
            file("README.md", 100, None),
            file("config.json", 1, None),
            file("model-00001-of-00002.safetensors", 10, Some("aa")),
            file("model.safetensors.index.json", 1, None),
            file("figures/plot.png", 100, None),
        ];
        let selected: Vec<_> = select_files(&files, &[])
            .unwrap()
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(
            selected,
            vec![
                "config.json",
                "model-00001-of-00002.safetensors",
                "model.safetensors.index.json"
            ]
        );
    }

    #[test]
    fn merged_download_keeps_model_files_and_leaves_lora_adapters_out() {
        let files = vec![
            file("model-Q8_0.gguf", 10, Some("aa")),
            file("model-lora-F16.gguf", 3, Some("bb")),
            file("adapter/adapter.gguf", 4, Some("cc")),
            file("mmproj-model.gguf", 2, Some("dd")),
        ];
        let mut selected = select_files(&files, &[]).unwrap();
        selected.retain(|file| !is_lora_adapter(&file.path));
        let paths: Vec<_> = selected.iter().map(|file| file.path.as_str()).collect();
        assert_eq!(paths, vec!["model-Q8_0.gguf", "mmproj-model.gguf"]);
        assert!(!is_lora_adapter("model-adapted-Q8_0.gguf"));
        assert!(is_lora_adapter("model-LoRA-F16.gguf"));
        assert!(is_lora_adapter("adapter/adapter.gguf"));
    }

    #[test]
    fn file_patterns_match_the_path_and_the_file_name() {
        let files = vec![
            file("adapter/adapter.gguf", 1, None),
            file("model-Q4_K_M.gguf", 2, None),
        ];
        let selected: Vec<_> = select_files(&files, &["*.gguf".to_string()])
            .unwrap()
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(selected.len(), 2);
        let selected: Vec<_> = select_files(&files, &["adapter/*".to_string()])
            .unwrap()
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(selected, vec!["adapter/adapter.gguf"]);
        assert!(select_files(&files, &["[".to_string()]).is_err());
    }

    #[test]
    fn a_repository_path_cannot_escape_the_destination() {
        assert!(safe_join(Path::new("/tmp/hub"), "../outside.gguf").is_err());
        assert!(safe_join(Path::new("/tmp/hub"), "/absolute.gguf").is_err());
        assert_eq!(
            safe_join(Path::new("/tmp/hub"), "adapter/a.gguf").unwrap(),
            Path::new("/tmp/hub/adapter/a.gguf")
        );
    }
}
