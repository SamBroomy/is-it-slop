//! End-to-end tests of the `is-it-slop` binary: input handling, output formats, exit status.

#![expect(
    clippy::unwrap_used,
    reason = "integration tests fail through panicking assertions"
)]

use std::{
    fmt::Write as _,
    io::Write,
    process::{Command, Output, Stdio},
};

use is_it_slop_cli::{AGENT_ENV, AGENT_ENV_VARS, BATCH_SIZE};

/// Inference settings the runs below must not inherit from the test's environment.
const INFERENCE_ENV_VARS: [&str; 2] = ["IS_IT_SLOP_BACKEND", "IS_IT_SLOP_CPU_FALLBACK"];

fn run_with_env(args: &[&str], stdin: &str, extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_is-it-slop"));
    for var in AGENT_ENV_VARS
        .iter()
        .chain(&[AGENT_ENV])
        .chain(&INFERENCE_ENV_VARS)
    {
        cmd.env_remove(var);
    }
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd
        .args(args)
        .args(["--color", "never"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("binary spawns");
    match child.stdin.take().unwrap().write_all(stdin.as_bytes()) {
        // The binary exited without reading, e.g. on a usage error.
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
        written => written.unwrap(),
    }
    child.wait_with_output().expect("binary exits")
}

fn run(args: &[&str], stdin: &str) -> Output {
    run_with_env(args, stdin, &[])
}

fn stdout_lines(output: &Output) -> Vec<String> {
    assert!(
        output.status.success(),
        "exit {:?}, stderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone())
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn write_files(dir: &std::path::Path, files: &[(&str, &str)]) -> Vec<String> {
    files
        .iter()
        .map(|(name, text)| {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            path.to_str().unwrap().to_owned()
        })
        .collect()
}

#[test]
fn stdin_lines_are_labelled_by_line_number() {
    let output = run(
        &["--input", "lines", "-o", "label"],
        "First document here.\n\nThird line is the second document.\n",
    );
    let lines = stdout_lines(&output);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].starts_with("1: "), "{lines:?}");
    assert!(lines[1].starts_with("3: "), "{lines:?}");
}

#[test]
fn jsonl_ids_pass_through_to_jsonl_output() {
    let output = run(
        &["-i", "jsonl", "-o", "jsonl"],
        r#"{"id": "alpha", "text": "Some text to classify."}
{"text": "A record without an id."}
{"id": 7, "text": "A record with a numeric id."}
"#,
    );
    let lines = stdout_lines(&output);
    assert_eq!(lines.len(), 3, "{lines:?}");
    let rows: Vec<serde_json::Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["id"], "alpha");
    assert_eq!(rows[0]["status"], "ok");
    assert_eq!(rows[1]["id"], "2");
    assert_eq!(rows[2]["id"], 7, "numeric ids keep their type");
}

#[test]
fn json_is_always_an_array_with_ids() {
    let output = run(&["-o", "json", "Just one document."], "");
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).unwrap();
    assert!(output.status.success());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "argument");
    assert_eq!(rows[0]["status"], "ok");
}

#[test]
fn multiple_files_are_prefixed_by_path() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_files(
        dir.path(),
        &[
            ("a.txt", "The first file's text."),
            ("b.txt", "The second file's text."),
        ],
    );

    let output = run(&["-f", &paths[0], "-f", &paths[1], "-o", "score"], "");
    let lines = stdout_lines(&output);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].starts_with(&format!("{}: ", paths[0])),
        "{lines:?}"
    );
    assert!(
        lines[1].starts_with(&format!("{}: ", paths[1])),
        "{lines:?}"
    );
}

#[test]
fn single_file_has_no_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_files(dir.path(), &[("a.txt", "Just one file's text.")]);

    let output = run(&["-f", &paths[0], "-o", "label"], "");
    let lines = stdout_lines(&output);
    assert!(
        matches!(
            lines.as_slice(),
            [label] if matches!(label.as_str(), "Human" | "AI" | "Mixed" | "Uncertain")
        ),
        "{lines:?}"
    );
}

#[test]
fn pretty_multi_document_run_ends_with_a_summary() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_files(
        dir.path(),
        &[("a.txt", "The first file's text."), ("b.txt", "  ")],
    );

    let output = run(&["-f", &paths[0], "-f", &paths[1]], "");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a failed document fails the run"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let row = stdout
        .lines()
        .find(|l| l.contains("a.txt"))
        .unwrap_or_else(|| panic!("no row for a.txt in {stdout}"));
    assert!(row.contains("% AI"), "one compact row per document: {row}");
    let summary = stdout.trim_end().lines().last().unwrap_or("");
    assert!(
        summary.starts_with("2 documents: ") && summary.ends_with(", 1 failed"),
        "{stdout}"
    );
    assert!(stderr(&output).contains("b.txt"), "{}", stderr(&output));
}

#[test]
fn agent_env_auto_switches_and_no_agent_overrides() {
    let auto = run_with_env(
        &["A short text."],
        "",
        &[("CLAUDE_CODE_SESSION_ID", "sess-1")],
    );
    assert!(auto.status.success());
    let auto_out = String::from_utf8_lossy(&auto.stdout);
    assert!(
        auto_out.contains("classification:") && auto_out.contains("branches:"),
        "{auto_out}"
    );

    let quiet = run_with_env(
        &["--quiet", "A short text."],
        "",
        &[("CLAUDE_CODE_SESSION_ID", "sess-1")],
    );
    let quiet_out = String::from_utf8_lossy(&quiet.stdout);
    assert!(
        quiet_out.starts_with("classification="),
        "--quiet keeps agent mode: {quiet_out}"
    );

    let forced_human = run_with_env(
        &["--no-agent", "A short text."],
        "",
        &[("CLAUDE_CODE_SESSION_ID", "sess-1")],
    );
    assert!(forced_human.status.success());
    let human_out = String::from_utf8_lossy(&forced_human.stdout);
    assert!(
        human_out.contains("Overall") && human_out.contains("Word choice"),
        "{human_out}"
    );
}

#[test]
fn blank_document_in_a_multi_file_run_is_an_error_row_in_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_files(
        dir.path(),
        &[("empty.txt", "  \n"), ("full.txt", "Some real text.")],
    );

    let output = run(&["-f", &paths[0], "-f", &paths[1], "-o", "jsonl"], "");
    assert_eq!(output.status.code(), Some(1));
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0]["status"], "error");
    assert_eq!(rows[0]["id"], paths[0]);
    assert!(
        rows[0]["error"]
            .as_str()
            .unwrap()
            .contains("empty or only whitespace")
    );
    assert_eq!(rows[1]["status"], "ok");
}

#[test]
fn missing_file_fails_naming_the_path() {
    let output = run(&["-f", "/nonexistent/for-sure.txt"], "");
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).contains("for-sure.txt"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn a_failed_file_is_named_once() {
    let single = stderr(&run(&["-f", "/nonexistent/for-sure.txt"], ""));
    assert_eq!(single.matches("for-sure.txt").count(), 1, "{single}");

    let several = stderr(&run(
        &["-f", "/nonexistent/a.txt", "-f", "/nonexistent/b.txt"],
        "",
    ));
    assert_eq!(several.matches("a.txt").count(), 1, "{several}");

    let rows = run(&["-f", "/nonexistent/a.txt", "-o", "jsonl"], "");
    let row: serde_json::Value = serde_json::from_slice(&rows.stdout).unwrap();
    assert_eq!(row["id"], "/nonexistent/a.txt");
    assert!(!row["error"].as_str().unwrap().contains("a.txt"), "{row}");
}

#[test]
fn invalid_environment_values_name_the_variable_and_the_value() {
    for (name, value) in [
        ("IS_IT_SLOP_AGENT", "yes"),
        ("IS_IT_SLOP_BACKEND", "bogus"),
        ("IS_IT_SLOP_CPU_FALLBACK", "maybe"),
    ] {
        let output = run_with_env(&["text"], "", &[(name, value)]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        let message = stderr(&output);
        assert!(
            message.contains(&format!("{name}: unknown ")) && message.contains(value),
            "{message}"
        );
    }
}

#[test]
fn exit_status_reports_whether_any_document_is_ai() {
    // Uniform generated-sounding prose the model reliably calls AI.
    let ai = "Strong scientific evidence supports the assertion that the study of history \
              can provide a range of intellectual benefits. In particular, developing \
              critical thinking, contextual awareness, and a deeper understanding of \
              cause-and-effect relationships in human affairs.";
    let output = run(&["-e", "-o", "label", ai], "");
    let label = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let expected = match label.as_str() {
        "AI" => 0,
        "Human" => 1,
        "Mixed" => 3,
        "Uncertain" => 4,
        other => panic!("unexpected label {other:?}"),
    };
    assert_eq!(output.status.code(), Some(expected), "label {label}");

    let output = run(&["-e", "-i", "lines", "-o", "label"], "\n\n");
    assert_eq!(output.status.code(), Some(1), "no documents means no AI");

    let output = run(&["-e", "-f", "/nonexistent/for-sure.txt"], "");
    assert_eq!(
        output.status.code(),
        Some(2),
        "errors are 2 under --exit-status"
    );

    let output = run(&["-e", "-o", "json", "--quiet", "some text"], "");
    assert_eq!(
        output.status.code(),
        Some(2),
        "a run rejected before it starts is an error, not Human"
    );
}

#[test]
fn a_text_too_short_to_judge_is_uncertain_unless_a_threshold_forces_it() {
    let text = "See you at 3pm.";
    let rows = stdout_lines(&run(&["-o", "tsv", text], ""));
    assert!(
        rows[1].starts_with("argument\tuncertain\ttoo_short\tclose\t"),
        "{rows:?}"
    );
    let output = run(&["-e", "-o", "label", text], "");
    assert_eq!(
        output.status.code(),
        Some(4),
        "Uncertain under --exit-status"
    );

    let rows = stdout_lines(&run(&["-o", "tsv", "-t", "0.01", text], ""));
    assert!(
        rows[1].starts_with("argument\tai\tthreshold\tclose\t"),
        "{rows:?}"
    );
}

#[test]
fn dash_argument_reads_stdin() {
    let output = run(&["-o", "json", "-"], "Text that arrives on standard input.");
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&stdout_lines(&output).concat()).unwrap();
    assert_eq!(rows[0]["id"], "stdin");
}

#[test]
fn verbose_and_quiet_only_apply_to_pretty_and_agent() {
    let output = run(&["-o", "json", "-v", "some text"], "");
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert!(
        stderr(&output).contains("--output pretty and agent"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn contradictory_format_flags_and_double_stdin_are_rejected() {
    for args in [
        &["--agent", "-o", "json", "some text"][..],
        &["--no-agent", "-o", "agent", "some text"][..],
        &["-f", "-", "-f", "-"][..],
    ] {
        let output = run(args, "piped text");
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn invalid_inference_env_is_a_usage_error_unless_a_flag_overrides_it() {
    for (var, flag) in [
        ("IS_IT_SLOP_BACKEND", &["--backend", "flex"][..]),
        ("IS_IT_SLOP_CPU_FALLBACK", &["--no-cpu-fallback"][..]),
    ] {
        let env = [(var, "bogus")];
        for args in [&["-o", "label", "some text"][..], &["--backend-info"][..]] {
            let output = run_with_env(args, "", &env);
            assert_eq!(
                output.status.code(),
                Some(2),
                "{var} {args:?}: {}",
                stderr(&output)
            );
            assert!(stderr(&output).contains(var), "{var}: {}", stderr(&output));
        }
        let args = [flag, &["-o", "label", "some text"]].concat();
        let output = run_with_env(&args, "", &env);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn binary_prints_one_for_ai_and_zero_for_human_at_the_threshold() {
    let text = "A short text to score.";
    assert_eq!(
        stdout_lines(&run(&["-o", "binary", "-t", "0", text], "")),
        ["1"]
    );
    assert_eq!(
        stdout_lines(&run(&["-o", "binary", "-t", "1", text], "")),
        ["0"]
    );
    let default = stdout_lines(&run(&["-o", "binary", text], ""));
    assert!(default == ["0"] || default == ["1"], "{default:?}");
}

#[test]
fn results_keep_input_order_across_batches_with_errors_in_place() {
    // The records span three passes; the blank one sits inside the second and must fail in place.
    let total = 2 * BATCH_SIZE + 6;
    let blank = BATCH_SIZE + 3;
    let mut stdin = String::new();
    for i in 1..=total {
        let text = if i == blank {
            String::new()
        } else {
            format!("Record number {i} has some ordinary text in it.")
        };
        writeln!(stdin, "{{\"id\": {i}, \"text\": \"{text}\"}}").unwrap();
    }
    let output = run(&["-i", "jsonl", "-o", "jsonl"], &stdin);
    assert_eq!(
        output.status.code(),
        Some(1),
        "one failed record fails the run"
    );
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), total);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["id"], i as u64 + 1, "row {i} out of order: {row}");
        let expected = if i + 1 == blank { "error" } else { "ok" };
        assert_eq!(row["status"], expected, "row {i}: {row}");
    }
}

#[test]
fn a_full_batch_is_written_before_stdin_closes() {
    use std::{
        io::{BufRead, BufReader},
        sync::mpsc,
        time::Duration,
    };

    let mut child = Command::new(env!("CARGO_BIN_EXE_is-it-slop"))
        .args(["-i", "lines", "-o", "score", "--color", "never"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();

    // Exactly one pass, and the pipe stays open so a collect-everything loop would never print.
    for i in 1..=BATCH_SIZE {
        writeln!(stdin, "Line {i} of text that is still waiting for more.").unwrap();
    }
    stdin.flush().unwrap();

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        BufReader::new(stdout).read_line(&mut first).unwrap();
        tx.send(first).unwrap();
    });
    let first = rx
        .recv_timeout(Duration::from_secs(120))
        .expect("the first batch streams out while stdin is still open");
    assert!(first.starts_with("1: "), "{first:?}");

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn empty_lines_input_yields_an_empty_json_array() {
    let output = run(&["-i", "lines", "-o", "json"], "\n\n");
    assert_eq!(stdout_lines(&output), vec!["[]"]);
}

#[test]
fn chunks_lists_each_chunk_with_its_text() {
    let output = run(&["--chunks", "A short single-chunk document."], "");
    let lines = stdout_lines(&output);
    assert!(lines.iter().any(|l| l == "Chunks"), "{lines:?}");
    let rows: Vec<&String> = lines
        .iter()
        .skip_while(|l| *l != "Chunks")
        .skip(1)
        .collect();
    assert_eq!(rows.len(), 1, "one chunk row: {lines:?}");
    assert!(rows[0].starts_with("  1  "), "{}", rows[0]);
    assert!(
        rows[0].ends_with("% AI  A short single-chunk document."),
        "{}",
        rows[0]
    );

    let output = run(&["-o", "jsonl", "--chunks", "some text"], "");
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert!(stderr(&output).contains("--chunks"), "{}", stderr(&output));
}

#[test]
fn batch_size_one_streams_each_line_and_zero_is_rejected() {
    use std::{
        io::{BufRead, BufReader},
        sync::mpsc,
        time::Duration,
    };

    let bad = run(&["--batch-size", "0", "some text"], "");
    assert_eq!(
        bad.status.code(),
        Some(2),
        "zero batch size must be rejected"
    );

    let mut child = Command::new(env!("CARGO_BIN_EXE_is-it-slop"))
        .args([
            "-i",
            "jsonl",
            "-o",
            "jsonl",
            "--batch-size",
            "1",
            "--color",
            "never",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();

    writeln!(
        stdin,
        r#"{{"id": "first", "text": "Streaming one line at a time."}}"#
    )
    .unwrap();
    stdin.flush().unwrap();

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        BufReader::new(stdout).read_line(&mut first).unwrap();
        tx.send(first).unwrap();
    });
    let first = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("a single line flushes immediately with --batch-size 1");
    let row: serde_json::Value = serde_json::from_str(&first).unwrap();
    assert_eq!(row["id"], "first");
    assert_eq!(row["status"], "ok");

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn parallel_readers_and_workers_preserve_order_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_files(
        dir.path(),
        &[
            ("a.txt", "First document in file a."),
            ("b.txt", "Second document in file b."),
            ("c.txt", "Third document in file c."),
        ],
    );
    let missing = dir.path().join("missing.txt");
    let missing = missing.to_str().unwrap();
    let output = run(
        &[
            "-f",
            &paths[0],
            "-f",
            missing,
            "-f",
            &paths[1],
            "-f",
            &paths[2],
            "--threads",
            "3",
            "--readers",
            "2",
            "-o",
            "jsonl",
        ],
        "",
    );
    assert_eq!(output.status.code(), Some(1), "one document failed");
    let lines: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(lines.len(), 4, "{lines:?}");
    let rows: Vec<serde_json::Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["id"], paths[0]);
    assert_eq!(rows[0]["status"], "ok");
    assert_eq!(rows[1]["id"], missing);
    assert_eq!(rows[1]["status"], "error");
    assert_eq!(rows[2]["id"], paths[1]);
    assert_eq!(rows[3]["id"], paths[2]);
}

#[test]
fn multiple_workers_keep_json_array_well_formed() {
    let input = "one\ntwo\nthree\nfour\nfive\n";
    let output = run(
        &[
            "--input",
            "lines",
            "--batch-size",
            "1",
            "--threads",
            "3",
            "-o",
            "json",
        ],
        input,
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(rows.len(), 5);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["id"], (index + 1).to_string());
        assert_eq!(row["status"], "ok");
    }
}

#[test]
fn closed_stdout_exits_cleanly_while_workers_are_busy() {
    use std::{
        io::{BufRead, BufReader},
        sync::mpsc,
        time::Duration,
    };

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lines.txt");
    let text = "Document number.\n".repeat(200);
    std::fs::write(&path, text).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_is-it-slop"))
        .args([
            "--input",
            "lines",
            "-f",
            path.to_str().unwrap(),
            "--batch-size",
            "1",
            "--threads",
            "2",
            "-o",
            "jsonl",
            "--color",
            "never",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("binary spawns");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        BufReader::new(stdout).read_line(&mut first).unwrap();
        tx.send(first).unwrap();
    });
    let first = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("the first document flushes");
    assert!(first.contains("\"status\":\"ok\""), "{first}");
    // The reader thread dropped stdout after one line; the next write sees EPIPE.
    let status = child.wait().expect("binary exits");
    assert!(status.success(), "broken pipe must exit 0, got {status:?}");
}

#[test]
fn stats_go_to_stderr_and_leave_stdout_alone() {
    let input = "A first line of text to score.\nA second line of text to score.\n";
    let plain = run(&["-i", "lines", "-o", "jsonl"], input);
    let with_stats = run(&["-i", "lines", "-o", "jsonl", "--stats"], input);
    assert!(with_stats.status.success());
    assert_eq!(with_stats.stdout, plain.stdout);
    assert!(!stderr(&plain).contains("stats:"));
    let line = stderr(&with_stats);
    assert!(
        line.starts_with("stats: documents=2 scored=2 failed=0 tokens="),
        "{line}"
    );
    assert!(line.contains(" backend="), "{line}");
}
