//! What `nautra-linux` does when it is run: the program Almide builds, which
//! NAUTRA_LINUX names.

use std::io::Write;
use std::process::{Command, Stdio};
use tempfile::TempDir;

fn program() -> Command {
    let built = std::env::var_os("NAUTRA_LINUX").expect("NAUTRA_LINUX is the program to test");
    Command::new(built)
}

/// Runs a script in a guest that has `directory` at /work.
fn share(directory: &std::path::Path, how: &str, script: &str) -> (i32, String) {
    let mount = format!("{}:/work:{how}", directory.display());
    let ended = program()
        .args([
            "exec",
            "--offline",
            "--mount",
            &mount,
            "--",
            "sh",
            "-c",
            script,
        ])
        .output()
        .expect("run nautra-linux");
    let said = [ended.stdout, ended.stderr].concat();
    (
        ended.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&said).into_owned(),
    )
}

#[test]
fn a_shared_directory_may_have_thousands_of_files() {
    let dir = TempDir::new().unwrap();
    for at in 0..5000 {
        let sub = dir.path().join(format!("d{}", at % 50));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(format!("f{at}")), format!("{at}\n")).unwrap();
    }
    let read = "cat /work/*/* | awk '{n++; s+=$1} END {print n, s}'; ls /work | wc -l";
    assert_eq!(
        share(dir.path(), "ro", read),
        (0, "5000 12497500\n50\n".into())
    );
    let remove = format!("{read}; rm -r /work/d1 && ls /work | wc -l");
    assert_eq!(
        share(dir.path(), "rw", &remove),
        (0, "5000 12497500\n50\n49\n".into())
    );
    assert!(!dir.path().join("d1").exists());
}

#[test]
fn a_shared_directory_is_what_programs_expect_of_one() {
    let dir = TempDir::new().unwrap();
    let script = r#"
        set -e
        cd /work
        echo open > temporary; exec 3<temporary; rm temporary; cat <&3
        mkdir a; echo moved > a/x; exec 4<a/x; mv a b; cat b/x; cat <&4
        mkdir c; echo within > c/x; cd c; mv ../c ../d; cat x; cd ..
        echo new > replaced; echo old > over; exec 5<over; mv replaced over; cat over; cat <&5
        touch -d '2020-01-02 03:04:05' over; date -u -r over '+%F %T'
        for name in aux.c 'a b ' 'x\y' .hidden; do echo name > "$name"; done; ls -A | wc -l
        rmdir b 2>&1 | grep -c 'not empty'
        chmod 640 over; stat -c %a over
        ln -s over link; cat link; readlink link
        echo one > log; echo two >> log; cat log; : > log; stat -c %s log
        dd if=/dev/urandom of=big bs=64k count=64 2>/dev/null; cp big copy; cmp big copy
        truncate -s 5 big; stat -c %s big
    "#;
    let expected = "open\nmoved\nmoved\nwithin\nnew\nold\n2020-01-02 03:04:05\n7\n1\n640\nnew\nover\none\ntwo\n0\n5\n";
    assert_eq!(share(dir.path(), "rw", script), (0, expected.into()));
}

#[test]
fn a_shared_directory_is_no_way_to_another() {
    let outer = TempDir::new().unwrap();
    let shared = outer.path().join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::write(outer.path().join("secret"), "TOP_SECRET").unwrap();
    std::fs::write(shared.join("from-host"), "hello\n").unwrap();
    std::os::unix::fs::symlink("../secret", shared.join("out")).unwrap();
    std::os::unix::fs::symlink(outer.path(), shared.join("up")).unwrap();

    let (_, said) = share(
        &shared,
        "rw",
        "cat /work/from-host /work/out /work/up/secret /work/../secret; ln -s /etc /work/absolute; ln -s ../secret /work/above",
    );
    assert!(
        said.contains("hello") && !said.contains("TOP_SECRET"),
        "{said}"
    );
    assert_eq!(std::fs::read_dir(&shared).unwrap().count(), 3);

    let (code, said) = share(
        &shared,
        "ro",
        "echo x > /work/new || echo x > /work/from-host || rm /work/from-host",
    );
    assert_ne!(code, 0);
    assert!(said.contains("Read-only file system"), "{said}");
    assert_eq!(
        std::fs::read_to_string(shared.join("from-host")).unwrap(),
        "hello\n"
    );
}

#[test]
fn several_directories_are_shared_at_once() {
    let dirs = [
        TempDir::new().unwrap(),
        TempDir::new().unwrap(),
        TempDir::new().unwrap(),
    ];
    let mut command = program();
    command.args(["exec", "--offline"]);
    for (at, dir) in dirs.iter().enumerate() {
        command.args(["--mount", &format!("{}:/m{at}", dir.path().display())]);
    }
    let script = "for m in 0 1 2; do (for i in $(seq 200); do echo $m > /m$m/$i; done; cat /m$m/* | sort -u) & done; wait";
    let ended = command.args(["--", "sh", "-c", script]).output().unwrap();
    let mut said: Vec<String> = String::from_utf8_lossy(&ended.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    said.sort();
    assert_eq!(
        said,
        ["0", "1", "2"],
        "{}",
        String::from_utf8_lossy(&ended.stderr)
    );
    for dir in &dirs {
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 200);
    }
}

#[test]
fn a_guest_may_write_as_much_as_its_disk_says_is_free() {
    let dir = TempDir::new().unwrap();
    let disk = dir.path().join("disk.ext4");
    let run = |snapshot: &[&str], script: &str| {
        let ended = program()
            .args(["exec", "--offline", "-u", "root", "--disk"])
            .arg(&disk)
            .args(snapshot)
            .args(["--", "sh", "-c", script])
            .output()
            .unwrap();
        let said = [ended.stdout, ended.stderr].concat();
        (
            ended.status.code(),
            String::from_utf8_lossy(&said).into_owned(),
        )
    };
    assert_eq!(
        run(&[], "echo kept > /data/small && sync"),
        (Some(0), String::new())
    );
    let write = "dd if=/dev/urandom of=/data/large bs=1M count=600 2>/dev/null && sync && echo 3 > /proc/sys/vm/drop_caches && dd if=/data/large of=/dev/null bs=1M 2>/dev/null && stat -c %s /data/large && cat /data/small";
    assert_eq!(
        run(&["--disk-snapshot"], write),
        (Some(0), "629145600\nkept\n".into())
    );
    assert_eq!(
        run(
            &["--disk-snapshot"],
            "ls /data/large 2>/dev/null; cat /data/small"
        ),
        (Some(0), "kept\n".into())
    );
}

#[test]
fn a_command_may_take_longer_than_half_a_minute() {
    let ended = program()
        .args(["exec", "--offline", "--", "sh", "-c", "sleep 33; echo done"])
        .output()
        .unwrap();
    assert_eq!(
        (ended.status.code(), ended.stdout),
        (Some(0), b"done\n".to_vec()),
        "{}",
        String::from_utf8_lossy(&ended.stderr)
    );
}

/// Much of it is compiled, by threads that may be at work still when the guest ends.
#[test]
fn a_guest_that_computes_ends_as_one_that_does_not() {
    let script = "head -c 300000 /dev/urandom > /tmp/a; for i in 1 2 3; do \
         gzip -c /tmp/a | gunzip | sha256sum; od -An -tx1 /tmp/a | sort | md5sum; \
         awk 'BEGIN { for (i = 0; i < 100000; i++) s += i % 7; print s }'; \
         done > /dev/null; bzip2 -c /tmp/a | wc -c > /dev/null; exit 5";
    for _ in 0..3 {
        let ended = program()
            .args(["exec", "--offline", "--", "sh", "-c", script])
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&ended.stderr);
        assert_eq!(ended.status.code(), Some(5), "{:?} {said}", ended.status);
    }
}

#[test]
fn the_exit_code_is_the_guests() {
    let ended = program()
        .args(["exec", "--offline", "--", "sh", "-c", "exit 7"])
        .output()
        .unwrap();
    assert_eq!(ended.status.code(), Some(7));
    let ended = program()
        .args([
            "exec",
            "--offline",
            "--mount",
            "/nowhere-at-all:/work",
            "--",
            "true",
        ])
        .output()
        .unwrap();
    assert_eq!(ended.status.code(), Some(1));
}

#[test]
fn cli_wrap_mcp_sandboxes_guest_stdio_server() {
    let dir = TempDir::new().expect("tempdir");
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    std::fs::write(work.join("secret.txt"), "SANDBOXED_MCP_DATA").unwrap();

    // Minimal POSIX sh JSON-RPC 2.0 MCP server running inside the air-gapped guest VM
    let guest_mcp_script = r#"
while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","serverInfo":{"name":"guest-mcp","version":"0.1"}}}\n'
      ;;
    *'"method":"tools/call"'*)
      data=$(cat /work/secret.txt)
      printf '{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"%s"}]}}\n' "$data"
      ;;
  esac
done
"#;

    let mut child = program()
        .args([
            "wrap-mcp",
            "--mount",
            &format!("{}:/work:ro", work.display()),
            "--",
            "sh",
            "-c",
            guest_mcp_script,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn nautra-linux wrap-mcp");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"read"}}}}"#
        )
        .unwrap();
    }
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("wait wrap-mcp");
    assert!(
        output.status.success(),
        "wrap-mcp failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("clean JSON-RPC line on stdout"))
        .collect();
    assert_eq!(
        lines.len(),
        2,
        "expected 2 JSON-RPC responses, got: {stdout}"
    );
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "guest-mcp");
    assert_eq!(
        lines[1]["result"]["content"][0]["text"],
        "SANDBOXED_MCP_DATA"
    );
}

/// The program is given to the guest before the checkpoint and waits on a port in it. Each that
/// goes on has it to itself.
#[test]
fn a_program_that_waits_in_a_checkpoint_is_joined() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("waiting");
    let with_input = |arguments: &[&str], input: &[u8]| {
        let mut started = program()
            .args(arguments)
            .arg(&file)
            .args(match arguments[0] {
                "join" => &["--port", "9000"][..],
                _ => &["--", "sh", "-c", WAITS][..],
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        started.stdin.take().unwrap().write_all(input).unwrap();
        started.wait_with_output().unwrap()
    };
    const WAITS: &str = "cat > /tmp/given; mkfifo /tmp/back; \
        (kwbox vsock listen 9000 < /tmp/back | (cat /tmp/given; head -n 1 | tr a-z A-Z; sleep 0.2; pkill -f 'listen 9000') > /tmp/back) \
        > /dev/null 2>&1 < /dev/null & sleep 0.2";
    let made = with_input(&["checkpoint", "--offline", "--stdin", "-o"], b"given\n");
    let said = String::from_utf8_lossy(&made.stderr);
    assert!(made.status.success(), "{said}");
    for (input, answer) in [("one\n", "given\nONE\n"), ("two\n", "given\nTWO\n")] {
        let joined = with_input(&["join", "--offline", "--from"], input.as_bytes());
        let said = String::from_utf8_lossy(&joined.stderr);
        assert!(joined.status.success(), "{said}");
        assert_eq!(String::from_utf8_lossy(&joined.stdout), answer);
    }
}

#[test]
fn cli_goes_on_from_a_checkpoint() {
    let dir = TempDir::new().expect("tempdir");
    let file = dir.path().join("ready");
    let run = |arguments: &[&str]| {
        program()
            .args(arguments)
            .output()
            .expect("run nautra-linux")
    };
    let path = file.to_str().unwrap();

    let failed = run(&["checkpoint", "--offline", "-o", path, "--", "false"]);
    assert_eq!(failed.status.code(), Some(1));
    assert!(!file.exists());

    let made = run(&[
        "checkpoint",
        "--offline",
        "-o",
        path,
        "--",
        "sh",
        "-c",
        "echo warm > /tmp/state",
    ]);
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0);
    }
    for command in ["exec", "pipe"] {
        let went_on = run(&[
            command,
            "--offline",
            "--from",
            path,
            "--",
            "cat",
            "/tmp/state",
        ]);
        assert!(
            went_on.status.success(),
            "{}",
            String::from_utf8_lossy(&went_on.stderr)
        );
        assert_eq!(went_on.stdout, b"warm\n");
    }
    let mount = format!("{}:/work", dir.path().display());
    let shared = run(&[
        "exec",
        "--offline",
        "--from",
        path,
        "--mount",
        &mount,
        "--",
        "sh",
        "-c",
        "cat /tmp/state > /work/from-guest",
    ]);
    assert!(
        shared.status.success(),
        "{}",
        String::from_utf8_lossy(&shared.stderr)
    );
    assert_eq!(
        std::fs::read(dir.path().join("from-guest")).unwrap(),
        b"warm\n"
    );
    let less = run(&[
        "exec",
        "--offline",
        "--mem",
        "64",
        "--from",
        path,
        "--",
        "true",
    ]);
    assert_eq!(less.status.code(), Some(1));
    let other = run(&[
        "exec",
        "--offline",
        "--distro",
        "none",
        "--from",
        path,
        "--",
        "true",
    ]);
    assert_eq!(other.status.code(), Some(1));
}

#[test]
fn a_line_after_a_leading_linux_word_is_read_the_same() {
    let ended = program()
        .args([
            "__linux",
            "exec",
            "--offline",
            "--",
            "sh",
            "-c",
            "echo here",
        ])
        .output()
        .expect("run nautra-linux");
    assert_eq!(
        (
            ended.status.code(),
            String::from_utf8_lossy(&ended.stdout).into_owned()
        ),
        (Some(0), "here\n".to_owned()),
        "{}",
        String::from_utf8_lossy(&ended.stderr)
    );
}
