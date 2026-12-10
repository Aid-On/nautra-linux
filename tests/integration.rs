use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use unkernel_rs::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, AuditEvent, ExecOptions, MonitorConfig,
    MountSpec, Vm, VmConfig, open_audit_file,
};

fn test_vm_config() -> VmConfig {
    VmConfig {
        memory_mib: 128,
        offline: true,
        jit: true,
        ..VmConfig::default()
    }
}

#[test]
fn smp_guest_runs_concurrent_jobs_with_jit() {
    let vm = Vm::boot(VmConfig {
        cpus: 4,
        memory_mib: 256,
        ..test_vm_config()
    })
    .expect("boot SMP guest");
    let result = vm
        .exec(&ExecOptions::shell(
            r#"
        set -e
        nproc
        cat /sys/devices/system/cpu/online
        for i in 1 2 3 4; do
            (seq "$((i * 1000))" | sort -nr | head -n 1 > /tmp/job-$i) &
        done
        wait
        cat /tmp/job-*
    "#,
        ))
        .expect("parallel guest jobs");
    assert_eq!(result.exit_code, Some(0), "{}", result.stderr_lossy());
    assert_eq!(result.stdout_lossy(), "4\n0-3\n1000\n2000\n3000\n4000\n");
    assert_eq!(vm.timings().cpus, 4);
    let jit = vm.jit_stats();
    assert!(jit.compiled > 0);
    assert_eq!(jit.failed, 0);
    vm.shutdown();
}

#[test]
fn exec_stdout_stderr_stdin_env_cwd_exit_code() {
    let vm = Vm::boot(test_vm_config()).expect("boot VM");

    let mut opts = ExecOptions::shell("echo OUT:$MY_VAR:$(pwd); echo ERR_LINE >&2; cat; exit 42");
    opts.cwd = Some("/tmp".into());
    opts.env.insert("MY_VAR".into(), "rust_wasm".into());
    opts.stdin = Some(b"PIPED_INPUT\n".to_vec());

    let res = vm.exec(&opts).expect("exec");
    assert_eq!(res.exit_code, Some(42));
    assert_eq!(res.stdout_lossy(), "OUT:rust_wasm:/tmp\nPIPED_INPUT\n");
    assert_eq!(res.stderr_lossy(), "ERR_LINE\n");
    vm.shutdown();
}

#[test]
fn fake_root_and_airgap_isolation() {
    let vm = Vm::boot(test_vm_config()).expect("boot VM");

    let mut root_opts =
        ExecOptions::shell("id -u && touch /etc/isolated_test_file && ls /etc/isolated_test_file");
    root_opts.user = Some("root".into());
    let r = vm.exec(&root_opts).expect("root exec");
    assert_eq!(r.exit_code, Some(0));
    assert!(r.stdout_lossy().starts_with("0\n"));

    let net_res = vm
        .exec(&ExecOptions::shell(
            "wget -q -T 2 -O - http://1.1.1.1 2>&1; echo RC=$?",
        ))
        .expect("net probe");
    assert!(!net_res.stdout_lossy().contains("RC=0"));
    vm.shutdown();
}

#[test]
fn a_mounted_directory_may_have_thousands_of_files() {
    let dir = TempDir::new().unwrap();
    for at in 0..5000 {
        let sub = dir.path().join(format!("d{}", at % 50));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(format!("f{at}")), format!("{at}\n")).unwrap();
    }
    for cow in [false, true] {
        let mut cfg = test_vm_config();
        cfg.mounts.push(MountSpec {
            host_path: dir.path().to_path_buf(),
            guest_path: "/work".into(),
            read_only: !cow,
            copy_on_write: cow,
        });
        let vm = Vm::boot(cfg).expect("boot VM");
        let read = vm
            .exec(&ExecOptions::shell(
                "cat /work/*/* | awk '{n++; s+=$1} END {print n, s}'; cat /work/d0/f0; ls /work | wc -l",
            ))
            .expect("read every file");
        assert_eq!(
            read.stdout_lossy(),
            "5000 12497500\n0\n50\n",
            "{}",
            read.stderr_lossy()
        );
        if cow {
            let removed = vm
                .exec(&ExecOptions::shell("rm -r /work/d1 && ls /work | wc -l"))
                .expect("remove a directory");
            assert_eq!(removed.stdout_lossy(), "49\n", "{}", removed.stderr_lossy());
        }
        vm.shutdown();
    }
    assert!(dir.path().join("d1/f1").exists());
}

#[test]
fn mount_9p_rw_ro_and_escape_prevention() {
    let outer = TempDir::new().expect("outer tempdir");
    let secret_file = outer.path().join("host_secret.txt");
    std::fs::write(&secret_file, "TOP_SECRET_OUTSIDE_MOUNT").unwrap();

    let workspace = outer.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    std::fs::write(workspace.join("from_host.txt"), "hello-host\n").unwrap();

    // Symlink pointing outside the mounted workspace
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_file, workspace.join("escape_link")).unwrap();

    let mut cfg = test_vm_config();
    cfg.mounts.push(MountSpec {
        host_path: workspace.clone(),
        guest_path: "/workspace".into(),
        read_only: false,
        copy_on_write: false,
    });
    cfg.mounts.push(MountSpec {
        host_path: workspace.clone(),
        guest_path: "/ro".into(),
        read_only: true,
        copy_on_write: false,
    });

    let vm = Vm::boot(cfg).expect("boot VM with 9p mounts");

    // 1. RW mount read & write
    let rw = vm
        .exec(&ExecOptions::shell(
            "cat /workspace/from_host.txt && printf 'hello-guest\\n' > /workspace/from_guest.txt && mkdir /workspace/sub && echo nested > /workspace/sub/a.txt",
        ))
        .expect("rw mount exec");
    assert_eq!(rw.exit_code, Some(0), "stderr: {}", rw.stderr_lossy());
    assert_eq!(rw.stdout_lossy(), "hello-host\n");
    assert_eq!(
        std::fs::read_to_string(workspace.join("from_guest.txt")).unwrap(),
        "hello-guest\n"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("sub/a.txt")).unwrap(),
        "nested\n"
    );

    // 2. RO mount blocks mutation
    let ro = vm
        .exec(&ExecOptions::shell(
            "cat /ro/from_host.txt && (echo evil > /ro/blocked.txt 2>&1; echo RC=$?)",
        ))
        .expect("ro mount exec");
    assert!(ro.stdout_lossy().contains("hello-host"));
    assert!(!ro.stdout_lossy().contains("RC=0"));
    assert!(!workspace.join("blocked.txt").exists());

    // 3. Symlink escape must NOT reveal host_secret.txt
    let esc = vm
        .exec(&ExecOptions::shell(
            "cat /workspace/escape_link 2>&1 || true",
        ))
        .expect("escape test");
    assert!(
        !esc.stdout_lossy().contains("TOP_SECRET_OUTSIDE_MOUNT"),
        "symlink escape leaked secret: {}",
        esc.stdout_lossy()
    );

    vm.shutdown();
}

#[test]
fn cranelift_jit_compiles_blocks_without_errors() {
    let vm = Vm::boot(test_vm_config()).expect("boot VM");
    let res = vm
        .exec(&ExecOptions::shell("seq 15000 | sort -r | head -n 1"))
        .expect("sort exec");
    assert_eq!(res.exit_code, Some(0));
    assert_eq!(res.stdout_lossy().trim(), "9999");

    let stats = vm.jit_stats();
    assert!(stats.enabled);
    assert!(stats.requested);
    assert!(
        stats.compiled > 10,
        "expected JIT blocks compiled, got {:?}",
        stats
    );
    assert_eq!(
        stats.failed, 0,
        "expected 0 JIT compile failures: {:?}",
        stats
    );
    vm.shutdown();
}

#[test]
fn epoch_timeout_interrupts_infinite_loop() {
    let mut cfg = test_vm_config();
    cfg.vm_timeout = Some(Duration::from_millis(1200));
    let t0 = Instant::now();
    let vm = Vm::boot(cfg).expect("boot VM");
    let res = vm.exec(&ExecOptions::shell("while :; do :; done"));
    assert!(
        res.is_err(),
        "expected infinite loop to be interrupted by epoch timeout"
    );
    assert!(vm.timed_out(), "expected vm.timed_out() == true");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "timeout took too long: {:?}",
        t0.elapsed()
    );
    vm.shutdown();
}

#[test]
fn persistent_disk_and_snapshot_cow() {
    let dir = TempDir::new().expect("tempdir");
    let disk_path = dir.path().join("state.ext4");

    // 1. Boot with a fresh persistent ext4 disk (auto-created from KWSPARS1 template) and write a file
    let mut cfg1 = test_vm_config();
    cfg1.data_disk = Some(disk_path.clone());
    let vm1 = Vm::boot(cfg1).expect("boot VM 1 with fresh data disk");
    let mut w = ExecOptions::shell("echo persisted-marker > /etc/unkernel_persist_test && sync");
    w.user = Some("root".into());
    let r1 = vm1.exec(&w).expect("write persisted file");
    assert_eq!(r1.exit_code, Some(0), "stderr: {}", r1.stderr_lossy());
    vm1.shutdown();
    assert!(disk_path.exists());

    // Snapshot host disk SHA-256 before step 2 to prove --disk-snapshot leaves it byte-for-byte identical
    let sha_before = unkernel_rs::cache::sha256_file(&disk_path).expect("hash before cow");

    // 2. Reboot with --disk-snapshot (in-memory COW): reads persisted file, writes ephemeral file
    let mut cfg2 = test_vm_config();
    cfg2.data_disk = Some(disk_path.clone());
    cfg2.data_disk_snapshot = true;
    let vm2 = Vm::boot(cfg2).expect("boot VM 2 in COW snapshot mode");
    let mut r_opts = ExecOptions::shell(
        "cat /etc/unkernel_persist_test && echo cow-only > /etc/unkernel_cow_only && cat /etc/unkernel_cow_only",
    );
    r_opts.user = Some("root".into());
    let r2 = vm2.exec(&r_opts).expect("read persisted + write COW");
    assert_eq!(r2.exit_code, Some(0), "stderr: {}", r2.stderr_lossy());
    assert_eq!(r2.stdout_lossy(), "persisted-marker\ncow-only\n");
    vm2.shutdown();

    let sha_after = unkernel_rs::cache::sha256_file(&disk_path).expect("hash after cow");
    assert_eq!(
        sha_before, sha_after,
        "--disk-snapshot must never modify host ext4 image"
    );

    // 3. Reboot again in COW snapshot mode: persisted-marker exists, cow-only does NOT exist!
    let mut cfg3 = test_vm_config();
    cfg3.data_disk = Some(disk_path);
    cfg3.data_disk_snapshot = true;
    let vm3 = Vm::boot(cfg3).expect("boot VM 3 with clean COW snapshot");
    let r3 = vm3
        .exec(&ExecOptions::shell(
            "cat /etc/unkernel_persist_test && test ! -e /etc/unkernel_cow_only && echo COW_CLEAN",
        ))
        .expect("verify COW immutability");
    assert_eq!(r3.exit_code, Some(0), "stderr: {}", r3.stderr_lossy());
    assert_eq!(r3.stdout_lossy(), "persisted-marker\nCOW_CLEAN\n");
    vm3.shutdown();
}

#[test]
fn cow_workspace_diff_discard_and_commit() {
    let dir = TempDir::new().expect("tempdir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    std::fs::write(workspace.join("keep.txt"), "original-keep\n").unwrap();
    std::fs::write(workspace.join("edit.txt"), "v1\n").unwrap();
    std::fs::write(workspace.join("remove.txt"), "delete-me\n").unwrap();

    let mut cfg = test_vm_config();
    cfg.mounts.push(MountSpec {
        host_path: workspace.clone(),
        guest_path: "/workspace".into(),
        read_only: false,
        copy_on_write: true,
    });

    let vm = Vm::boot(cfg).expect("boot VM with :cow mount");

    // 1. Mutate files heavily inside guest (:cow overlay only)
    let r1 = vm
        .exec(&ExecOptions::shell(
            "printf 'v2-cow\\n' > /workspace/edit.txt && \
             printf 'brand-new\\n' > /workspace/new.txt && \
             rm /workspace/remove.txt && \
             mv /workspace/keep.txt /workspace/renamed.txt && \
             mkdir -p /workspace/sub && printf 'nested\\n' > /workspace/sub/deep.txt && \
             cat /workspace/edit.txt /workspace/new.txt /workspace/renamed.txt /workspace/sub/deep.txt",
        ))
        .expect("cow mutations");
    assert_eq!(r1.exit_code, Some(0), "stderr: {}", r1.stderr_lossy());
    assert_eq!(
        r1.stdout_lossy(),
        "v2-cow\nbrand-new\noriginal-keep\nnested\n"
    );

    // 2. Host directory must be 100% UNTOUCHED!
    assert_eq!(
        std::fs::read_to_string(workspace.join("keep.txt")).unwrap(),
        "original-keep\n"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("edit.txt")).unwrap(),
        "v1\n"
    );
    assert!(workspace.join("remove.txt").exists());
    assert!(!workspace.join("new.txt").exists());
    assert!(!workspace.join("renamed.txt").exists());
    assert!(!workspace.join("sub").exists());

    // 3. Diff & staged file inspection from host
    let diff = vm.workspace_diff("/workspace").expect("cow diff");
    assert!(
        diff.created.iter().any(|path| path == "new.txt"),
        "{diff:?}"
    );
    assert!(
        diff.created.iter().any(|path| path == "renamed.txt"),
        "{diff:?}"
    );
    assert!(
        diff.created.iter().any(|path| path == "sub/deep.txt"),
        "{diff:?}"
    );
    assert_eq!(diff.modified, vec!["edit.txt".to_string()]);
    assert!(
        diff.deleted.iter().any(|path| path == "remove.txt"),
        "{diff:?}"
    );
    assert!(
        diff.deleted.iter().any(|path| path == "keep.txt"),
        "{diff:?}"
    );
    assert_eq!(
        vm.read_workspace_file("/workspace", "edit.txt")
            .unwrap()
            .as_deref(),
        Some(b"v2-cow\n".as_slice())
    );

    // 4. Discard resets guest view cleanly back to unmodified host state
    vm.discard_workspace("/workspace").expect("discard cow");
    assert!(vm.workspace_diff("/workspace").unwrap().is_empty());
    let r_reset = vm
        .exec(&ExecOptions::shell(
            "cat /workspace/edit.txt /workspace/keep.txt /workspace/remove.txt && test ! -e /workspace/new.txt && echo DISCARD_OK",
        ))
        .expect("verify discard");
    assert_eq!(
        r_reset.exit_code,
        Some(0),
        "stderr: {}",
        r_reset.stderr_lossy()
    );
    assert_eq!(
        r_reset.stdout_lossy(),
        "v1\noriginal-keep\ndelete-me\nDISCARD_OK\n"
    );

    // 5. Re-mutate and COMMIT to host directory
    let r2 = vm
        .exec(&ExecOptions::shell(
            "printf 'committed-v3\\n' > /workspace/edit.txt && printf 'final\\n' > /workspace/committed.txt && rm /workspace/remove.txt",
        ))
        .expect("re-mutate before commit");
    assert_eq!(r2.exit_code, Some(0), "stderr: {}", r2.stderr_lossy());

    let applied = vm.commit_workspace("/workspace").expect("commit cow");
    assert_eq!(applied.created, vec!["committed.txt".to_string()]);
    assert_eq!(applied.modified, vec!["edit.txt".to_string()]);
    assert_eq!(applied.deleted, vec!["remove.txt".to_string()]);
    assert!(vm.workspace_diff("/workspace").unwrap().is_empty());

    assert_eq!(
        std::fs::read_to_string(workspace.join("edit.txt")).unwrap(),
        "committed-v3\n"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("committed.txt")).unwrap(),
        "final\n"
    );
    assert!(!workspace.join("remove.txt").exists());
    assert!(workspace.join("keep.txt").exists());

    vm.shutdown();
}

#[test]
fn vm_drop_reclaims_shared_memory() {
    fn current_rss_kib() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        None
    }

    // Warm up once, then measure RSS delta across 6 sequential 128 MiB VM lifecycles.
    // Before fixing the vsock/net Arc<VmState> cycle, 6 VMs leaked ~768 MiB permanently.
    {
        let cfg = test_vm_config();
        let vm = Vm::boot(cfg).expect("warm-up VM");
        let _ = vm.exec(&ExecOptions::shell("echo warmup"));
        vm.shutdown();
    }
    let rss_before = current_rss_kib().unwrap_or(0);

    for _ in 0..6 {
        let cfg = test_vm_config();
        let vm = Vm::boot(cfg).expect("cycle VM");
        let res = vm.exec(&ExecOptions::shell("echo ok")).expect("exec");
        assert_eq!(res.exit_code, Some(0));
        vm.shutdown();
    }
    let rss_after = current_rss_kib().unwrap_or(0);

    if rss_before > 0 && rss_after > 0 {
        let growth_mib = rss_after.saturating_sub(rss_before) as f64 / 1024.0;
        assert!(
            growth_mib < 256.0,
            "RSS grew by {growth_mib:.1} MiB across 6 VMs (before={rss_before} KiB, after={rss_after} KiB) — possible SharedMemory leak!"
        );
    }
}

#[test]
fn cli_wrap_mcp_sandboxes_guest_stdio_server() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    use tempfile::TempDir;

    let bin = env!("CARGO_BIN_EXE_nautra-linux");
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

    let mut child = Command::new(bin)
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
        .expect("spawn unkernel-rs wrap-mcp");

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

#[test]
fn ram_snapshot_and_kw_resume_restores_tmpfs_state_and_file_roundtrip() {
    check_ram_snapshot_roundtrip(1);
}

#[test]
fn ram_snapshot_resumes_all_secondary_cpus_after_file_roundtrip() {
    check_ram_snapshot_roundtrip(4);
}

fn check_ram_snapshot_roundtrip(cpus: u32) {
    let vm = Vm::boot(VmConfig {
        cpus,
        ..test_vm_config()
    })
    .expect("boot VM for live RAM snapshot");
    let w = vm
        .exec(&ExecOptions::shell("echo live-ram-42 > /tmp/ram_state.txt"))
        .expect("write tmpfs file");
    assert_eq!(w.exit_code, Some(0));

    let t_snap = std::time::Instant::now();
    let snap = vm.ram_snapshot().expect("capture live RAM snapshot");
    let snap_ms = t_snap.elapsed().as_millis();
    assert!(
        snap.saved_bytes() > 0 && snap.saved_bytes() < snap.memory_bytes,
        "expected sparse non-free RAM pages ({} / {} bytes)",
        snap.saved_bytes(),
        snap.memory_bytes
    );

    let tmp_dir = std::env::temp_dir().join(format!(
        "unkernel-ram-snap-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let snap_path = tmp_dir.join("state.ukram");
    snap.save(&snap_path).expect("save .ukram");
    let file_size = std::fs::metadata(&snap_path).unwrap().len();
    vm.shutdown();

    let loaded = unkernel_rs::RamSnapshot::load(&snap_path).expect("load .ukram");
    let t_res = std::time::Instant::now();
    let restored = loaded.restore().expect("restore VM via kw_resume");
    let restore_ms = t_res.elapsed().as_millis();
    let r = restored
        .exec(&ExecOptions::shell("nproc && cat /tmp/ram_state.txt"))
        .expect("exec on kw_resume restored VM");
    restored.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    eprintln!(
        "[ram_snapshot] snap={}ms, file={} KiB, saved={} MiB / {} MiB, kw_resume={}ms",
        snap_ms,
        file_size / 1024,
        snap.saved_bytes() / (1024 * 1024),
        snap.memory_bytes / (1024 * 1024),
        restore_ms
    );
    assert_eq!(r.exit_code, Some(0));
    assert_eq!(r.stdout_lossy().trim(), format!("{cpus}\nlive-ram-42"));
}

#[test]
fn a_checkpoint_goes_on_with_its_disk_and_gives_nothing_back_to_it() {
    let dir = TempDir::new().expect("tempdir");
    let disk = dir.path().join("image.ext4");
    let file = dir.path().join("ready.ukram");
    let with_disk = |snapshot| VmConfig {
        data_disk: Some(disk.clone()),
        data_disk_snapshot: snapshot,
        ..test_vm_config()
    };
    let root = |script: &str| {
        let mut options = ExecOptions::shell(script);
        options.user = Some("root".into());
        options
    };
    let run = |vm: &Vm, script: &str| {
        let ended = vm.exec(&root(script)).expect("exec");
        assert_eq!(ended.exit_code, Some(0), "{}", ended.stderr_lossy());
        ended.stdout_lossy().to_string()
    };

    let vm = Vm::boot(with_disk(false)).expect("boot to make the disk");
    run(&vm, "head -c 3000000 /dev/urandom > /etc/image && sync");
    assert!(vm.ram_snapshot().is_err(), "the disk itself is written to");
    vm.shutdown();

    let vm = Vm::boot(with_disk(true)).expect("boot for the checkpoint");
    let digests = run(
        &vm,
        "head -c 2000000 /dev/urandom > /etc/synced && sync
         head -c 2000000 /dev/urandom > /etc/unsynced
         (while :; do sleep 1; done) > /dev/null 2>&1 &
         echo $! > /tmp/left-running
         cd /etc && sha256sum image synced unsynced",
    );
    let taken = vm.ram_snapshot().expect("checkpoint");
    run(&vm, "echo later > /etc/synced && sync");
    vm.shutdown();
    taken.save(&file).expect("save");

    let shared = dir.path().join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::write(shared.join("from-host"), "hello").unwrap();
    let mut random = Vec::new();
    for turn in 0..2 {
        let started = Instant::now();
        let vm = unkernel_rs::RamSnapshot::load_with_config(
            &file,
            &VmConfig {
                mounts: vec![MountSpec::parse(&format!("{}:/shared", shared.display())).unwrap()],
                ..with_disk(true)
            },
        )
        .expect("load")
        .restore()
        .expect("go on");
        eprintln!(
            "[checkpoint] went on in {} ms",
            started.elapsed().as_millis()
        );
        assert_eq!(
            run(
                &vm,
                "echo 3 > /proc/sys/vm/drop_caches; cd /etc && sha256sum image synced unsynced"
            ),
            digests
        );
        run(&vm, "kill -0 $(cat /tmp/left-running)");
        assert_eq!(run(&vm, "cat /shared/from-host"), "hello");
        run(
            &vm,
            &format!(
                "test ! -e /etc/turn && echo {turn} > /etc/turn && sync && echo {turn} > /shared/turn"
            ),
        );
        assert_eq!(
            std::fs::read_to_string(shared.join("turn")).unwrap(),
            format!("{turn}\n")
        );
        random.push(run(&vm, "head -c 32 /dev/urandom | sha256sum"));
        assert!(vm.ram_snapshot().is_err(), "it has a directory of the host");
        vm.shutdown();
    }
    assert_ne!(
        random[0], random[1],
        "two guests had the same random numbers"
    );

    let load = |config: &VmConfig| unkernel_rs::RamSnapshot::load_with_config(&file, config);
    assert!(load(&test_vm_config()).is_err(), "without its disk");
    let direct = load(&with_disk(false)).expect("load");
    assert!(direct.restore().is_err(), "over the disk itself");

    let vm = Vm::boot(with_disk(false)).expect("boot to change the disk");
    run(&vm, "echo changed > /etc/image && sync");
    vm.shutdown();
    let other = load(&with_disk(true)).expect("load");
    assert!(other.restore().is_err(), "over a disk that changed");
}

#[test]
fn cli_goes_on_from_a_checkpoint() {
    use std::process::Command;
    let dir = TempDir::new().expect("tempdir");
    let file = dir.path().join("ready");
    let run = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_nautra-linux"))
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
fn airgapped_kwtty_connect_guest_tcp_reaches_guest_http_without_net() {
    use std::io::Write;
    let cfg = test_vm_config();
    let vm = Vm::boot(cfg).expect("boot air-gapped VM");

    // Start a one-shot HTTP responder on guest loopback 127.0.0.1:8080
    let mut srv_cmd = ExecOptions::shell(
        "(printf 'HTTP/1.0 200 OK\\r\\nContent-Length: 14\\r\\n\\r\\nAIRGAP_TCP_OK\\n' | nc -l -p 8080 >/dev/null 2>&1) & sleep 0.2",
    );
    srv_cmd.user = Some("root".to_string());
    let sres = vm.exec(&srv_cmd).expect("start guest loopback nc server");
    assert_eq!(sres.exit_code, Some(0));

    let mut stream = vm
        .connect_guest_tcp(8080, Duration::from_secs(5))
        .expect("connect to guest 127.0.0.1:8080 over kwtty vsock");
    stream
        .write_all(b"GET / HTTP/1.0\r\n\r\n")
        .expect("write HTTP request");
    let mut resp = Vec::new();
    let mut buf = [0u8; 256];
    let dl = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < dl {
        match stream.read_deadline(&mut buf, Some(dl)) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&buf[..n]);
                if String::from_utf8_lossy(&resp).contains("AIRGAP_TCP_OK") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    stream.close();
    vm.shutdown();

    let text = String::from_utf8_lossy(&resp);
    assert!(
        text.contains("AIRGAP_TCP_OK"),
        "expected AIRGAP_TCP_OK over network-less kwtty connect, got: {text:?}"
    );
}

#[test]
fn vsock_listen_accepts_guest_connection() {
    let vm = Vm::boot(test_vm_config()).expect("boot VM for vsock_listen");
    let listener = vm.vsock_listen(5050);

    let mut cmd = ExecOptions::shell("printf 'HELLO_VSOCK' | kwbox vsock connect 5050");
    cmd.timeout_ms = Some(5_000);
    let handle = std::thread::spawn(move || {
        let stream = listener
            .accept(Duration::from_secs(5))
            .expect("accept guest vsock connection on port 5050");
        let mut buf = [0u8; 64];
        let n = stream
            .read_deadline(
                &mut buf,
                Some(std::time::Instant::now() + Duration::from_secs(3)),
            )
            .expect("read guest vsock payload");
        stream.close();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    });

    let res = vm.exec(&cmd).expect("run kwbox vsock connect");
    let payload = handle.join().expect("join vsock listener thread");
    vm.shutdown();

    assert_eq!(res.exit_code, Some(0), "stderr={}", res.stderr_lossy());
    assert_eq!(payload, "HELLO_VSOCK");
}
