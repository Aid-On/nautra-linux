use nautra_linux::host::{ExecOptions, Vm, VmConfig};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tempfile::TempDir;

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
    let sha_before = nautra_linux::host::cache::sha256_file(&disk_path).expect("hash before cow");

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

    let sha_after = nautra_linux::host::cache::sha256_file(&disk_path).expect("hash after cow");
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

    let loaded = nautra_linux::host::RamSnapshot::load(&snap_path).expect("load .ukram");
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

    let mut random = Vec::new();
    for turn in 0..2 {
        let started = Instant::now();
        let vm = nautra_linux::host::RamSnapshot::load_with_config(&file, &with_disk(true))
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
        run(
            &vm,
            &format!("test ! -e /etc/turn && echo {turn} > /etc/turn && sync"),
        );
        random.push(run(&vm, "head -c 32 /dev/urandom | sha256sum"));
        vm.shutdown();
    }
    assert_ne!(
        random[0], random[1],
        "two guests had the same random numbers"
    );

    let load = |config: &VmConfig| nautra_linux::host::RamSnapshot::load_with_config(&file, config);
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
