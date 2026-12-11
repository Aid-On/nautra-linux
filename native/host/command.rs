use crate::host::cache::{default_cache_dir, prepare_artifacts_for_cpus, KernelCacheMode};
use crate::host::vm::shared_engine;
use crate::host::{ExecOptions, MountSpec, RamSnapshot, Vm, VmConfig};
use clap::{Args, Parser, Subcommand};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use wasmtime::{bail, Result};

#[derive(Parser, Debug)]
#[command(
    name = "nautra-linux",
    version = "0.14.0",
    about = "Boots Linux compiled to WebAssembly, for nautra run --linux"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct Machine {
    /// Guest memory in MiB (48..=2048)
    #[arg(long, default_value_t = 128)]
    mem: u32,

    /// Guest processors (1..=16)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=i64::from(crate::host::vm::MAX_VCPUS)))]
    cpus: u32,

    /// The system beside the disk: "alpine", "debian" or "none"
    #[arg(long, default_value = "alpine")]
    distro: String,

    /// A kernel bundle of your own
    #[arg(long)]
    bundle: Option<PathBuf>,

    /// Where the kernel and its compiled code are kept
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Fetch nothing; fail when something is not there
    #[arg(long)]
    offline: bool,

    /// Compile the kernel each time, and keep nothing compiled
    #[arg(long)]
    no_disk_cache: bool,

    /// Interpret the guest's instructions, and compile none
    #[arg(long)]
    no_jit: bool,

    /// A directory of the host: HOST_DIR:GUEST_PATH[:ro|rw]
    #[arg(short = 'm', long = "mount")]
    mounts: Vec<String>,

    /// An ext4 disk, at /data in the guest; made, sparse and 4 GiB, when it is not there
    #[arg(long)]
    disk: Option<PathBuf>,

    /// Let nothing be written to --disk
    #[arg(long)]
    disk_ro: bool,

    /// Keep what is written to --disk beside it, up to 8 GiB, and drop it at the end
    #[arg(long)]
    disk_snapshot: bool,

    /// Show the kernel's own messages on standard error
    #[arg(long)]
    console: bool,

    /// Say on standard error how long the start took, and its parts
    #[arg(long)]
    times: bool,
}

impl Machine {
    fn config(&self) -> Result<VmConfig> {
        Ok(VmConfig {
            memory_mib: self.mem,
            cpus: self.cpus,
            distro: self.distro_name().map(str::to_owned),
            bundle_file: self.bundle.clone(),
            cache_dir: self.cache_dir.clone(),
            offline: self.offline,
            no_disk_cache: self.no_disk_cache,
            jit: !self.no_jit,
            mounts: self
                .mounts
                .iter()
                .map(|spec| MountSpec::parse(spec))
                .collect::<Result<_>>()?,
            data_disk: self.disk.clone(),
            data_disk_ro: self.disk_ro,
            data_disk_snapshot: self.disk_snapshot,
            forward_console: self.console,
            ..VmConfig::default()
        })
    }

    /// Boots, or goes on from a checkpoint.
    fn start(&self, from: Option<&Path>) -> Result<Vm> {
        let config = self.config()?;
        let begun = Instant::now();
        let vm = match from {
            None => Vm::boot(config)?,
            Some(from) => {
                self.must_have_the_pinned_kernel()?;
                RamSnapshot::load_with_config(from, &config)?.restore()?
            }
        };
        if self.times {
            let parts = vm.timings();
            eprintln!(
                "nautra-linux: started in {} ms: {} for the kernel's code, {} until the guest answered",
                begun.elapsed().as_millis(),
                parts.module_load_ms,
                parts.ready_ms
            );
        }
        Ok(vm)
    }

    fn must_have_the_pinned_kernel(&self) -> Result<()> {
        if self.bundle.is_some() {
            bail!("a checkpoint is of the kernel this program names, and --bundle gives another");
        }
        Ok(())
    }

    fn distro_name(&self) -> Option<&str> {
        (self.distro != "none").then_some(self.distro.as_str())
    }
}

#[derive(Args, Debug, Clone)]
struct Program {
    /// The guest user it runs as
    #[arg(short = 'u', long)]
    user: Option<String>,

    /// The directory it starts in
    #[arg(short = 'w', long)]
    cwd: Option<String>,

    /// A variable of its environment: KEY=VALUE
    #[arg(short = 'e', long = "env")]
    env: Vec<String>,

    /// The program and its arguments
    #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
    cmd: Vec<String>,
}

impl Program {
    fn options(&self) -> Result<ExecOptions> {
        let mut options = ExecOptions::new(&self.cmd[0], &self.cmd[1..]);
        options.user = self.user.clone();
        options.cwd = self.cwd.clone();
        options.timeout_ms = None;
        for pair in &self.env {
            let Some((name, value)) = pair.split_once('=') else {
                bail!("--env {pair:?} is not KEY=VALUE");
            };
            options.env.insert(name.to_owned(), value.to_owned());
        }
        Ok(options)
    }
}

#[derive(Args, Debug, Clone)]
struct Start {
    /// Go on from what `checkpoint` wrote, and do not boot. --mem and --cpus bound what it may
    /// take, and --disk and --distro are as they were for `checkpoint`
    #[arg(long = "from")]
    path: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Fetch and check the kernel, and compile it
    Fetch {
        #[command(flatten)]
        machine: Machine,
    },
    /// Run a program to its end, and then give what it wrote
    Exec {
        #[command(flatten)]
        machine: Machine,
        #[command(flatten)]
        from: Start,
        #[command(flatten)]
        program: Program,
    },
    /// Run a program with its standard input and output joined to this process's
    #[command(alias = "wrap-mcp")]
    Pipe {
        #[command(flatten)]
        machine: Machine,
        #[command(flatten)]
        from: Start,
        #[command(flatten)]
        program: Program,
    },
    /// Go on from a checkpoint with a program it left waiting on a vsock port, whose stream is
    /// joined to this process's standard input and output. It ends when that program closes it
    Join {
        #[command(flatten)]
        machine: Machine,
        /// What `checkpoint` wrote. --mem and --cpus bound what it may take, and --disk and
        /// --distro are as they were for `checkpoint`
        #[arg(long)]
        from: PathBuf,
        /// The port the program waits on
        #[arg(long)]
        port: u32,
    },
    /// Boot, run a program to its end, and write the guest to a file as it then is, with what
    /// the program left running
    Checkpoint {
        #[command(flatten)]
        machine: Machine,
        /// The file to write; only its owner may read it
        #[arg(short = 'o', long)]
        output: PathBuf,
        /// The guest user the program runs as
        #[arg(short = 'u', long)]
        user: Option<String>,
        /// Give the program this process's standard input
        #[arg(short = 'i', long)]
        stdin: bool,
        /// The program and its arguments; none leaves the guest as it boots
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        cmd: Vec<String>,
    },
}

pub(super) fn run() -> i32 {
    let mut said: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if said.get(1).is_some_and(|word| word == "__linux") {
        said.remove(0);
    }
    let ended = match Cli::parse_from(said).command {
        Commands::Fetch { machine } => fetch(&machine),
        Commands::Exec {
            machine,
            from,
            program,
        } => exec(&machine, from.path.as_deref(), &program),
        Commands::Pipe {
            machine,
            from,
            program,
        } => pipe(&machine, from.path.as_deref(), &program),
        Commands::Join {
            machine,
            from,
            port,
        } => join(&machine, &from, port),
        Commands::Checkpoint {
            machine,
            output,
            user,
            stdin,
            cmd,
        } => checkpoint(&machine, &output, user, stdin, &cmd),
    };
    match ended {
        Ok(code) => code.clamp(0, 255),
        Err(error) => {
            eprintln!("nautra-linux: {error:#}");
            1
        }
    }
}

fn fetch(machine: &Machine) -> Result<i32> {
    let engine = shared_engine()?;
    let defaults = VmConfig::default();
    let made = prepare_artifacts_for_cpus(
        &engine,
        machine.bundle.as_deref(),
        machine.distro_name(),
        None,
        &machine.cache_dir.clone().unwrap_or_else(default_cache_dir),
        &defaults.unkernel_version,
        machine.offline,
        true,
        KernelCacheMode::from_options(false, machine.no_disk_cache),
        machine.cpus,
    )?;
    println!("ready in {} ms: {}", made.load_ms, made.cache_dir.display());
    Ok(0)
}

fn exec(machine: &Machine, from: Option<&Path>, program: &Program) -> Result<i32> {
    let options = program.options()?;
    let vm = machine.start(from)?;
    let ended = vm.exec(&options)?;
    vm.shutdown();
    io::stdout().lock().write_all(&ended.stdout)?;
    io::stderr().lock().write_all(&ended.stderr)?;
    Ok(ended
        .exit_code
        .unwrap_or_else(|| ended.signal.map_or(1, |signal| 128 + signal)))
}

fn pipe(machine: &Machine, from: Option<&Path>, program: &Program) -> Result<i32> {
    let options = program.options()?;
    let vm = machine.start(from)?;
    let code = vm.run_stdio_pipes(&options)?;
    vm.shutdown();
    Ok(code)
}

fn join(machine: &Machine, from: &Path, port: u32) -> Result<i32> {
    let vm = machine.start(Some(from))?;
    vm.join_stdio(port)?;
    vm.shutdown();
    Ok(0)
}

fn checkpoint(
    machine: &Machine,
    output: &Path,
    user: Option<String>,
    stdin: bool,
    cmd: &[String],
) -> Result<i32> {
    machine.must_have_the_pinned_kernel()?;
    if !machine.mounts.is_empty() {
        bail!("a checkpoint has no directory of the host: give --mount when you go on from it");
    }
    if machine.disk.is_some() && !machine.disk_ro && !machine.disk_snapshot {
        bail!("a checkpoint needs its disk unchanged: give --disk-snapshot or --disk-ro");
    }
    let vm = Vm::boot(machine.config()?)?;
    if let Some((program, arguments)) = cmd.split_first() {
        let mut options = ExecOptions::new(program, arguments);
        options.user = user;
        options.timeout_ms = None;
        if stdin {
            let mut given = Vec::new();
            io::stdin().lock().read_to_end(&mut given)?;
            options.stdin = Some(given);
        }
        let ended = vm.exec(&options)?;
        io::stderr().lock().write_all(&ended.stderr)?;
        if ended.exit_code != Some(0) {
            bail!("{program} did not end well, so there is no checkpoint");
        }
    }
    let taken = vm.ram_snapshot()?;
    vm.shutdown();
    taken.save(output)?;
    Ok(0)
}
