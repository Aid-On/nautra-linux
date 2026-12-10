use clap::{Args, Parser, Subcommand};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use unkernel_rs::cache::{KernelCacheMode, default_cache_dir, prepare_artifacts_for_cpus};
use unkernel_rs::{ExecOptions, MountSpec, Vm, VmConfig};
use wasmtime::{Config, Engine, Result, bail};

#[derive(Parser, Debug)]
#[command(
    name = "nautra-linux",
    version,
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
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=i64::from(unkernel_rs::host::MAX_VCPUS)))]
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

    /// A directory of the host: HOST_DIR:GUEST_PATH[:ro|rw|cow]
    #[arg(short = 'm', long = "mount")]
    mounts: Vec<String>,

    /// An ext4 disk, at /data in the guest; made, sparse and 4 GiB, when it is not there
    #[arg(long)]
    disk: Option<PathBuf>,

    /// Let nothing be written to --disk
    #[arg(long)]
    disk_ro: bool,

    /// Keep what is written to --disk in memory, and drop it at the end
    #[arg(long)]
    disk_snapshot: bool,

    /// Show the kernel's own messages on standard error
    #[arg(long)]
    console: bool,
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
        program: Program,
    },
    /// Run a program with its standard input and output joined to this process's
    #[command(alias = "wrap-mcp")]
    Pipe {
        #[command(flatten)]
        machine: Machine,
        #[command(flatten)]
        program: Program,
    },
}

fn main() -> ExitCode {
    let ended = match Cli::parse().command {
        Commands::Fetch { machine } => fetch(&machine),
        Commands::Exec { machine, program } => exec(&machine, &program),
        Commands::Pipe { machine, program } => pipe(&machine, &program),
    };
    match ended {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(error) => {
            eprintln!("nautra-linux: {error:#}");
            ExitCode::from(1)
        }
    }
}

fn fetch(machine: &Machine) -> Result<i32> {
    let mut config = Config::new();
    config.wasm_threads(true);
    config.shared_memory(true);
    config.wasm_simd(true);
    config.epoch_interruption(true);
    let engine = Engine::new(&config)?;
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

fn exec(machine: &Machine, program: &Program) -> Result<i32> {
    let options = program.options()?;
    let vm = Vm::boot(machine.config()?)?;
    let ended = vm.exec(&options)?;
    vm.shutdown();
    io::stdout().lock().write_all(&ended.stdout)?;
    io::stderr().lock().write_all(&ended.stderr)?;
    Ok(ended
        .exit_code
        .unwrap_or_else(|| ended.signal.map_or(1, |signal| 128 + signal)))
}

fn pipe(machine: &Machine, program: &Program) -> Result<i32> {
    let options = program.options()?;
    let vm = Vm::boot(machine.config()?)?;
    let code = vm.run_stdio_pipes(&options)?;
    vm.shutdown();
    Ok(code)
}
