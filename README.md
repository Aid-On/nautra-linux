# nautra-linux

Boots Linux, compiled to WebAssembly, for [Nautra](https://github.com/Aid-On/nautra).
It is an Almide package that Nautra depends on, and is built into nautra's
own binary: `nautra run --linux` starts it as `nautra __linux`, a process of
its own, with no hypervisor, no root and no daemon. `src/main.almd` builds it
as a program by itself as well, for its tests.

It is not for use on its own. What decides where a guest may go, and what
keeps a secret out of it, is in Nautra.

## Where it comes from

It was made from [unkernel-rs](https://github.com/NJannasch/unkernel-rs)
0.11.3, by Nils Jannasch and its contributors. The first commit holds their
sources as they were, and what comes after is ours. unkernel-rs is a general
tool for running such guests and is developed on its own: for anything but
Nautra, use that.

It is becoming a program in [Almide](https://github.com/almide/almide), a
part at a time. Done are the command's entry (`src/mod.almd`) and shared
directories (`src/share.almd`). Next is the pipe to the guest, and last the
kernel's host. The disk stays with the kernel's host: a read takes 12 µs with
everything the guest does for it, asking Almide from another thread would add
as much again, and there is little to decide. What is not moved yet is in `native/`.

## Building

```
bash scripts/install-almide.sh
.tools/almide/almide build src/main.almd --release -o target/nautra-linux
target/nautra-linux fetch
NAUTRA_LINUX=$PWD/target/nautra-linux cargo test --release
```

Cargo builds no program here. It tests `native/` by itself, and the program
Almide built.

## Checkpoints

```
nautra-linux checkpoint --disk image.ext4 --disk-snapshot -o ready -- sh -c '...'
nautra-linux pipe --from ready --disk image.ext4 --disk-snapshot -m DIR:/work -- PROGRAM
```

The first writes the guest to a file: its memory, the programs left running,
and what it wrote over the disk. The second goes on from there and does not
boot. Any number of runs may go on from one file, and none of them changes it
or the disk.

A program that was left waiting on a vsock port can be gone on with itself:

```
nautra-linux checkpoint --stdin -o ready -- sh -c 'cat > /run/server; chmod +x /run/server; /run/server &' < server
nautra-linux join --from ready --port 900
```

`--stdin` gives the program this process's standard input, here the server
itself, since a checkpoint has no directory of the host. `join` joins the
stream to its own standard input and output, and starts nothing in the guest.

- Everything the guest had in memory is in the file, so put no secret in a
  guest you take a checkpoint of. Only the file's owner may read it.
- The disk must be the same one, not written to since. Its size and first
  block are compared, which finds a mistake, not an attack.
- It has no directory of the host. Give those when you go on from it.
- The kernel takes new random numbers each time. A program left running does
  not: what it drew before the checkpoint is the same in every run.

## The kernel

It is [unkernel](https://github.com/pithings/unkernel), Linux compiled to
WebAssembly, under GPL-2.0-only. It is not in this repository or in its
releases: it is fetched from where it is published and checked against a
SHA-256 written in `native/host/cache.rs`.

## License

MIT or Apache-2.0, at your option. See [NOTICE](NOTICE).
