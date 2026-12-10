# nautra-linux

Boots Linux, compiled to WebAssembly, for [Nautra](https://github.com/Aid-On/nautra).
It is what `nautra run --linux` starts: a process of its own, with no
hypervisor, no root and no daemon.

It is not for use on its own. What decides where a guest may go, and what
keeps a secret out of it, is in Nautra.

## Where it comes from

It was made from [unkernel-rs](https://github.com/NJannasch/unkernel-rs)
0.11.3, by Nils Jannasch and its contributors. The first commit holds their
sources as they were, and what comes after is ours. unkernel-rs is a general
tool for running such guests and is developed on its own: for anything but
Nautra, use that.

Nautra needs about half of it. The plan, in order:

1. Take out what Nautra does itself or does not use: networking, TLS
   inspection, monitoring, the switch, MCP, pulling images.
2. Mend what stands in Nautra's way: a shared directory stops after 512
   names, and a run cannot start from a memory snapshot.
3. Move it to [Almide](https://github.com/almide/almide), a part at a time:
   shared directories, the disk, the pipe to the guest, and last the kernel's
   host.

## The kernel

It is [unkernel](https://github.com/pithings/unkernel), Linux compiled to
WebAssembly, under GPL-2.0-only. It is not in this repository or in its
releases: it is fetched from where it is published and checked against a
SHA-256 written in `src/cache.rs`.

## License

MIT or Apache-2.0, at your option. See [NOTICE](NOTICE).
